"""Tests for the Medusa heads and generation (docs/medusa_v1.md, §4). No real models.

Run from the speculative-decoding-lab folder:
    python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent / "src"), str(TESTS)]

from medusa_greedy import medusa_generate  # noqa: E402
from medusa_heads import MedusaHeads  # noqa: E402
from test_speculative_sampling import TokenCache  # noqa: E402

VOCAB = 11
N = 32


class TestHeads(unittest.TestCase):
    def test_untrained_heads_copy_the_original_head(self):
        lm_head = nn.Linear(8, VOCAB, bias=False)
        hidden = torch.randn(5, 8)
        scores = MedusaHeads(8, num_heads=4)(hidden, lm_head)
        self.assertEqual(scores.shape, (4, 5, VOCAB))
        for head_scores in scores:
            self.assertTrue(torch.equal(head_scores, lm_head(hidden)))


class FakeTarget:
    """Next token = (sum of all tokens + 1) % VOCAB, so any wrong token in the cache
    changes the output. The hidden state is just the next token as a one-hot vector."""

    def __init__(self):
        self.calls = []  # (cached tokens, new tokens)

    def lm_head(self, hidden):
        return hidden

    def model(self, input_ids, past_key_values=None, use_cache=True):
        cache = past_key_values or TokenCache()
        new = input_ids[0].tolist()
        self.calls.append((cache.tokens, new))
        next_tokens = [
            (sum(cache.tokens) + sum(new[: i + 1]) + 1) % VOCAB for i in range(len(new))
        ]
        cache.tokens = cache.tokens + new
        hidden = nn.functional.one_hot(torch.tensor(next_tokens), VOCAB).float()
        return SimpleNamespace(last_hidden_state=hidden[None], past_key_values=cache)


def fake_heads(wrong=()):
    """4 heads for FakeTarget. With its rule, each token is twice the one before
    (mod VOCAB), so the future is known. Heads listed in `wrong` are always off by one."""
    def heads(hidden, lm_head):
        token = int(hidden.argmax())
        guesses = [(token * 2**m + (m in wrong)) % VOCAB for m in range(1, 5)]
        return nn.functional.one_hot(torch.tensor(guesses), VOCAB).float()
    return heads


def plain_greedy(prompt, max_new_tokens, eos_ids=frozenset()):
    sequence = list(prompt)
    while len(sequence) < len(prompt) + max_new_tokens:
        sequence.append((sum(sequence) + 1) % VOCAB)
        if sequence[-1] in eos_ids:
            break
    return sequence[len(prompt):]


class TestGeneration(unittest.TestCase):
    PROMPT = [3, 1, 4]
    PERFECT, ALL_WRONG, THIRD_WRONG = (), (1, 2, 3, 4), (3,)

    def run_once(self, wrong, n=N, eos_ids=frozenset()):
        target = FakeTarget()
        generated, stats = medusa_generate(target, fake_heads(wrong), self.PROMPT, n, eos_ids)
        self.assertEqual(generated, plain_greedy(self.PROMPT, n, eos_ids))
        done = 0
        for s in stats:
            self.assertLessEqual(s["drafted"], n - done)  # never guess past the limit
            done += s["appended"]
        self.assertEqual(done, len(generated))
        return generated, stats, target

    def test_same_output_as_greedy(self):
        for wrong in (self.PERFECT, self.ALL_WRONG, self.THIRD_WRONG):
            for n in (1, 2, 4, 5, 6, N):
                with self.subTest(wrong=wrong, n=n):
                    generated, stats, _ = self.run_once(wrong, n)
                    self.assertEqual(len(generated), n)
                    self.assertEqual(stats[-1]["stop_reason"], "max_new_tokens")

    def test_tokens_gained_per_run(self):
        for wrong, gained in ((self.PERFECT, 5), (self.ALL_WRONG, 1), (self.THIRD_WRONG, 3)):
            with self.subTest(wrong=wrong):
                _, stats, _ = self.run_once(wrong)
                for s in stats[1:-1]:
                    self.assertEqual(s["appended"], gained)

    def test_stops_on_eos(self):
        eos = plain_greedy(self.PROMPT, N)[6]
        for wrong in (self.PERFECT, self.ALL_WRONG, self.THIRD_WRONG):
            with self.subTest(wrong=wrong):
                generated, stats, _ = self.run_once(wrong, eos_ids={eos})
                self.assertEqual(generated[-1], eos)
                self.assertEqual(stats[-1]["stop_reason"], "eos")

    def test_rejected_guesses_leave_the_cache(self):
        generated, _, target = self.run_once(self.THIRD_WRONG)
        final = self.PROMPT + generated
        for cached, new in target.calls[1:]:
            # The cache holds everything except the last token, which is read now.
            self.assertEqual(cached, final[: len(cached)])
            self.assertEqual(new[0], final[len(cached)])


if __name__ == "__main__":
    unittest.main()
