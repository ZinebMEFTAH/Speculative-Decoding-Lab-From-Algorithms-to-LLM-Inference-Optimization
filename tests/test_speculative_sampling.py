"""Tests for src/speculative_sampling.py (spec §4.2 and §4.3). No real models needed.

Sampling is random, so most checks count how often each token comes out and compare
it with the expected probability. Seeds are fixed, so results don't change between runs.

Run from the speculative-decoding-lab folder:
    python -m unittest discover tests -v
"""

import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from speculative_sampling import (  # noqa: E402
    accept_sampled_tokens,
    residual,
    sample,
    speculative_sample,
)

A, B, C = 0, 1, 2
N = 32

# Example from the spec (§1.2).
P = torch.tensor([0.5, 0.3, 0.2])
Q = torch.tensor([0.2, 0.6, 0.2])


def seeded(seed=0):
    return torch.Generator().manual_seed(seed)


def accept(draft, q, p, generator, max_new_tokens=N, eos_ids=frozenset()):
    return accept_sampled_tokens(draft, q, p, 0, max_new_tokens, eos_ids, generator)


class TestAcceptance(unittest.TestCase):
    """The accept / reject step alone, with hand-made probabilities."""

    def test_same_probabilities_accept_everything(self):
        generator = seeded()
        for _ in range(200):
            result = accept([A, B, C], P.repeat(3, 1), P.repeat(4, 1), generator)
            self.assertEqual((result.accepted, len(result.appended)), (3, 4))

    def test_impossible_token_is_always_rejected(self):
        p = torch.tensor([0.0, 0.6, 0.4])
        generator = seeded()
        for _ in range(200):
            result = accept([A, B], Q.repeat(2, 1), p.repeat(3, 1), generator)
            self.assertEqual((result.accepted, len(result.appended)), (0, 1))
            self.assertNotEqual(result.appended[0], A)

    def test_residual(self):
        self.assertEqual(residual(P, Q).tolist(), [1.0, 0.0, 0.0])
        p = torch.tensor([0.5, 0.4, 0.1])
        q = torch.tensor([0.3, 0.2, 0.5])
        torch.testing.assert_close(residual(p, q), torch.tensor([0.5, 0.5, 0.0]))

    def test_empty_residual_falls_back_to_p(self):
        self.assertEqual(residual(P, P).tolist(), P.tolist())

    def test_one_step_follows_the_target(self):
        runs = 100_000
        generator = seeded()
        counts = Counter()
        accepted = 0
        for _ in range(runs):
            result = accept([sample(Q, generator)], Q[None], P.repeat(2, 1), generator)
            counts[result.appended[0]] += 1
            accepted += result.accepted
        for token, expected in enumerate(P.tolist()):
            self.assertAlmostEqual(counts[token] / runs, expected, delta=0.01)
        expected_acceptance = float(torch.minimum(P, Q).sum())
        self.assertAlmostEqual(accepted / runs, expected_acceptance, delta=0.01)

    def test_stops_on_eos_and_length(self):
        same = P.repeat(2, 1), P.repeat(3, 1)  # p = q, so everything is accepted
        result = accept([B, A], *same, seeded(), eos_ids={B})
        self.assertEqual((result.appended, result.stop_reason), ([B], "eos"))
        result = accept([B, A], *same, seeded(), max_new_tokens=2)
        self.assertEqual((result.appended, result.stop_reason), ([B, A], "max_new_tokens"))


class TokenCache:
    """Minimal cache that just remembers the tokens."""

    def __init__(self):
        self.tokens = []

    def get_seq_length(self):
        return len(self.tokens)

    def crop(self, tokens_to_remove):
        self.tokens = self.tokens[:tokens_to_remove]


class FakeModel:
    """Fake model over 3 tokens. Its probabilities depend on the last two tokens,
    so a wrong cache changes the result."""

    def __init__(self, seed):
        # table[previous][last] = probabilities of the next token
        self.table = torch.softmax(torch.randn(3, 3, 3, generator=seeded(seed)) * 1.5, dim=-1)

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        cache = past_key_values or TokenCache()
        start = len(cache.tokens)
        cache.tokens = cache.tokens + input_ids[0].tolist()
        last = torch.tensor(cache.tokens[start:])
        previous = torch.tensor(([cache.tokens[0]] + cache.tokens)[start : start + len(last)])
        return SimpleNamespace(logits=self.table[previous, last].log()[None], past_key_values=cache)


class TestEndToEnd(unittest.TestCase):
    """Whole algorithm with fake models that disagree with each other."""

    PROMPT = [A, B]
    TARGET = FakeModel(seed=1)
    DRAFT = FakeModel(seed=2)

    def run_once(self, generator, k=4, max_new_tokens=5, temperature=1.0, eos_ids=frozenset()):
        return speculative_sample(self.DRAFT, self.TARGET, self.PROMPT, k, max_new_tokens,
                                  eos_ids, temperature, generator)

    def expected_pairs(self, temperature):
        """Exact target probability of each pair of first two tokens."""
        table = torch.softmax(self.TARGET.table.log() / temperature, dim=-1)
        x, y = self.PROMPT
        return {(a, b): float(table[x, y, a] * table[y, a, b]) for a in range(3) for b in range(3)}

    def test_first_two_tokens_follow_the_target(self):
        runs = 20_000
        for k, temperature in ((1, 1.0), (4, 1.0), (4, 0.7)):
            with self.subTest(k=k, temperature=temperature):
                generator = seeded()
                counts = Counter(
                    tuple(self.run_once(generator, k, temperature=temperature)[0][:2])
                    for _ in range(runs)
                )
                for pair, expected in self.expected_pairs(temperature).items():
                    self.assertAlmostEqual(counts[pair] / runs, expected, delta=0.02)

    def test_length_and_draft_budget(self):
        generator = seeded()
        for k in (1, 4):
            for n in (1, 3, 4, 5, N):
                with self.subTest(k=k, n=n):
                    generated, stats = self.run_once(generator, k, max_new_tokens=n)
                    self.assertEqual(len(generated), n)
                    self.assertEqual(stats[-1]["stop_reason"], "max_new_tokens")
                    done = 0
                    for s in stats:
                        self.assertEqual(s["planned_k"], min(k, n - done))
                        self.assertLessEqual(s["drafted"], s["planned_k"])
                        done += s["appended"]

    def test_stops_at_first_eos(self):
        generator = seeded()
        for _ in range(200):
            generated, stats = self.run_once(generator, max_new_tokens=N, eos_ids={C})
            if C in generated:
                self.assertEqual(generated.index(C), len(generated) - 1)
                self.assertEqual(stats[-1]["stop_reason"], "eos")

    def test_same_seed_same_output(self):
        first = self.run_once(seeded(7), max_new_tokens=N)
        self.assertEqual(first, self.run_once(seeded(7), max_new_tokens=N))
        self.assertNotEqual(first, self.run_once(seeded(8), max_new_tokens=N))

    def test_temperature_must_be_positive(self):
        with self.assertRaises(ValueError):
            self.run_once(seeded(), temperature=0)


if __name__ == "__main__":
    unittest.main()
