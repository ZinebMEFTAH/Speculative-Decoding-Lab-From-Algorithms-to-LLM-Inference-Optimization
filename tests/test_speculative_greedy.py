"""Tests for src/speculative_greedy.py (spec §4.2–§4.4). No real models needed.

Run from the speculative-decoding-lab folder:
    python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from speculative_greedy import (  # noqa: E402
    accept_draft_tokens,
    aligned_predictions,
    eos_id_set,
    speculative_generate,
    verify_and_commit,
)

VOCAB = 10
EOS = 9
N = 32


class TestAcceptance(unittest.TestCase):
    """Spec §4.2: acceptance logic on its own, with controlled target predictions."""

    def check(self, draft, preds, expected, finished, num_generated=0, eos_ids=frozenset({EOS})):
        result = accept_draft_tokens(draft, preds, num_generated, N, eos_ids)
        self.assertEqual(result.appended, expected)
        self.assertEqual(result.stopped, finished)
        return result

    def test_first_token_rejection(self):
        r = self.check([3, 5, 7], [4, 0, 0, 0], [4], False)
        self.assertEqual((r.accepted, r.mismatch), (0, True))

    def test_partial_acceptance(self):
        r = self.check([3, 5, 7], [3, 5, 8, 1], [3, 5, 8], False)
        self.assertEqual((r.accepted, r.mismatch), (2, True))

    def test_full_acceptance_with_bonus(self):
        r = self.check([3, 5, 7], [3, 5, 7, 2], [3, 5, 7, 2], False)
        self.assertEqual((r.accepted, r.mismatch), (3, False))

    def test_full_acceptance_no_room_for_bonus(self):
        r = self.check([3, 5, 7], [3, 5, 7, 2], [3, 5, 7], True, num_generated=N - 3)
        self.assertEqual(r.stop_reason, "max_new_tokens")

    def test_bonus_reaches_limit(self):
        r = self.check([3, 5, 7], [3, 5, 7, 2], [3, 5, 7, 2], True, num_generated=N - 4)
        self.assertEqual(r.stop_reason, "max_new_tokens")

    def test_length_limit_mid_draft_hypothetical(self):
        # Real drafting never proposes more than the remaining budget (see
        # TestDraftBudget); this checks the acceptance logic truncates anyway.
        r = self.check([3, 5, 7], [3, 5, 7, 2], [3, 5], True, num_generated=N - 2)
        self.assertEqual(r.stop_reason, "max_new_tokens")

    def test_correction_reaches_limit(self):
        r = self.check([3, 5], [3, 6, 0], [3, 6], True, num_generated=N - 2)
        self.assertEqual((r.mismatch, r.stop_reason), (True, "max_new_tokens"))

    def test_accepted_eos(self):
        r = self.check([3, EOS, 7], [3, EOS, 7, 2], [3, EOS], True)
        self.assertEqual(r.stop_reason, "eos")

    def test_eos_as_correction(self):
        r = self.check([3, 5], [3, EOS, 0], [3, EOS], True)
        self.assertEqual((r.mismatch, r.stop_reason), (True, "eos"))

    def test_eos_as_bonus(self):
        r = self.check([3, 5], [3, 5, EOS], [3, 5, EOS], True)
        self.assertEqual(r.stop_reason, "eos")

    def test_rejected_draft_eos(self):
        r = self.check([3, EOS], [3, 6, 0], [3, 6], False)
        self.assertEqual(r.stop_reason, "")

    def test_k_equals_1(self):
        self.check([3], [3, 4], [3, 4], False)

    def test_multiple_eos_ids(self):
        self.check([3, 5], [3, 8, 0], [3, 8], True, eos_ids={8, EOS})

    def test_eos_exactly_at_limit(self):
        r = self.check([3, EOS], [3, EOS, 0], [3, EOS], True, num_generated=N - 2)
        self.assertEqual(r.stop_reason, "eos")

    def test_wrong_number_of_predictions(self):
        with self.assertRaises(ValueError):
            accept_draft_tokens([3, 5], [3, 5], 0, N, {EOS})


class TestLogitAlignment(unittest.TestCase):
    """Spec §4.3: the right logit rows check the right draft tokens."""

    def test_rows_n_minus_1_to_n_plus_k_minus_1(self):
        n, k = 4, 3
        # Row i has its argmax at token 10 + i, so every row is distinguishable.
        logits = torch.zeros(n + k, 20)
        for i in range(n + k):
            logits[i, 10 + i] = 1.0
        self.assertEqual(aligned_predictions(logits, n, k), [13, 14, 15, 16])

    def test_k_equals_1(self):
        logits = torch.zeros(3, 20)
        for i in range(3):
            logits[i, 10 + i] = 1.0
        self.assertEqual(aligned_predictions(logits, 2, 1), [11, 12])


class FakeModel:
    """Deterministic fake LM: next token = (last token + shift) % VOCAB.

    `overrides` maps a prefix length to a forced next token, e.g. {5: EOS}
    means "after 5 tokens, predict EOS". Returns logits like a HF model.

    With use_cache=True it behaves like a HF model with a real DynamicCache:
    the cache stores the actual token IDs, and predictions are computed from
    the cached tokens + the new input. So a wrong token left in the cache
    changes the output. `calls` records (cached tokens, fed tokens) per call.
    """

    def __init__(self, shift=1, overrides=None):
        self.shift = shift
        self.overrides = overrides or {}
        self.calls = []

    def next_token(self, prefix):
        return (prefix[-1] + self.shift) % VOCAB

    def __call__(self, input_ids, past_key_values=None, use_cache=False, **kwargs):
        new_ids = input_ids[0].tolist()
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        cached = cache_tokens(past_key_values) if use_cache else []
        self.calls.append((cached, new_ids))

        ids = cached + new_ids
        logits = torch.zeros(1, len(new_ids), VOCAB)
        for j in range(len(new_ids)):
            i = len(cached) + j
            next_token = self.overrides.get(i + 1, self.next_token(ids[: i + 1]))
            logits[0, j, next_token] = 1.0

        if use_cache:
            states = torch.tensor(new_ids, dtype=torch.float).view(1, 1, -1, 1)
            past_key_values.update(states, states.clone(), 0)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values if use_cache else None)


def cache_tokens(cache):
    """The token IDs stored in a fake model's cache."""
    if cache.get_seq_length() == 0:
        return []
    return cache.layers[0].keys.flatten().long().tolist()


class FakeSumModel(FakeModel):
    """Like FakeModel, but the prediction depends on the whole prefix:
    next token = (sum of all tokens so far + shift) % VOCAB.
    A wrong or truncated context gives different tokens."""

    def next_token(self, prefix):
        return (sum(prefix) + self.shift) % VOCAB


def plain_greedy(model, prompt_ids, max_new_tokens, eos_ids):
    """Ordinary greedy decoding with the fake model: the reference output."""
    sequence = list(prompt_ids)
    generated = []
    while len(generated) < max_new_tokens:
        token = int(model(torch.tensor([sequence])).logits[0, -1].argmax())
        sequence.append(token)
        generated.append(token)
        if token in eos_ids:
            break
    return generated


class TestEndToEnd(unittest.TestCase):
    """Spec §4.4: whole algorithm with fake models."""

    PROMPT = [0, 1]

    def run_both(self, draft, target, k, max_new_tokens, eos_ids=frozenset(), prompt=PROMPT):
        generated, stats = speculative_generate(draft, target, prompt, k, max_new_tokens, eos_ids)
        expected = plain_greedy(target, prompt, max_new_tokens, eos_ids)
        self.assertEqual(generated, expected)
        self.assertEqual(sum(s["appended"] for s in stats), len(generated))
        self.assertTrue(stats[-1]["stopped"])
        self.assertTrue(all(not s["stopped"] for s in stats[:-1]))
        return generated, stats

    def test_matches_greedy_with_occasional_wrong_draft(self):
        draft = FakeModel(overrides={4: 0, 9: 0, 15: 0})
        for k in (1, 4):
            self.run_both(draft, FakeModel(), k, N)

    def test_identical_draft_accepts_all_plus_bonus(self):
        _, stats = self.run_both(FakeModel(), FakeModel(), 4, N)
        for s in stats[:-1]:
            self.assertEqual((s["accepted"], s["appended"], s["mismatch"]), (s["drafted"], s["drafted"] + 1, False))

    def test_always_wrong_draft_adds_one_token_per_round(self):
        _, stats = self.run_both(FakeModel(shift=2), FakeModel(), 4, N)
        self.assertEqual(len(stats), N)
        for s in stats:
            self.assertEqual((s["accepted"], s["appended"], s["mismatch"]), (0, 1, True))

    def test_output_length_exactly_n(self):
        for k in (1, 4):
            for n in (1, 3, 4, 5, N):
                for draft in (FakeModel(), FakeModel(shift=2), FakeModel(overrides={4: 0})):
                    with self.subTest(k=k, n=n):
                        generated, stats = self.run_both(draft, FakeModel(), k, n)
                        self.assertEqual(len(generated), n)
                        self.assertEqual(stats[-1]["stop_reason"], "max_new_tokens")

    def test_target_eos_stops_generation(self):
        target = FakeModel(overrides={6: EOS})
        for draft in (FakeModel(), target):
            generated, stats = self.run_both(draft, target, 4, N, eos_ids={EOS})
            self.assertEqual(generated[-1], EOS)
            self.assertEqual(stats[-1]["stop_reason"], "eos")

    def test_natural_eos_from_target(self):
        # Without overrides, the fake target reaches token 9 (EOS) after 8 steps.
        generated, stats = self.run_both(FakeModel(), FakeModel(), 4, N, eos_ids={EOS})
        self.assertEqual(generated, [2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(stats[-1]["stop_reason"], "eos")

    def test_draft_eos_rejected_target_correction_continues(self):
        draft = FakeModel(overrides={4: EOS})  # draft wrongly predicts EOS after 4 tokens
        # Limit 5: stops before the target's own natural EOS (its 8th new token).
        generated, stats = self.run_both(draft, FakeModel(), 4, 5, eos_ids={EOS})
        # Round 1: draft [2, 3, EOS], target predicts [2, 3, 4, ...]:
        # EOS is rejected and replaced by the target's correction 4.
        self.assertEqual(stats[0], {
            "planned_k": 4, "drafted": 3, "accepted": 2, "appended": 3,
            "mismatch": True, "stopped": False, "stop_reason": "",
        })
        self.assertEqual(generated[:3], [2, 3, 4])
        self.assertNotIn(EOS, generated[:3])
        # Generation continues past round 1 up to the length limit.
        self.assertGreater(len(stats), 1)
        self.assertEqual(stats[-1]["stop_reason"], "max_new_tokens")

    def test_draft_eos_accepted_by_target(self):
        model = FakeModel(overrides={4: EOS})  # both predict EOS after 4 tokens
        generated, stats = self.run_both(model, model, 4, N, eos_ids={EOS})
        # Draft [2, 3, EOS] stops early; target agrees; no bonus after EOS.
        self.assertEqual(generated, [2, 3, EOS])
        self.assertEqual(stats, [{
            "planned_k": 4, "drafted": 3, "accepted": 3, "appended": 3,
            "mismatch": False, "stopped": True, "stop_reason": "eos",
        }])

    def test_eos_exactly_at_max_new_tokens(self):
        n = 5
        # The n-th new token is predicted after len(PROMPT) + n - 1 tokens: make it EOS.
        target = FakeModel(overrides={len(self.PROMPT) + n - 1: EOS})
        for k in (1, 4):
            for draft in (FakeModel(), target):
                with self.subTest(k=k):
                    generated, stats = self.run_both(draft, target, k, n, eos_ids={EOS})
                    self.assertEqual(len(generated), n)
                    self.assertEqual(generated[-1], EOS)
                    self.assertEqual(stats[-1]["stop_reason"], "eos")

    def test_full_context_models(self):
        # Predictions depend on the whole sequence, so passing a wrong or
        # partial context to either model changes the output. The prompt has
        # no zeros, so dropping any token changes the sum.
        prompt = [3, 1, 4]
        target = FakeSumModel()
        drafts = (FakeSumModel(), FakeSumModel(shift=2), FakeSumModel(overrides={5: 0, 11: 0}))
        for k in (1, 4):
            for draft in drafts:
                for n in (1, 4, 5, N):
                    with self.subTest(k=k, n=n):
                        self.run_both(draft, target, k, n, prompt=prompt)


class TestTargetCache(unittest.TestCase):
    """Target KV-cache reuse: after every round the cache holds exactly the
    committed sequence minus its final token, never rejected draft tokens."""

    PROMPT = [3, 1, 4]

    def first_round(self, draft, num_generated=0, max_new_tokens=N, eos_ids=frozenset()):
        target = FakeSumModel()
        result, cache = verify_and_commit(
            target, None, self.PROMPT, draft, num_generated, max_new_tokens, eos_ids, "cpu"
        )
        new_sequence = self.PROMPT + result.appended
        # Invariant: cache = committed sequence without its final token.
        self.assertEqual(cache.get_seq_length(), len(new_sequence) - 1)
        self.assertEqual(cache_tokens(cache), new_sequence[:-1])
        return result, cache, target

    def greedy_next(self, count):
        return plain_greedy(FakeSumModel(), self.PROMPT, count, set())

    def test_full_acceptance(self):
        draft = self.greedy_next(3)
        result, cache, _ = self.first_round(draft)
        self.assertEqual((result.accepted, len(result.appended)), (3, 4))
        # The bonus token is the final token, so it is not in the cache yet.
        self.assertEqual(cache.get_seq_length(), len(self.PROMPT) + 3)

    def test_partial_acceptance(self):
        good = self.greedy_next(3)
        wrong = (good[2] + 1) % VOCAB
        result, cache, _ = self.first_round([good[0], good[1], wrong])
        self.assertEqual((result.accepted, len(result.appended)), (2, 3))
        self.assertEqual(cache.get_seq_length(), len(self.PROMPT) + 2)

    def test_first_token_rejection(self):
        good = self.greedy_next(1)[0]
        result, cache, _ = self.first_round([(good + 1) % VOCAB, 0, 0])
        self.assertEqual((result.accepted, len(result.appended)), (0, 1))
        # Only the original context remains cached.
        self.assertEqual(cache_tokens(cache), self.PROMPT)

    def test_stop_on_accepted_eos(self):
        good = self.greedy_next(2)
        _, cache, _ = self.first_round([good[0], good[1], 5], eos_ids={good[1]})
        self.assertEqual(cache.get_seq_length(), len(self.PROMPT) + 1)

    def test_stop_at_limit_mid_draft(self):
        # Hypothetical (more drafts than budget): acceptance truncates and the
        # cache is cropped to match.
        draft = self.greedy_next(3)
        result, cache, _ = self.first_round(draft, num_generated=N - 2)
        self.assertEqual(len(result.appended), 2)
        self.assertEqual(cache.get_seq_length(), len(self.PROMPT) + 1)

    def test_second_round_feeds_last_token_plus_draft(self):
        good = self.greedy_next(5)
        result, cache, target = self.first_round(good[:2])  # accepts 2 + bonus
        sequence = self.PROMPT + result.appended
        draft = [good[3], (good[4] + 1) % VOCAB]  # 1 good, 1 wrong
        result, cache = verify_and_commit(target, cache, sequence, draft, 3, N, set(), "cpu")
        cached_before, fed = target.calls[-1]
        self.assertEqual(cached_before, sequence[:-1])
        self.assertEqual(fed, [sequence[-1]] + draft)
        self.assertEqual(result.appended, good[3:5])
        self.assertEqual(cache_tokens(cache), (sequence + result.appended)[:-1])

    def test_rejected_proposals_never_retained(self):
        # Full generations with drafts that are often wrong. At every target
        # call, the cache must be a prefix of the final committed sequence
        # (so no rejected token was ever kept), and after the first round only
        # the final context token + draft tokens are fed.
        drafts = (FakeSumModel(shift=2), FakeSumModel(overrides={5: 0, 7: 1, 11: 0}))
        for k in (1, 4):
            for draft in drafts:
                with self.subTest(k=k):
                    target = FakeSumModel()
                    generated, stats = speculative_generate(draft, target, self.PROMPT, k, N, set())
                    final = self.PROMPT + generated
                    self.assertEqual(generated, plain_greedy(FakeSumModel(), self.PROMPT, N, set()))
                    self.assertTrue(any(s["mismatch"] for s in stats))
                    for round_index, (cached, fed) in enumerate(target.calls):
                        self.assertEqual(cached, final[: len(cached)])
                        if round_index > 0:
                            self.assertEqual(fed[0], final[len(cached)])
                            self.assertEqual(len(fed), stats[round_index]["drafted"] + 1)


class TestDraftCache(unittest.TestCase):
    """The draft cache must follow the committed sequence, without rejected tokens."""

    PROMPT = [3, 1, 4]

    def check_rounds(self, draft, k):
        generated, stats = speculative_generate(draft, FakeSumModel(), self.PROMPT, k, N, set())
        final = self.PROMPT + generated
        calls = iter(draft.calls)
        committed = len(self.PROMPT)

        for i, s in enumerate(stats):
            # First draft step: cache + new tokens = exactly what we committed so far.
            cached, fed = next(calls)
            self.assertEqual(cached + fed, final[:committed])
            if i > 0:
                # One token after a rejection. Two after a full acceptance: the last
                # draft token was never fed to the draft model, plus the bonus.
                self.assertEqual(len(fed), 1 if stats[i - 1]["mismatch"] else 2)

            # The next steps only feed the token just drafted.
            for _ in range(s["drafted"] - 1):
                _, fed = next(calls)
                self.assertEqual(len(fed), 1)
            committed += s["appended"]
        return stats

    def test_all_accepted(self):
        for k in (1, 4):
            with self.subTest(k=k):
                stats = self.check_rounds(FakeSumModel(), k)
                self.assertFalse(any(s["mismatch"] for s in stats))

    def test_with_rejections(self):
        for k in (1, 4):
            for make_draft in (
                lambda: FakeSumModel(shift=2),
                lambda: FakeSumModel(overrides={5: 0, 7: 1, 11: 0}),
            ):
                with self.subTest(k=k):
                    stats = self.check_rounds(make_draft(), k)
                    self.assertTrue(any(s["mismatch"] for s in stats))


class TestStreamer(unittest.TestCase):
    """The streamer gets the prompt, then the tokens of each round."""

    def test_receives_prompt_then_each_round(self):
        received = []
        streamer = SimpleNamespace(put=lambda tokens: received.append(tokens.tolist()))
        prompt = [0, 1]
        generated, stats = speculative_generate(
            FakeModel(overrides={4: 0}), FakeModel(), prompt, 4, N, set(), streamer=streamer
        )
        self.assertEqual(received[0], prompt)
        self.assertEqual([len(r) for r in received[1:]], [s["appended"] for s in stats])
        self.assertEqual(sum(received[1:], []), generated)


class TestEosConfig(unittest.TestCase):
    """A missing or invalid EOS configuration must raise a clear error."""

    def test_valid_configs(self):
        self.assertEqual(eos_id_set(151643), {151643})
        self.assertEqual(eos_id_set([151643, 151645]), {151643, 151645})

    def test_missing_or_invalid_configs(self):
        for bad in (None, [], [None], "151643"):
            with self.subTest(eos=bad), self.assertRaises(ValueError):
                eos_id_set(bad)


class TestDraftBudget(unittest.TestCase):
    """Spec §4.4: real drafting never proposes more than the remaining budget."""

    def test_drafted_within_planned_k_and_budget(self):
        for k in (1, 4):
            for n in (1, 2, 3, 4, 5, 7, N):
                for draft in (FakeModel(), FakeModel(shift=2), FakeModel(overrides={3: 0, 8: 0})):
                    with self.subTest(k=k, n=n):
                        _, stats = speculative_generate(draft, FakeModel(), [0, 1], k, n, set())
                        num_generated = 0
                        for s in stats:
                            self.assertEqual(s["planned_k"], min(k, n - num_generated))
                            self.assertLessEqual(s["drafted"], s["planned_k"])
                            num_generated += s["appended"]
                        self.assertEqual(num_generated, n)


if __name__ == "__main__":
    unittest.main()
