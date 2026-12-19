"""Tests for the Medusa training code and data (docs/medusa_v1.md, §4). No downloads.

Run from the speculative-decoding-lab folder:
    python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, Qwen3Config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from medusa_data import BLOCK_LENGTH, clean_wikitext, make_blocks, split_code, wikitext_articles  # noqa: E402
from medusa_heads import MedusaHeads  # noqa: E402
from train_medusa import align, evaluate, train  # noqa: E402


class TestAlignment(unittest.TestCase):
    def test_matches_the_table_in_the_spec(self):
        words = "The cat is sleeping on the mat".split()
        positions = torch.arange(len(words))[None]
        expected = {  # position -> what heads 1, 2 and 3 must predict
            "The": ["is", "sleeping", "on"],
            "cat": ["sleeping", "on", "the"],
            "is": ["on", "the", "mat"],
            "sleeping": ["the", "mat", None],
        }
        for m in (1, 2, 3):
            # Use the positions as fake hidden states, to see which one gets which label.
            inputs, labels = align(m, positions[..., None], positions)
            pairs = {words[i]: words[j] for i, j in zip(inputs[0, :, 0], labels[0])}
            for word, targets in expected.items():
                self.assertEqual(pairs.get(word), targets[m - 1])


class TestTraining(unittest.TestCase):
    """Train on a tiny random Qwen3 model and a short repeated text."""

    def setUp(self):
        torch.manual_seed(0)
        config = Qwen3Config(vocab_size=20, hidden_size=32, intermediate_size=64, head_dim=8,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
        self.target = AutoModelForCausalLM.from_config(config).eval()
        self.heads = MedusaHeads(32, num_heads=3)
        self.batch = torch.arange(10).repeat(4)[None]

    def test_heads_learn_and_target_stays_frozen(self):
        weights_before = {k: v.clone() for k, v in self.target.state_dict().items()}
        before = evaluate(self.target, self.heads, [self.batch])
        train(self.target, self.heads, [self.batch] * 150, learning_rate=1e-2)
        after = evaluate(self.target, self.heads, [self.batch])

        for b, a, layer in zip(before, after, self.heads.layers):
            self.assertLess(a["loss"], b["loss"] / 2)
            self.assertGreater(a["accuracy"], 0.9)
            self.assertTrue(layer.weight.abs().sum() > 0)
        for name, weight in self.target.state_dict().items():
            self.assertTrue(torch.equal(weight, weights_before[name]), name)


class FakeTokenizer:
    """Turns a doc into 100 tokens, all equal to its length."""
    eos_token_id = 0

    def __call__(self, doc):
        return {"input_ids": [len(doc)] * 100}


class TestData(unittest.TestCase):
    def test_clean_wikitext(self):
        raw = 'a well @-@ known " big " city ( in 1 @,@ 000 ) , it \'s old .'
        self.assertEqual(clean_wikitext(raw), 'a well-known "big" city (in 1,000), it\'s old.')

    def test_articles_are_split_at_titles(self):
        lines = [" = One = \n", "", " first . \n", " = = Part = = \n", " second . \n",
                 " = Two = \n", " third . \n"]
        self.assertEqual(wikitext_articles(lines), ["first.\n\nsecond.", "third."])

    def test_code_split(self):
        rows = [{"repo_name": f"user/repo{i % 100}", "content": f"x = {i}"} for i in range(1000)]
        rows.append({"repo_name": "user/math", "content": "def Fibonacci(n): ..."})
        training, validation = split_code(rows)
        self.assertEqual(len(training) + len(validation), 1000)  # no Fibonacci file
        repo = {row["content"]: row["repo_name"] for row in rows}
        self.assertTrue(validation)
        self.assertFalse({repo[c] for c in training} & {repo[c] for c in validation})

    def test_blocks(self):
        tokenizer = FakeTokenizer()
        blocks = make_blocks(["a", "bb", "ccc"] * 4, tokenizer, 2)
        self.assertEqual(blocks.shape, (2, BLOCK_LENGTH))
        self.assertEqual(blocks[0, :102].tolist(), [1] * 100 + [0, 2])
        with self.assertRaises(ValueError):
            make_blocks(["a"], tokenizer, 2)


if __name__ == "__main__":
    unittest.main()
