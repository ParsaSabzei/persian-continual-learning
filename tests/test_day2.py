import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from src.baseline import evaluate, losses
from src.prepare import pack, split_for, unique_articles


class FakeTokenizer:
    def token_to_id(self, token):
        return 99

    def encode(self, text, add_special_tokens):
        return SimpleNamespace(ids=[1, 2, 3])


class DataTests(unittest.TestCase):
    def test_duplicates(self):
        rows = [dict(id="a", text=" x"+"a"*205), dict(id="a", text="b"*205),
                dict(id="c", text="x"+"a"*205), dict(id="d", text="short")]
        self.assertEqual(len(list(unique_articles(rows, set()))), 1)

    def test_packing(self):
        rows = [dict(id=str(i), text=str(i)*210) for i in range(500)]
        budgets = dict(train=2, validation=2, diagnostic=2, test=2)
        arrays, index = pack(rows, FakeTokenizer(), budgets, 3, 42, set())
        for s, blocks in arrays.items():
            np.testing.assert_array_equal(blocks, [[1, 2, 3], [99, 1, 2]])
            self.assertTrue(all(split_for(key, 42) == s for _, key, _ in index[s]))
            self.assertEqual(sum(r[2] for r in index[s]), 6)

    def test_fails_when_short(self):
        with self.assertRaises(ValueError):
            pack([], FakeTokenizer(), {"train": 1}, 512, 42, set())


class LossTests(unittest.TestCase):
    def test_next_token_alignment(self):
        ids = torch.tensor([[0, 1, 0]])
        logits = torch.tensor([[[0., 10.], [10., 0.], [99., -99.]]])
        self.assertEqual(losses(logits, ids).shape, (1, 2))
        self.assertLess(float(losses(logits, ids).max()), .001)

    def test_uniform_distribution(self):
        class Uniform(torch.nn.Module):
            def forward(self, input_ids, use_cache):
                assert not self.training and not torch.is_grad_enabled() and not use_cache
                return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 4))
        model = Uniform()
        metrics = evaluate(model, np.zeros((2, 5), dtype=np.int32), "cpu")
        self.assertTrue(model.training)
        self.assertAlmostEqual(metrics["loss"], math.log(4))
        self.assertAlmostEqual(metrics["perplexity"], 4)
        self.assertEqual(metrics["targets"], 8)


class RepetitionTests(unittest.TestCase):
    def test_partial_match(self):
        from src.overlap import count_overlap
        from src.sensitivity import summarize
        train = np.array([[0, 1, 2, 9]])
        val = np.array([[3, 4, 5, 6], [1, 2, 5, 6]])
        report = count_overlap(train, val, 2)
        self.assertEqual(report["matches"], 1)
        self.assertEqual(report["affected_blocks"], [1])
        self.assertEqual(summarize([2, 3], report["affected_blocks"])["loss"], 2)
