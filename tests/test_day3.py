import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from src.check_resume import compare
from src.engine import restore, save, update
from src.replay import assemble, schedule


class ReplayTests(unittest.TestCase):
    def test_exact_counts_and_no_reuse(self):
        for rate in [0, 10, 20]:
            plan = schedule(rate)
            self.assertEqual(len(plan), 490)
            for i in range(0, 490, 5):
                window = sum(plan[i:i+5], [])
                self.assertEqual(len(window), 40)
                self.assertEqual(sum(l == "en" for l, _ in window), 40*rate//100)
            for lang, count in (("en", 3920*rate//100), ("fa", 3920*(100-rate)//100)):
                rows = [r for batch in plan for l, r in batch if l == lang]
                self.assertEqual(rows, list(range(count)))

    def test_nested_positions(self):
        for small, big in zip(schedule(10), schedule(20)):
            for (s, _), (b, _) in zip(small, big):
                if s == "en":
                    self.assertEqual(b, "en")

    def test_block_selection(self):
        pool = dict(fa=np.array([[1, 2]]), en=np.array([[3, 4]]))
        np.testing.assert_array_equal(assemble(pool, [("en", 0), ("fa", 0)]), [[3, 4], [1, 2]])


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(7, 7)

    def forward(self, input_ids, use_cache):
        return SimpleNamespace(logits=self.table(input_ids))


class UpdateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = np.arange(8*6).reshape(8, 6) % 7
        self.model = Toy()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3, foreach=False)

    def test_accumulation_matches_one_large_batch(self):
        other = copy.deepcopy(self.model)
        opt = torch.optim.AdamW(other.parameters(), lr=1e-3, foreach=False)
        small = update(self.model, self.opt, self.x, 1, False)
        big = update(other, opt, self.x, 8, False)
        np.testing.assert_allclose(small, big, rtol=1e-6)
        torch.testing.assert_close(self.model.table.weight, other.table.weight)
        self.assertEqual(self.opt.state[self.model.table.weight]["step"].item(), 1)
        self.assertIsNone(self.model.table.weight.grad)

    def test_invalid_microbatch(self):
        with self.assertRaises(ValueError):
            update(self.model, self.opt, self.x, 3, False)

    def test_bad_loss_aborts_before_step(self):
        with torch.no_grad():
            self.model.table.weight[0].fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            update(self.model, self.opt, self.x, 8, False)
        self.assertEqual(len(self.opt.state), 0)

    def test_resume_matches_next_update(self):
        with tempfile.TemporaryDirectory() as d:
            folder, device = Path(d), torch.device("cpu")
            update(self.model, self.opt, self.x, 2, False)
            config = {"replay": 10}
            save(folder, self.model, self.opt, dict(config=config), device)
            noise = torch.rand(3)
            update(self.model, self.opt, self.x, 2, False)
            other = Toy()
            opt = torch.optim.AdamW(other.parameters())
            with self.assertRaises(ValueError):
                restore(folder, other, opt, {"replay": 20}, device)
            restore(folder, other, opt, config, device)
            compare(noise, torch.rand(3))
            update(other, opt, self.x, 2, False)
            compare(self.model.state_dict(), other.state_dict())
            compare(self.opt.state_dict(), opt.state_dict())
