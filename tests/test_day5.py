import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.analyze_results import analyze
from src.bootstrap import article_totals, comparisons, resample, target_articles
from src.evaluate_test import REFERENCE, SOURCES, STUDY, checksum, final_weights, score
from transformers import Qwen2Config, Qwen2ForCausalLM


class Day5Tests(unittest.TestCase):
    def test_target_ownership_at_two_boundaries(self):
        # Input blocks A A B B | B B C C. Discard the first input in each.
        records = [("1", "", 2), ("2", "", 4), ("3", "", 2)]
        owners = target_articles(records, (2, 4))
        np.testing.assert_array_equal(owners, [[1, 2, 2], [2, 3, 3]])
        _, count, sums = article_totals(np.arange(6).reshape(1, 2, 3), owners)
        np.testing.assert_array_equal(count, [1, 3, 2])
        np.testing.assert_array_equal(sums[:, 0], [0, 6, 9])

    def test_length_weighted_pairing(self):
        # Article A has one target and article B three. The original gap is 1/4.
        counts = np.array([1, 3])
        sums = np.array([[1., 2.], [6., 6.]])
        row, = comparisons(["old", "new"], counts, sums, seed=42)
        self.assertEqual(row["delta_nll"], .25)
        self.assertEqual(row["low95"], 0)
        self.assertEqual(row["high95"], 1)
        draws = resample(counts, sums, np.random.default_rng(42), 100)
        self.assertEqual(set(draws[:, 1]-draws[:, 0]), {0., .25, 1.})

    def test_constant_gap_is_preserved_in_every_draw(self):
        counts = np.array([1, 4, 2])
        x = np.array([1., 26., 9.])
        sums = np.column_stack((x, x-counts*.5))
        row, = comparisons(["old", "new"], counts, sums, seed=42)
        for key in ["delta_nll", "low95", "high95"]:
            self.assertAlmostEqual(row[key], -.5)

    def test_loss_matches_qwen(self):
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=16, hidden_size=16,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            intermediate_size=32, use_cache=False)).eval()
        x = torch.arange(16).reshape(2, 8)
        out = score(model, x.numpy())
        self.assertEqual(out.shape, (2, 7))
        self.assertAlmostEqual(float(out.mean()), model(x, labels=x).loss.item(), places=5)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_wrong_checkpoint(self):
        config = dict(model=STUDY["base_model"], revision=SOURCES["model_revision"],
                      data=checksum(REFERENCE), replay=0, seed=42, steps=490)
        report = dict(config=config, updates=[dict(step=i+1) for i in range(490)])
        with tempfile.TemporaryDirectory() as d, patch("src.evaluate_test.ROOT", Path(d)):
            path = Path(d)/"replay0/latest.pt"
            path.parent.mkdir()
            def store():
                torch.save(dict(report=report, model={"w": torch.ones(3)}), path)
            store()
            self.assertEqual(final_weights(0)["w"].shape, (3,))
            config["replay"] = 20
            store()
            with self.assertRaises(ValueError):
                final_weights(0)
            config["replay"] = 0
            report["updates"].pop()
            store()
            with self.assertRaises(ValueError):
                final_weights(0)

    def test_full_size_tables_with_synthetic_losses(self):
        arrays = {"models": np.array(["base", "replay0", "replay10", "replay20"])}
        for lang, n in [("fa", 107), ("en", 110)]:
            arrays[lang+"_owners"] = np.arange(128*511).reshape(128, 511) % n
            arrays[lang+"_matches"] = 4
            arrays[lang+"_flagged"] = np.array([0, 3, 5])
            arrays[lang] = np.broadcast_to(np.array([2., 1., 1.5, 1.75])[:,None,None], (4, 128, 511))
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            np.savez(Path(d)/"targets.npz", **arrays)
            analyze(Path(d))
            for name, length in [("summary", 8), ("paired", 12), ("tradeoff", 3),
                                 ("article_sums", 217), ("block_means", 256)]:
                with (Path(d)/(name+".csv")).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), length)
            with (Path(d)/"tradeoff.csv").open() as f:
                self.assertEqual(float(list(csv.DictReader(f))[1]["persian_gain_retained_pct"]), 50)
