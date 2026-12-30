"""Small CPU checks. No downloads or study checkpoints."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src import day9
from src.day9_metrics import prediction_stats, restoration_rows


def small_model():
    torch.manual_seed(19)
    config = Qwen2Config(vocab_size=29, hidden_size=8, intermediate_size=12,
                         num_hidden_layers=24, num_attention_heads=2,
                         num_key_value_heads=1, tie_word_embeddings=True, use_cache=False)
    m = Qwen2ForCausalLM(config)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return m.eval()


class Day9Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)

    def test_exact_swaps_and_controls(self):
        keys = [f"model.layers.{i}.mlp.{m}.weight" for i in [2, 3, 20, 21, 23]
                for m in ["up_proj", "down_proj"]] + ["model.norm.weight"]
        base, final = dict.fromkeys(keys, 0), dict.fromkeys(keys, 1)
        for case, layers in day9.RESTORE.items():
            w = day9.swap(final, base, layers)
            for k in keys:
                changed = k.startswith("model.layers.") and int(k.split(".")[2]) in layers
                self.assertEqual(w[k], 0 if changed else 1, (case, k))
        down = day9.swap(base, final, (2, 21), True)
        self.assertEqual([k for k in keys if down[k]], [keys[1], keys[7]])
        self.assertEqual(sum(base.values()), 0)
        self.assertEqual(sum(final.values()), len(keys))

    def test_interaction_and_reference(self):
        scores = dict(none=np.array([2., 3.]), layer2=np.array([1., 2.]),
                      layer21=np.array([3., 4.]), both=np.array([2., 2.]),
                      base=np.array([1., 1.]))
        rows, interaction = restoration_rows("en", scores)
        np.testing.assert_array_equal(interaction, [0., -1.])
        self.assertEqual(rows[1]["delta_vs_none"], -1.)
        self.assertEqual(rows[1]["delta_vs_base"], 0.5)

    def test_probes_and_bad_checkpoint(self):
        ids = day9.probe_ids(784)
        self.assertEqual(len(set(ids)), 64)
        self.assertFalse(set(ids) & set(np.random.default_rng(42).choice(784, 64, replace=False)))
        np.testing.assert_array_equal(ids, day9.probe_ids(784))
        with patch.object(torch, "load", return_value={"report": {"config": {}}}):
            with self.assertRaises(ValueError):
                day9.checkpoint("replay0")

    def test_harm_sign_and_degenerate_cases(self):
        s = prediction_stats([1, 0, -1, 2], [1, 2, -1, 3])
        self.assertEqual(s["agreement"], .75)
        self.assertEqual(s["majority"], .75)
        self.assertEqual(s["recall"], 2/3)
        self.assertEqual(s["specificity"], 1.)
        self.assertAlmostEqual(s["balanced_accuracy"], 5/6)
        t = prediction_stats([0., 0.], [-1., -1.])
        self.assertIsNone(t["pearson"])
        self.assertIsNone(t["balanced_accuracy"])
        self.assertEqual(t["mae"], t["zero_mae"])

    def test_directional_derivative_and_tying(self):
        m = small_model()
        blocks = np.arange(16).reshape(2, 8)
        base = copy.deepcopy(m.state_dict())
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p)*.003)
        final = copy.deepcopy(m.state_dict())
        m.load_state_dict(base)
        pred = day9.predict(m, final, blocks)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertFalse(m.training)
        # A central finite difference checks sign, scaling, and the tied embedding.
        for key, target in [("full", final), ("pair", day9.swap(base, final, (2, 21))),
                            ("down", day9.swap(base, final, (2, 21), True))]:
            def values(alpha):
                m.load_state_dict({k: w + alpha*(target[k]-w) for k, w in base.items()})
                return day9.nll(m, blocks)
            delta = (values(.02)-values(-.02))/.04
            np.testing.assert_allclose(pred[key], delta, atol=1e-5, rtol=.005)
        m.load_state_dict(base)
        day9.move_partway(m, final)
        for k, p in m.state_dict().items():
            torch.testing.assert_close(p, base[k].lerp(final[k], day9.NEAR))
        self.assertIs(m.lm_head.weight, m.model.embed_tokens.weight)

    def test_zero_displacement(self):
        m = small_model()
        base = copy.deepcopy(m.state_dict())
        x = np.arange(16).reshape(2, 8)
        summary, rows = day9.prediction(m, base, base, "same", x, [9, 2])
        self.assertEqual(len(summary), 8)
        self.assertTrue(all(s["mae"] == s["zero_mae"] == 0 for s in summary))
        self.assertEqual([r["block"] for r in rows], [9, 2])
