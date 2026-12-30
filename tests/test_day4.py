import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.diagnostics import diagnostic_data, layer_stats, measure
from src.day4 import export_layers
from src.engine import update


class ProbeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, num_hidden_layers=2,
            intermediate_size=32, num_attention_heads=2, num_key_value_heads=1,
            use_cache=False, tie_word_embeddings=True))
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.eval()
        self.original = [{n: p.detach().clone() for n, p in b.named_parameters()}
                         for b in self.model.model.layers]
        rng = np.random.default_rng(42)
        self.data = {lang: rng.integers(0, 32, (3, 10)) for lang in ("fa", "en")}

    def test_packed_data(self):
        for rows in diagnostic_data().values():
            self.assertEqual(rows.shape, (8, 512))

    def test_reference_full_batch(self):
        model = self.model
        before = {k: v.clone() for k, v in model.state_dict().items()}
        rows = measure(model, self.data, self.original)
        self.assertFalse(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))
        for i, block in enumerate(model.model.layers):
            grads = []
            for lang in ("fa", "en"):
                x = torch.tensor(self.data[lang])
                loss = model(input_ids=x, labels=x).loss
                grad = torch.autograd.grad(loss, tuple(block.parameters()))
                grads.append(torch.cat([g.flatten() for g in grad]))
            a, b = grads
            self.assertAlmostEqual(rows[i]["cosine"], float(torch.cosine_similarity(a, b, dim=0)), places=5)
            self.assertAlmostEqual(rows[i]["fa_norm"], a.norm().item(), places=5)
            self.assertEqual(rows[i]["drift"], 0)

    def test_after_update_and_csv(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        update(self.model, opt, self.data["fa"], 1, False)
        rows = measure(self.model, self.data, self.original)
        self.assertTrue(self.model.training)
        for i, block in enumerate(self.model.model.layers):
            start = torch.cat([p.flatten() for p in self.original[i].values()])
            current = torch.cat([p.detach().flatten() for p in block.parameters()])
            self.assertGreater(rows[i]["drift"], 0)
            self.assertAlmostEqual(rows[i]["drift"], ((current-start).norm()/start.norm()).item(), places=6)
        with tempfile.TemporaryDirectory() as d:
            export_layers(Path(d), {"layers": {"1": rows}})
            with (Path(d)/"layers.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_known_signs_and_zero(self):
        block = torch.nn.Linear(2, 1, bias=False)
        start = {"weight": torch.tensor([[3., 4.]])}
        fa = {"weight": torch.tensor([[1., 0.]])}
        for v, expected in [([1., 0.], 1.), ([-2., 0.], -1.), ([0., 1.], 0.), ([0., 0.], None)]:
            block.weight.grad = torch.tensor([v])
            self.assertEqual(layer_stats(block, fa, start)["cosine"], expected)

    def test_refuse_pending_grads(self):
        p = next(self.model.parameters())
        p.grad = torch.ones_like(p)
        with self.assertRaises(RuntimeError):
            measure(self.model, self.data, self.original)
        self.assertTrue(torch.all(p.grad == 1))
