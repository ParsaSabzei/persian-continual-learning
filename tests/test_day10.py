"""Small CPU checks for Day 10. Run from the repository root."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src import day10 as d
from src import day10_report as report
from src import fisher
from src.sources import checksum


def tiny():
    torch.manual_seed(7)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=17, hidden_size=8, intermediate_size=12,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            tie_word_embeddings=True, use_cache=False)).eval()


class Day10Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)

    def test_assignment(self):
        ids = np.arange(64)[::-1]
        a = d.assignments(ids, np.arange(64)*2, np.arange(64))
        self.assertEqual([x["block"] for x in a if x["risk"]==3], list(range(63,47,-1)))
        b = d.assignments(ids, np.zeros(64), np.zeros(64))
        self.assertEqual({x["block"] for x in b if x["risk"]==3}, set(range(16)))
        self.assertEqual([x["random"] for x in a], [x["random"] for x in b])
        for method in d.METHODS:
            self.assertEqual(sorted(x[method] for x in a), [1]*48+[3]*16)
        with self.assertRaises(ValueError):
            d.assignments(ids, ids, np.full(64,np.nan))
        with self.assertRaises(ValueError):
            d.assignments(np.zeros(64), ids, ids)

    def test_weight_after_squaring(self):
        model = tiny()
        x = np.arange(12).reshape(2,6)
        labels = [torch.arange(5), torch.arange(5)+6]
        def estimate(w):
            with patch.object(fisher, "sample_labels", side_effect=labels):
                return fisher.estimate(model, x, 42, block_weights=w)
        a,b = estimate([1,0]), estimate([0,1])
        uniform,weighted = estimate(None), estimate([3,1])
        for name in uniform:
            torch.testing.assert_close(uniform[name], (a[name]+b[name])/2, rtol=2e-6, atol=1e-8)
            torch.testing.assert_close(weighted[name], (3*a[name]+b[name])/4, rtol=2e-6, atol=1e-8)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for w in [[1], [1,-1], [0,0], [1,np.inf]]:
            with self.assertRaises(ValueError):
                estimate(w)

    def test_common_draws_and_global_normalization(self):
        model = tiny()
        x = np.arange(14).reshape(2,7)
        a, raw, h = d.estimate_one(model, x, [1,1])
        b, _, other = d.estimate_one(model, x, [3,1])
        self.assertEqual(h,other)
        self.assertTrue(any(not torch.equal(a[k],b[k]) for k in a))
        self.assertAlmostEqual(torch.cat([v.flatten() for v in b.values()]).double().mean().item(),1,places=6)
        means = [torch.cat([v.flatten() for k,v in a.items() if k.startswith(f"model.layers.{i}.")]).mean().item()
                 for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(fisher, "CACHE", Path(tmp)/"f.pt"):
            torch.save(dict(weights=a),fisher.CACHE)
            ref = dict(fisher=dict(layer_means=means,raw_mean=raw),fisher_sha256=checksum(fisher.CACHE))
            self.assertEqual(d.compare_uniform(a,raw,ref)["relative_l2_error"],0)
            a["model.embed_tokens.weight"].zero_()
            with self.assertRaises(ValueError):
                d.compare_uniform(a,raw,ref)

    def test_reference_and_paired_summary(self):
        ref = json.loads(d.REFERENCE.read_text())
        self.assertEqual(ref["fisher"]["config"]["indices"],
                         np.random.default_rng(42).choice(784,64,replace=False).tolist())
        scores = ref["scores"]
        scores["random"] = scores["uniform"]
        scores["risk"] = {l:np.asarray(v)-.01 for l,v in scores["uniform"].items()}
        tables = report.tables(scores)
        self.assertEqual(len(tables["validation_blocks"]),128)
        self.assertEqual(len(tables["paired"]),30)
        for r in tables["paired"]:
            if r["first"]=="risk" and r["second"]=="random" and r["metric"]!="harmed":
                for k in ("delta","low95","high95"):
                    self.assertAlmostEqual(r[k],-.01)
        en = next(r for r in tables["summary"] if r["language"]=="en" and r["model"]=="uniform")
        self.assertEqual(en["harmed"],29)
        self.assertAlmostEqual(en["worst8"],.0757101301)
        self.assertAlmostEqual(en["nll"],2.8406163685)

    def test_report_rejects_mixed_runs(self):
        scores = json.loads(d.REFERENCE.read_text())["scores"]
        def log(name):
            return {k:dict(block_losses=v, targets=32704, loss=np.mean(v)) for k,v in scores[name].items()}
        r = dict(config=dict(method="risk"), validation={"0":log("base"),"490":log("uniform")},
                 updates=[dict(step=i+1,english_blocks=0) for i in range(490)])
        report.final_scores(r, r["config"], scores["base"])
        with self.assertRaises(ValueError):
            report.final_scores(r, {"method":"random"}, scores["base"])
        r["updates"][14]["english_blocks"] = 1
        with self.assertRaises(ValueError):
            report.final_scores(r, r["config"], scores["base"])

    def test_plan_integrity(self):
        ref = json.loads(d.REFERENCE.read_text())
        ids = ref["fisher"]["config"]["indices"]
        rows = d.assignments(ids, np.zeros(64), np.arange(64))
        plan = dict(reference=checksum(d.REFERENCE), blocks=rows, random_seed=d.RANDOM_SEED, pilot_steps=50)
        with tempfile.TemporaryDirectory() as tmp, patch.object(d,"ROOT",Path(tmp)):
            f = d.ROOT/"plan.json"
            f.write_text(json.dumps(plan))
            self.assertEqual(d.read_plan(ref),plan)
            rows[0]["risk"]=3
            f.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                d.read_plan(ref)
