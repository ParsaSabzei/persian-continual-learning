import copy
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.baseline import losses
from src.engine import restore, save, update
from src.ewc import Anchor
from src.fisher import estimate, load_or_estimate, normalize


def tiny():
    config = Qwen2Config(vocab_size=17, hidden_size=16, num_hidden_layers=2,
                         intermediate_size=24, num_attention_heads=2,
                         num_key_value_heads=1, tie_word_embeddings=True, use_cache=False)
    m = Qwen2ForCausalLM(config)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return m


class Day7Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = tiny()
        self.x = np.arange(8*7).reshape(8,7) % 17

    def test_fisher_matches_direct_score(self):
        # Fix draws so the reference never calls the estimator's sampling code.
        model = self.model.eval()
        labels = torch.tensor([2, 1, 0, 5, 6, 8])
        with patch("src.fisher.sample_labels", return_value=labels):
            f = estimate(model, self.x[:2], seed=9)
        self.assertFalse(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        ref = {n: torch.zeros_like(p) for n,p in model.named_parameters()}
        for row in self.x[:2]:
            model.zero_grad(set_to_none=True)
            logits = model(torch.tensor(row)[None]).logits[0,:-1]
            logits.log_softmax(-1)[torch.arange(6), labels].sum().backward()
            for n,p in model.named_parameters():
                ref[n] += p.grad.square() / (2*6)
        for n in f:
            torch.testing.assert_close(f[n], ref[n], rtol=2e-5, atol=1e-7)
        self.assertNotIn("lm_head.weight", f)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)

    def test_block_estimator_expectation(self):
        # Enumerate both labels for each of two binary contexts sharing one weight.
        p = [0.2, 0.7]
        expected = 0
        for draws in itertools.product([0,1], repeat=2):
            prob = np.prod([q if y else 1-q for q,y in zip(p,draws)])
            score = sum(y-q for q,y in zip(p,draws))
            expected += prob * score**2 / 2
        self.assertAlmostEqual(expected, sum(q*(1-q) for q in p)/2)

    def test_cache_normalization_and_sampling(self):
        with tempfile.TemporaryDirectory() as d, patch("src.fisher.COUNT", 3):
            path = Path(d)/"f.pt"
            a, meta = load_or_estimate(self.model, self.x, path)
            b, other = load_or_estimate(self.model, self.x, path)
            self.assertEqual(meta, other)
            self.assertEqual(meta["contexts"], 18)
            self.assertEqual(len(meta["layer_means"]),2)
            self.assertAlmostEqual(torch.cat([w.flatten() for w in a.values()]).mean().item(),1,places=5)
            raw = estimate(self.model,self.x[meta["config"]["indices"]],42)
            normalize(raw)
            for n in a:
                self.assertTrue((a[n]>=0).all())
                torch.testing.assert_close(a[n],b[n])
                torch.testing.assert_close(a[n],raw[n])
            with patch("src.fisher.COUNT", 2), self.assertRaises(ValueError):
                load_or_estimate(self.model,self.x,path)

    def test_full_update_against_autograd(self):
        # Force chunk boundaries inside a parameter and check BOTH sides of clipping.
        for method in ("l2", "ewc"):
            m = copy.deepcopy(self.model)
            f = {n:torch.rand_like(p) for n,p in m.named_parameters()} if method=="ewc" else None
            anchor = Anchor(m, 4., f)
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(0.02*torch.randn_like(p))
            ref = copy.deepcopy(m)
            ids = torch.tensor(self.x)
            task = losses(ref(ids).logits,ids).mean()
            penalty = sum(2*((p-anchor.base[n]).square()*(1 if f is None else f[n])).sum()
                          for n,p in ref.named_parameters())
            (task+penalty).backward()
            norm = torch.nn.utils.clip_grad_norm_(ref.parameters(),1.)
            self.assertGreater(norm.item(),1.)
            torch.optim.SGD(ref.parameters(),lr=.01).step()
            opt = torch.optim.SGD(m.parameters(), lr=.01)
            with patch("src.ewc.CHUNK", 41):
                value, size = update(m,opt,self.x,1,False,anchor)
            self.assertAlmostEqual(value,task.item(),places=5)
            self.assertAlmostEqual(size,norm.item(),places=4)
            self.assertAlmostEqual(anchor.stats["penalty"],penalty.item(),places=4)
            for p, q in zip(m.parameters(),ref.parameters()):
                torch.testing.assert_close(p,q,atol=2e-7,rtol=1e-5)

    def test_zero_and_unit_weights(self):
        m = self.model
        for p in m.parameters():
            p.grad = torch.zeros_like(p)
        ref = Anchor(m, 1.)
        zeros = Anchor(m, 1., {n:torch.zeros_like(p) for n,p in m.named_parameters()})
        ones = Anchor(m, 1., {n:torch.ones_like(p) for n,p in m.named_parameters()})
        ref.add_gradient(m)
        self.assertEqual(ref.stats["penalty"],0)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(.01)
        zeros.add_gradient(m)
        self.assertEqual(zeros.stats["reg_norm"],0)
        ref.add_gradient(m)
        ones.add_gradient(m)
        self.assertEqual(ref.stats["penalty"],ones.stats["penalty"])
        for n,p in m.named_parameters():
            torch.testing.assert_close(p.grad, 2*(p-ref.base[n]))

    def test_resume_uses_base(self):
        base = self.model
        m = copy.deepcopy(base)
        f = estimate(base,self.x[:2],42)
        normalize(f)
        anchor = Anchor(m,.01,f)
        opt = torch.optim.AdamW(m.parameters(),lr=1e-3)
        config = dict(method="ewc",strength=.01)
        with tempfile.TemporaryDirectory() as d:
            folder,device = Path(d),torch.device("cpu")
            update(m,opt,self.x,1,False,anchor)
            self.assertEqual(anchor.stats["reg_norm"],0)
            save(folder,m,opt,dict(config=config),device)
            update(m,opt,self.x,1,False,anchor)
            self.assertGreater(anchor.stats["reg_norm"],0)
            resumed = Anchor(base,.01,f)
            opt2 = torch.optim.AdamW(base.parameters(),lr=1e-3)
            restore(folder,base,opt2,config,device)
            update(base,opt2,self.x,1,False,resumed)
            for p,q in zip(base.parameters(),m.parameters()):
                torch.testing.assert_close(p,q,rtol=0,atol=0)


if __name__=="__main__":
    unittest.main()
