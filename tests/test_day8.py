import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src import day8
from src.bootstrap import target_articles


class Day8Tests(unittest.TestCase):
    def test_weighted_drift_and_tied_parameters(self):
        m = torch.nn.Module()
        m.a = torch.nn.Parameter(torch.tensor([2.,3.]))
        m.b = m.a
        out = day8.drift(m, {"a":torch.tensor([3.,5.])}, {"a":torch.tensor([4.,1.])})
        self.assertEqual(out, dict(squared_l2=5.,weighted_squared_l2=8.,Q=1.6))

    def test_combine_reproduces_reference_intervals(self):
        articles, blocks = day8.previous("article_sums"),day8.previous("block_means")
        with open("results/day5/paired.csv") as f:
            reference = list(csv.DictReader(f))
        for lang in ["fa","en"]:
            records = json.loads(Path(f"data/packed/{lang}_articles.json").read_text())["test"]
            owners = target_articles(records,(128,512))
            # Two synthetic models give a known paired difference for every target.
            scores = [np.full(owners.shape,v) for v in [2.,1.75]]
            s,p = day8.combine_scores(lang,owners,[1,5],scores,articles,blocks)
            self.assertEqual((len(s),len(p)),(6,15))
            self.assertEqual(p[-1]["first"],"ewc-full-0.001")
            self.assertEqual(p[-1]["low95"],-.25)
            for x,y in zip(p[:6],[r for r in reference if r["language"]==lang]):
                for k in ("low95","high95","delta_nll"):
                    self.assertAlmostEqual(x[k],float(y[k]),places=10)
            with self.assertRaises(AssertionError):
                day8.combine_scores(lang,owners,[1],scores,articles[::-1],blocks)

    def test_incomplete_checkpoint(self):
        with tempfile.TemporaryDirectory() as d,patch.object(day8,"ROOT",Path(d)):
            folder = Path(d)/day8.SELECTED[0]
            folder.mkdir()
            torch.save(dict(report=dict(config={},updates=[])),folder/"latest.pt")
            with self.assertRaises(ValueError):
                day8.checkpoint(day8.SELECTED[0])
