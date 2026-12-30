import json
import unittest
import numpy as np
from src.gradient_analysis import ROOT, alignment, geometry
from src.replay import schedule


class Day6Tests(unittest.TestCase):
    def test_mixture_matches_vectors(self):
        fa, en = np.array([3., 1.]), np.array([-1., 1.])
        for r in [0,.10,.20,.5,1.]:
            g = (1-r)*fa + r*en
            ref = (g@en)/(np.linalg.norm(g)*np.linalg.norm(en))
            self.assertAlmostEqual(alignment(fa@fa,en@en,fa@en,r),ref)

    def test_geometry(self):
        g, layers = geometry(json.loads((ROOT/"history.json").read_text())["runs"])
        self.assertEqual(len(g),15)
        self.assertEqual(len(layers),360)
        np.testing.assert_allclose(g[g.replay==0].cosine,g[g.replay==0].mixed)
        self.assertTrue((layers[layers.step==0].drift==0).all())
        row = layers[(layers.replay==10)&(layers.step==490)]
        short = row[row.layer!=23]
        ref = short["dot"].sum()/(np.linalg.norm(short.fa_norm)*np.linalg.norm(short.en_norm))
        self.assertAlmostEqual(row[row.layer==23].without_layer.item(), ref)

    def test_peaks(self):
        batches = []
        for rate, run in json.loads((ROOT/"history.json").read_text())["runs"].items():
            peak = max(run["updates"],key=lambda row: row["grad_norm"])
            batch = schedule(int(rate))[peak["step"]-1]
            self.assertEqual([lang+str(i) for lang,i in batch], peak["reconstructed_blocks"])
            batches.append(set(batch))
        self.assertEqual(set.intersection(*batches), {("fa",187)})

    def test_input_only_change(self):
        block = np.load("data/packed/fa_train.npy")[187]
        self.assertEqual(np.flatnonzero(block==151643).tolist(), [0,132,322,476])
        changed = block.copy()
        changed[0] = 198
        np.testing.assert_array_equal(changed[1:],block[1:])

    def test_fixed_weight_results(self):
        data = json.loads((ROOT/"probe187.json").read_text())
        self.assertEqual(len(data["blocks"]),15)
        self.assertTrue(np.isfinite(data["newline_first"]["norm"]))
        # The difference between the two gradient sums equals the omitted gradient.
        # The triangle inequality bounds its length even without saved vectors.
        norm = data["blocks"]["fa187"]["norm"]
        for batch in data["batches"].values():
            full = batch["with187"]*8
            others = batch["without187"]*7
            self.assertLessEqual(abs(full-others),norm)
            self.assertLessEqual(norm,full+others)
