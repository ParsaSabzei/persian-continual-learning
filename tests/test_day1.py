import json
from pathlib import Path
import unittest
from scripts.interference import gradient, loss, step


class StudyTests(unittest.TestCase):
    def test_derivative(self):
        h = 1e-5
        for w in (-2, 0, 1):
            numerical = (loss(w+h, .6) - loss(w-h, .6)) / (2*h)
            self.assertAlmostEqual(gradient(w, .6), numerical)

    def test_conflict(self):
        _, estimate, actual, gain = step(0, .6, .1, 0, 1)
        self.assertAlmostEqual(estimate, .04)
        self.assertGreater(actual, estimate)
        self.assertGreater(gain, 0)

    def test_cancellation(self):
        for v in step(0, .6, .1, .2, 1):
            self.assertAlmostEqual(v, 0)

    def test_aligned(self):
        self.assertLess(step(0, .6, .8, 0, 1)[2], 0)

    def test_budget(self):
        cfg = json.loads(Path("configs/study.json").read_text())
        n = cfg["updates"] * cfg["sequences_per_update"]
        for p in cfg["english_percent"]:
            self.assertEqual(n * p % 100, 0)
        self.assertEqual(n * cfg["sequence_length"], 2007040)
