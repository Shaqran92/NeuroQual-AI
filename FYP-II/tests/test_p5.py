"""Validate matched exposure using the development set and artificial phantoms only."""

import sys
from pathlib import Path
import unittest
from collections import Counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phase4_dataset import rows
from p5_design import CHALLENGE, challenge, paired_primary, training_families
from p5_stats import report, draws_for, weights
from p5_features import features
from p5_classical import lap_rule


class DesignTests(unittest.TestCase):
    def test_weight(self):
        g = np.array(["a", "a", "a", "b"])
        np.testing.assert_allclose(weights(g), [1 / 3, 1 / 3, 1 / 3, 1])

    def test_paired(self):
        y = np.array([0, 1] * 12)
        g = np.repeat(np.arange(12), 2)
        a = {s: np.zeros_like(y) for s in (17, 42, 73)}
        b = {s: y for s in a}
        d, ci, each = paired_primary(y, g, a, b)
        np.testing.assert_allclose([d, *ci, *each], 0.5)
        m, _ = report(y, y, y, g, draws_for(g))
        self.assertEqual(m["patient_balanced_accuracy"], 1)

    def test_no_label_input(self):
        self.assertEqual(len(features(np.ones((128, 128), dtype="f"))), 15)

    def test_direction(self):
        y = np.array([0, 0, 1, 1])
        g = np.arange(4)
        for s in (1, -1):
            x = np.arange(4) * s
            sign, cut = lap_rule(x, y, g)
            np.testing.assert_array_equal(sign * x >= cut, y)

    def test_stress(self):
        x = np.zeros((128, 128))
        x[25:95, 30:100] = 0.7
        for f in CHALLENGE:
            mild = challenge(x, "phantom", f, 0)
            strong = challenge(x, "phantom", f, 1)
            np.testing.assert_array_equal(mild, challenge(x, "phantom", f, 0))
            self.assertGreater(np.mean(abs(strong - x)), np.mean(abs(mild - x)))

    def test_match(self):
        sources = Counter(x["source"] for x in rows("train", binary=False))
        self.assertEqual(len(sources), 2505)
        self.assertEqual(set(sources.values()), {25})
        for arm in ["simple", "diverse"]:
            counts = Counter()
            for s in sources:
                fam = training_families(s, arm)
                self.assertEqual(len(set(fam)), 3)
                counts.update(fam)
            self.assertEqual(sum(counts.values()), 7515)
            print(arm, dict(counts))


if __name__ == "__main__":
    unittest.main()
