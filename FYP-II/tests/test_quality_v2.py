import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quality_v2 import score_v2  # noqa: E402


class TestQuality(unittest.TestCase):
    def setUp(self):
        y, self.x = np.mgrid[-1:1:128j, -1:1:128j]
        self.mask = (self.x**2 + y**2) < 0.6
        self.a = self.mask * (0.45 + 0.1 * np.sin(30 * self.x) * np.cos(12 * y))

    def measure(self, b):
        return score_v2(self.a, b, self.mask)

    def test_identity(self):
        result = self.measure(self.a)
        self.assertAlmostEqual(result["utility"], 1)
        self.assertEqual(result["proxy_label"], "GOOD")

    def test_smooth_bias(self):
        scores = [
            self.measure(self.a * (1 + strength * self.x))["utility"]
            for strength in (0.05, 0.2, 0.5)
        ]
        self.assertTrue(scores[0] > scores[1] > scores[2])

    def test_constant_gain(self):
        self.assertAlmostEqual(self.measure(self.a * 0.8)["gain_span"], 0)

    def test_both_directions(self):
        for axis in ("row", "column"):
            b = self.a.copy()
            if axis == "row":
                b[63, :] += 0.15
            else:
                b[:, 63] += 0.15
            r = self.measure(b)
            self.assertEqual((r["line_axis"], r["line_index"]), (axis, 63))
            self.assertEqual(r["proxy_label"], "REJECT")

    def test_background_only(self):
        b = self.a.copy()
        b[:, 2] = 0.5
        self.assertAlmostEqual(self.measure(b)["stripe_excess"], 0)

    def test_unstructured_noise(self):
        b = np.clip(
            self.a + np.random.default_rng(42).normal(0, 0.02, size=self.a.shape), 0, 1
        )
        self.assertEqual(self.measure(b)["proxy_label"], "GOOD")

    def test_crop_is_not_smooth_gain(self):
        b = self.a.copy()
        b[:, :40] = 0.015
        self.assertAlmostEqual(self.measure(b)["gain_span"], 0)
        self.assertLess(self.measure(b)["stripe_excess"], .01)
