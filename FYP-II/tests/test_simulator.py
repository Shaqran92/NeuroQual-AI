import unittest
import numpy as np
from src.simulator import simulate, score, grade, CONFIG, FAMILIES


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-1:1:64j, -1:1:64j]
        self.mask = x * x + y * y < 0.65
        self.x = self.mask * (0.55 + 0.2 * np.cos(24 * x) + 0.12 * np.sin(20 * y))

    def test_all_families_and_grades(self):
        found = set()
        for f in FAMILIES:
            for grade_id in (1, 2, 3):
                a, p = simulate(self.x, "id", f, grade_id)
                b, q = simulate(self.x, "id", f, grade_id)
                self.assertEqual(p, q)
                np.testing.assert_array_equal(a, b)
                self.assertTrue(np.isfinite(a).all() and 0 <= a.min() <= a.max() <= 1)
                self.assertNotIn(a.tobytes(), found)
                found.add(a.tobytes())
                self.assertIn(
                    score(self.x, a, self.mask)["proxy_label"],
                    ("GOOD", "REJECT", "BORDERLINE"),
                )

    def test_floor(self):
        a, p = simulate(self.x, "id")
        b, q = simulate(self.x, "id", "motion", 1)
        self.assertEqual(p["floor_sigma"], q["floor_sigma"])
        self.assertGreater(a[~self.mask].std(), 0)
        self.assertFalse(np.array_equal(a, simulate(self.x, "id2")[0]))

    def test_identity_and_optional_roi(self):
        result = score(self.x, self.x, self.mask)
        self.assertAlmostEqual(result["utility"], 1)
        self.assertIsNone(result["roi_ssim"])
        self.assertAlmostEqual(
            score(self.x, self.x, self.mask, self.x > 0.65)["roi_ssim"], 1
        )

    def test_band_and_ties(self):
        self.assertEqual(
            [grade(u, 0.75, 0.05) for u in (0.69, 0.70, 0.80, 0.81)],
            ["REJECT", "BORDERLINE", "BORDERLINE", "GOOD"],
        )

    def test_invalid_inputs(self):
        for f, grade_id in [("unknown", 1), ("clean", 1), ("motion", 0), ("bias", 4)]:
            with self.assertRaises(ValueError):
                simulate(self.x, "id", f, grade_id)
        for a in [self.x * 0, self.x * np.nan, self.x * 4]:
            with self.assertRaises(ValueError):
                simulate(a, "id")
        with self.assertRaises(ValueError):
            score(self.x, self.x, self.mask * 0)

    def test_noise_ablation(self):
        a, _ = simulate(self.x, "id", config={**CONFIG, "floor_sigma": [0, 0]})
        np.testing.assert_allclose(a, self.x, atol=1e-6)

    def test_truncation_no_identity(self):
        c = {**CONFIG, "floor_sigma": [0, 0]}
        for grade_id in (1, 2, 3):
            a, _ = simulate(self.x, "id", "truncation", grade_id, c)
            self.assertGreater(np.max(abs(a - self.x)), 0.001)


if __name__ == "__main__":
    unittest.main()
