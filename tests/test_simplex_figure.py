"""Regression checks against the geometry used in the manuscript PDF."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.plot_lv_simplex import B, build_panels, kl


class ManuscriptSimplexTests(unittest.TestCase):
    def test_all_four_lv_triangles_match_the_original_paper_geometry(self):
        reference = json.loads((ROOT / "tests/simplex_paper_reference.json").read_text())
        panels, _ = build_panels()
        np.testing.assert_array_equal(B, reference["nominal"])
        self.assertEqual(len(panels), len(reference["panels"]))
        for actual, expected in zip(panels, reference["panels"]):
            self.assertEqual(actual["budget"], expected["rho"])
            for name, vertices in expected["vertices"].items():
                with self.subTest(rho=expected["rho"], set=name):
                    np.testing.assert_allclose(actual[name], vertices, rtol=0, atol=1e-10)

    def test_smooth_kl_curve_satisfies_the_prescribed_divergence(self):
        panels, _ = build_panels()
        for panel in panels:
            self.assertEqual(panel["exact"].shape, (2400, 3))
            self.assertGreater(float(panel["exact"].min()), 0.)
            np.testing.assert_allclose(panel["exact"].sum(axis=1), 1., rtol=0, atol=1e-14)
            np.testing.assert_allclose(kl(panel["exact"]), panel["budget"], rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
