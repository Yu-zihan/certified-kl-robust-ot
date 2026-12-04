"""Shared-pipeline extraction checks with deterministic clocks and small inputs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import compatibility_pipeline as compatibility


class CompatibilityPipelineTests(unittest.TestCase):
    def setUp(self):
        self.cost = np.array([[0., 1.], [1., 0.]])
        self.source = np.array([.75, .25])
        self.target = np.array([.25, .75])

    def test_basic_plus_stops_before_lv_and_preserves_stage_timing(self):
        # The two lower endpoints must be combined before making the decision.
        with patch.object(compatibility, "perf_counter", side_effect=range(6)), \
             patch.object(compatibility, "kl_precheck", return_value={"L": 0., "U": np.inf}), \
             patch.object(compatibility, "basic_bounds", return_value={"L": .1, "U": .8}), \
             patch.object(compatibility, "tv_bounds", return_value={"L": .4, "U": 1.}), \
             patch.object(compatibility, "lv_certificate", side_effect=AssertionError("LV called")), \
             patch.object(compatibility, "build_one_sided_reference", side_effect=AssertionError("Exact called")):
            result = compatibility.pipeline("kl_basic_lv", self.cost, self.source,
                                             self.target, .02, .3)
        self.assertEqual(result["decision"], "alarm")
        self.assertEqual(result["terminal_stage"], "basic")
        self.assertEqual((result["L"], result["U"]), (.4, .8))
        self.assertEqual((result["kl_seconds"], result["basic_seconds"], result["runtime"]),
                         (1, 1, 5))
        self.assertTrue(result["kl_reached"] and result["basic_reached"])
        self.assertFalse(result["lv_reached"] or result["exact_reached"])

    def test_full_exact_keeps_its_interval_and_its_own_timing_scope(self):
        reference = dict(V=.2, exact_lo=.2-1e-9, exact_hi=.2+1e-9,
                         exact_gap=2e-9, exact_kl=.02, row_residual=0., lambda_star=1.)
        with patch.object(compatibility, "perf_counter", side_effect=range(4)), \
             patch.object(compatibility, "lv_certificate", side_effect=AssertionError("LV called")), \
             patch.object(compatibility, "build_one_sided_reference", return_value={"calls": 2, "retries": 1}) as builder, \
             patch.object(compatibility, "solve_one_sided_reference", return_value=reference) as solver:
            result = compatibility.pipeline("full", self.cost, self.source,
                                             self.target, .02, .3)
        builder.assert_called_once_with(self.cost, self.source, self.target, allow_zero_target=True)
        solver.assert_called_once_with(builder.return_value, .02)
        self.assertEqual((result["L"], result["U"]),
                         (reference["exact_lo"], reference["exact_hi"]))
        self.assertEqual(result["width"], reference["exact_gap"])
        self.assertEqual((result["exact_seconds"], result["runtime"]), (1, 3))
        self.assertEqual((result["solver_calls"], result["retries"]), (2, 1))
        self.assertEqual(result["decision"], "compatible_explanation")
        self.assertFalse(result["certified"])
        self.assertEqual(result["screen_decision"], "unresolved")


if __name__ == "__main__":
    unittest.main(verbosity=2)
