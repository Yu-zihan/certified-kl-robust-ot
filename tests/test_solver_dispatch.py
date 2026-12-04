"""Public solver selection checks on an analytic balanced OT problem."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import lv_certificates as lv


class SolverDispatchTests(unittest.TestCase):
    def setUp(self):
        self.cost = np.array([[0., 1.], [1., 0.]])
        self.a, self.b = np.array([.75, .25]), np.array([.25, .75])
        self.augmented = lv.augmented_cost(self.cost)
        self.source = lv.lv_balls(self.a, 0.)[0]
        self.target = lv.lv_balls(self.b, 0.)[0]

    def assert_same_endpoint(self, first, second):
        for name in ("value", "lower", "upper"):
            self.assertAlmostEqual(first[name], second[name], delta=1e-12)
        np.testing.assert_allclose(first["plan"], second["plan"], atol=1e-12)
        self.assertEqual(first["status"], second["status"])

    def assert_balanced_certificate(self, endpoint):
        # OT for these binary marginals is the excess mass .75-.25 = .5.
        self.assertLessEqual(endpoint["lower"], .5+1e-10)
        self.assertGreaterEqual(endpoint["upper"], .5-1e-10)
        np.testing.assert_allclose(endpoint["plan"].sum(1), np.r_[self.a, 0.], atol=1e-11)
        np.testing.assert_allclose(endpoint["plan"].sum(0), np.r_[self.b, 0.], atol=1e-11)
        self.assertTrue(np.all(endpoint["plan"] >= 0.))
        self.assertTrue(np.all(endpoint["plan"][-1, :] == 0.))
        self.assertTrue(np.all(endpoint["plan"][:, -1] == 0.))

    def test_default_auto_uses_lp_at_augmented_scale_boundary(self):
        with patch.object(lv, "lp", wraps=lv.lp) as lp_backend, \
             patch.object(lv, "sinkhorn_balanced", wraps=lv.sinkhorn_balanced) as sh_backend:
            automatic = lv.solve_lv(self.augmented, self.source, self.target, M_thres=9)
        self.assertEqual(lp_backend.call_count, 1)
        sh_backend.assert_not_called()
        manual = lv.solve_lv(self.augmented, self.source, self.target, method="lp")
        self.assert_same_endpoint(automatic, manual)
        self.assert_balanced_certificate(automatic)

    def test_above_threshold_uses_sinkhorn_before_zero_mass_removal(self):
        options = dict(tau=.17, max_iter=1, stop_thr=1e-12)
        with patch.object(lv, "lp", wraps=lv.lp) as lp_backend, \
             patch.object(lv, "sinkhorn_balanced", wraps=lv.sinkhorn_balanced) as sh_backend:
            automatic = lv.solve_lv(self.augmented, self.source, self.target,
                                    M_thres=8, **options)
        lp_backend.assert_not_called()
        self.assertEqual(sh_backend.call_count, 1)
        self.assertEqual(sh_backend.call_args.kwargs["entropy"], options["tau"])
        self.assertEqual(sh_backend.call_args.kwargs["max_iter"], options["max_iter"])
        self.assertEqual(sh_backend.call_args.kwargs["stop_thr"], options["stop_thr"])
        manual = lv.solve_lv(self.augmented, self.source, self.target,
                             method="sinkhorn", **options)
        self.assert_same_endpoint(automatic, manual)
        self.assert_balanced_certificate(automatic)
        self.assertEqual(automatic["diagnostics"]["active_rows"], 2)
        self.assertEqual(automatic["diagnostics"]["active_cols"], 2)

    def test_explicit_solver_overrides_threshold_and_alias_is_preserved(self):
        options = dict(tau=.17, max_iter=1, stop_thr=1e-12)
        with patch.object(lv, "lp", wraps=lv.lp) as lp_backend, \
             patch.object(lv, "sinkhorn_balanced", wraps=lv.sinkhorn_balanced) as sh_backend:
            explicit_lp = lv.solve_lv(self.augmented, self.source, self.target,
                                     method="lp", M_thres=0)
            explicit_sh = lv.solve_lv(self.augmented, self.source, self.target,
                                     method="sinkhorn", M_thres=100, **options)
            alias = lv.solve_lv(self.augmented, self.source, self.target,
                               method="sh", M_thres=100, **options)
        self.assertEqual(lp_backend.call_count, 1)
        self.assertEqual(sh_backend.call_count, 2)
        self.assert_same_endpoint(explicit_sh, alias)
        self.assert_balanced_certificate(explicit_lp)
        self.assert_balanced_certificate(explicit_sh)

    def test_zero_threshold_forces_sinkhorn(self):
        with patch.object(lv, "lp", wraps=lv.lp) as lp_backend, \
             patch.object(lv, "sinkhorn_balanced", wraps=lv.sinkhorn_balanced) as sh_backend:
            endpoint = lv.solve_lv(self.augmented, self.source, self.target,
                                   M_thres=0, tau=.17, max_iter=1)
        lp_backend.assert_not_called()
        self.assertEqual(sh_backend.call_count, 1)
        self.assert_balanced_certificate(endpoint)

    def test_certificate_forwards_auto_threshold_and_sinkhorn_options(self):
        options = dict(tau=.17, max_iter=1, stop_thr=1e-12)
        with patch.object(lv, "sinkhorn_balanced", wraps=lv.sinkhorn_balanced) as backend:
            automatic = lv.lv_certificate(self.cost, self.a, self.b,
                                          M_thres=8, **options)
        self.assertEqual(backend.call_count, 2)
        for call in backend.call_args_list:
            self.assertEqual(call.kwargs["entropy"], options["tau"])
            self.assertEqual(call.kwargs["max_iter"], options["max_iter"])
            self.assertEqual(call.kwargs["stop_thr"], options["stop_thr"])
        manual = lv.lv_certificate(self.cost, self.a, self.b,
                                   method="sinkhorn", **options)
        self.assertAlmostEqual(automatic["L"], manual["L"], delta=1e-12)
        self.assertAlmostEqual(automatic["U"], manual["U"], delta=1e-12)
        self.assertLessEqual(automatic["L"], .5+1e-10)
        self.assertGreaterEqual(automatic["U"], .5-1e-10)
        for name in ("outer", "inner"):
            self.assert_same_endpoint(automatic[name], manual[name])
            np.testing.assert_allclose(automatic[name]["plan"].sum(1), self.a, atol=1e-11)
            np.testing.assert_allclose(automatic[name]["plan"].sum(0), self.b, atol=1e-11)

    def test_invalid_threshold_is_rejected(self):
        for threshold in (-1, True, False, 1.5, np.nan, np.inf):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    lv.solve_lv(self.augmented, self.source, self.target,
                                M_thres=threshold)
                with self.assertRaises(ValueError):
                    lv.lv_certificate(self.cost, self.a, self.b, M_thres=threshold)


if __name__ == "__main__":
    unittest.main(verbosity=2)
