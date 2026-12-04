"""Small mathematical checks for the paper package.

Run from any directory with ``python /path/to/LV/tests/test_core.py``.
These tests use analytic two-point problems and an independent SciPy LP;
they do not load historical experiment modules or saved results.
"""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import brentq, linprog

from src.sinkhorn_ot import sinkhorn_balanced
from src.lv_certificates import augmented_cost, lv_balls, lv_certificate, solve_lv
from src.kl_constrained_ot import (build_kl_model, solve_kl_model,
    build_one_sided_reference, solve_one_sided_reference, reverse_kl,
    PAD, CHECK, EXACT_RETRIES)


def balanced_value(cost, source, target):
    """Independent balanced LP reference, including zero-mass dummy nodes."""
    n, m = cost.shape
    constraints = np.vstack((np.kron(np.eye(n), np.ones((1, m))),
                             np.kron(np.ones((1, n)), np.eye(m))))
    result = linprog(cost.ravel(), A_eq=constraints,
                     b_eq=np.r_[source, target], bounds=(0, None), method="highs")
    if not result.success:
        raise AssertionError(result.message)
    return float(result.fun)


def relaxed_target_mass(rho):
    """Largest q[0] allowed by KL((1/4, 3/4) || q) = rho."""
    return brentq(lambda q: .25 * np.log(.25 / q)
                  + .75 * np.log(.75 / (1 - q)) - rho, .25, .75)


class CoreCertificateTests(unittest.TestCase):
    def setUp(self):
        self.cost = np.array([[0., 1.], [1., 0.]])
        self.source = np.array([.75, .25])
        self.target = np.array([.25, .75])

    def test_zero_budget_is_balanced_ot(self):
        # Moving the excess source mass across the off-diagonal costs 1/2.
        exact = solve_one_sided_reference(build_one_sided_reference(self.cost, self.source, self.target), 0.)
        lv = lv_certificate(self.cost, self.source, self.target)
        self.assertAlmostEqual(exact["V"], .5, places=12)
        self.assertAlmostEqual(lv["L"], .5, delta=2e-9)
        self.assertAlmostEqual(lv["U"], .5, delta=2e-9)
        source_ball = lv_balls(self.source, 0.)[1]
        target_ball = lv_balls(self.target, 0.)[1]
        np.testing.assert_allclose(target_ball["center"], self.target, atol=1e-14)
        self.assertEqual(target_ball["radius"], 0.)
        source = np.r_[source_ball["lower"], 0.]
        target = np.r_[target_ball["lower"], 0.]
        value = balanced_value(augmented_cost(self.cost), source, target)
        self.assertAlmostEqual(value, .5, places=12)

    def test_single_side_certificate_contains_analytic_value(self):
        budgets = [.001, .02, .1]
        model = build_one_sided_reference(self.cost, self.source, self.target)
        for rho in budgets:
            with self.subTest(rho=rho):
                reference = .75 - relaxed_target_mass(rho)
                exact = solve_one_sided_reference(model, rho)
                interval = lv_certificate(self.cost, self.source, self.target, rho_target=rho)
                self.assertLessEqual(exact["exact_lo"], reference + 2e-8)
                self.assertGreaterEqual(exact["exact_hi"], reference - 2e-8)
                self.assertLessEqual(exact["exact_gap"], 2e-7)
                self.assertLessEqual(exact["exact_kl"], rho + 1e-10)
                self.assertLessEqual(interval["L"], reference + 2e-8)
                self.assertGreaterEqual(interval["U"], reference - 2e-8)
                self.assertLessEqual(reverse_kl(self.target, interval["inner"]["plan"].sum(0)),
                                     rho + 1e-10)

    def test_two_sided_certificate_contains_analytic_value(self):
        rho = .02
        # Symmetry lets both marginals move equally towards each other.
        reference = 1. - 2. * relaxed_target_mass(rho)
        model = build_kl_model(self.cost, self.source, self.target, normalize_cost=False)
        exact = solve_kl_model(model, rho, rho)
        self.assertEqual(exact["status"], "optimal")
        self.assertAlmostEqual(exact["value"], reference, delta=2e-6)
        source_inner, source_outer = lv_balls(self.source, rho)
        target_inner, target_outer = lv_balls(self.target, rho)
        lower = solve_lv(augmented_cost(self.cost), source_outer, target_outer)["lower"]
        upper = solve_lv(augmented_cost(self.cost), source_inner, target_inner)["upper"]
        self.assertLessEqual(lower, reference + 2e-8)
        self.assertGreaterEqual(upper, reference - 2e-8)

    def test_one_sided_reference_rejects_negative_and_nan_gaps(self):
        # Every unit-mass plan costs one; the mocked dual makes its bracket invalid.
        for lower in (1.+PAD+CHECK/2, np.nan):
            model = build_one_sided_reference(np.ones((2, 2)), [.4, .6], [.3, .7])
            with self.subTest(lower=lower), patch(
                    "src.kl_constrained_ot.dual_lower", return_value=lower) as dual:
                with self.assertRaisesRegex(RuntimeError, "primal-dual gap"):
                    solve_one_sided_reference(model, .1)
                self.assertEqual(dual.call_count, len(EXACT_RETRIES))
                self.assertEqual(model["calls"], len(EXACT_RETRIES))
                self.assertEqual(model["retries"], len(EXACT_RETRIES)-1)

    def test_unobserved_target_column_can_receive_mass(self):
        # KL((1, 0) || q) <= rho means q[0] >= exp(-rho). The unobserved
        # zero-cost column must remain available, giving cost exp(-rho).
        cost = np.array([[1., 0.], [1., 0.]])
        source, target, rho = np.array([.4, .6]), np.array([1., 0.]), .5
        with self.assertRaises(ValueError):
            build_one_sided_reference(cost, source, target)
        model = build_one_sided_reference(cost, source, target, allow_zero_target=True)
        exact = solve_one_sided_reference(model, rho)
        reference = np.exp(-rho)
        self.assertAlmostEqual(exact["V"], reference, delta=2e-7)
        self.assertGreater(model["plan"].value.sum(axis=0)[1], .3)
        self.assertAlmostEqual(reverse_kl(target, [reference, 1. - reference]),
                               rho, places=12)
        interval = lv_certificate(cost, source, target, rho_target=rho)
        self.assertAlmostEqual(interval["L"], reference, delta=2e-8)
        self.assertAlmostEqual(interval["U"], reference, delta=2e-8)

    def test_unconverged_sinkhorn_still_brackets_balanced_lp(self):
        cost = np.array([[.5, 4., 1.7], [2., .1, 3.], [.8, 1.9, .3]])
        source, target = np.array([.2, .3, .5]), np.array([.55, .15, .3])
        cost = augmented_cost(cost)
        source, target = np.r_[source, 0.], np.r_[target, 0.]
        reference = balanced_value(cost, source, target)
        result = sinkhorn_balanced(cost, source, target, entropy=.17,
                                   max_iter=1, stop_thr=1e-12)
        # One iteration is deliberately insufficient: validity must come from
        # the entropic dual and feasible rounding, not assumed convergence.
        self.assertGreater(result["diagnostics"]["residual_before"], 1e-5)
        self.assertEqual(result["status"], "iteration_limit_certified")
        self.assertLessEqual(result["diagnostics"]["entropic_dual"], reference + 1e-10)
        self.assertLessEqual(result["lower"], reference + 1e-10)
        self.assertGreaterEqual(result["upper"], reference - 1e-10)
        np.testing.assert_allclose(result["plan"].sum(axis=1), source, atol=1e-11)
        np.testing.assert_allclose(result["plan"].sum(axis=0), target, atol=1e-11)
        self.assertGreaterEqual(result["plan"].min(), 0.)
        self.assertAlmostEqual(float(np.sum(cost * result["plan"])), result["value"],
                               places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
