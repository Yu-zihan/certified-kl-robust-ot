"""Elementary screening checked against analytic ROT and independent LPs."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.special import rel_entr

from src.screening_bounds import basic_bounds, decide, geometry_conditions, kl_precheck, tv_bounds


def independent_lp(cost, source, target):
    n, m = cost.shape
    constraints = np.vstack((np.kron(np.eye(n), np.ones((1, m))),
                             np.kron(np.ones((1, n)), np.eye(m))))
    result = linprog(cost.ravel(), A_eq=constraints, b_eq=np.r_[source, target],
                     bounds=(0., None), method="highs")
    if not result.success:
        raise AssertionError(result.message)
    return result.fun


class ElementaryScreeningTests(unittest.TestCase):
    def setUp(self):
        self.cost = np.array([[0., 1.], [1., 0.]])
        self.source, self.target = np.array([.75, .25]), np.array([.25, .75])

    def analytic_value(self, rho):
        if rho >= float(np.sum(rel_entr(self.target, self.source))):
            return 0.
        if rho == 0.:
            return .5
        q = brentq(lambda t: .25*np.log(.25/t) + .75*np.log(.75/(1-t))-rho,
                   .25, .75, xtol=1e-14)
        return .75-q

    def test_pinsker_intervals_enclose_analytic_reverse_kl_values(self):
        for rho in (0., 1e-6, .01, .1, .3, .7):
            exact = self.analytic_value(rho)
            for helper in (tv_bounds, basic_bounds):
                with self.subTest(rho=rho, helper=helper.__name__):
                    bounds = helper(self.cost, self.source, self.target, rho)
                    self.assertLessEqual(bounds["L"], exact)
                    self.assertGreaterEqual(bounds["U"], exact)
                    self.assertNotEqual(decide(bounds["L"], bounds["U"], exact), "alarm")

    def test_balanced_bracket_uses_independent_rectangular_lp(self):
        cost = np.array([[.6, 2.2, .1], [1.4, .2, .9]])
        source, target = np.array([.4, .6]), np.array([.55, .45, 0.])
        exact = independent_lp(cost, source, target)
        bounds = basic_bounds(cost, source, target, 0.)
        self.assertLess(bounds["balanced_lo"], exact)
        self.assertGreater(bounds["balanced_hi"], exact)
        self.assertAlmostEqual(bounds["balanced_value"], exact, places=12)
        with self.assertRaises(ValueError):
            tv_bounds(cost, source, target, 0.)

    def test_kl_check_has_correct_orientation_and_conservative_boundary(self):
        source, target = np.array([.9, .1]), np.array([.5, .5])
        reverse = float(np.sum(rel_entr(target, source)))
        forward = float(np.sum(rel_entr(source, target)))
        self.assertGreater(reverse, forward)
        middle = .5*(reverse+forward)
        result = kl_precheck(self.cost, source, target, middle, .01)
        self.assertEqual(result["decision"], "unresolved")
        self.assertAlmostEqual(result["kl_to_source"], reverse, places=14)
        # A rounded equality must not be accepted by expanding the KL budget.
        self.assertFalse(kl_precheck(self.cost, source, target, reverse, 0.)["kl_feasible"])
        result = kl_precheck(self.cost, source, target, reverse+2e-9, 0.)
        self.assertTrue(result["zero_cost_certificate"])
        self.assertEqual(result["U"], 0.)
        self.assertEqual(result["decision"], "compatible_explanation")

    def test_zero_bins_are_retained_in_every_bound(self):
        source, target = np.array([.4, .6]), np.array([1., 0.])
        for rho in (0., .2, .7, 1.):
            exact = max(np.exp(-rho)-.4, 0.)
            for helper in (tv_bounds, basic_bounds):
                bounds = helper(self.cost, source, target, rho)
                self.assertLessEqual(bounds["L"], exact)
                self.assertGreaterEqual(bounds["U"], exact)
        # 0 log(0/0) is zero; positive nominal mass on a zero target is infinite.
        identical = kl_precheck(self.cost, [1., 0.], [1., 0.], 0., 0.)
        self.assertEqual(identical["decision"], "compatible_explanation")
        blocked = kl_precheck(self.cost, [1., 0.], [0., 1.], 100., .1)
        self.assertTrue(np.isinf(blocked["kl_to_source"]))
        self.assertEqual(blocked["decision"], "unresolved")

    def test_near_zero_diagonal_is_not_silently_changed(self):
        cost = self.cost.copy()
        cost[0, 0], cost[1, 1] = 1e-6, 2e-6
        unchanged = cost.copy()
        source = np.array([.5, .5])
        result = kl_precheck(cost, source, source, 0., 1e-7)
        self.assertFalse(geometry_conditions(cost)["zero_diagonal"])
        self.assertFalse(result["zero_cost_certificate"])
        self.assertAlmostEqual(result["diagonal_cost"], 1.5e-6)
        self.assertEqual(result["decision"], "unresolved")
        self.assertEqual(kl_precheck(cost, source, source, 0., 2e-6)["decision"],
                         "compatible_explanation")
        np.testing.assert_array_equal(cost, unchanged)
        cost[0, 0] = -1e-16
        self.assertFalse(geometry_conditions(cost)["nonnegative"])
        with self.assertRaises(ValueError):
            kl_precheck(cost, source, source, 0., .1)

    def test_invalid_probabilities_and_untrusted_intervals_are_rejected(self):
        for invalid in ([.7, .2], [1.1, -.1], [.5, np.nan]):
            with self.assertRaises(ValueError):
                basic_bounds(self.cost, invalid, self.target, .1)
        with self.assertRaises(ValueError):
            tv_bounds(self.cost, self.source, self.target, -1e-8)
        for lower, upper in ((np.nan, 1.), (0., np.nan), (2., 1.)):
            with self.assertRaises(ValueError):
                decide(lower, upper, .1)
        self.assertEqual(decide(.1, .2, .1), "unresolved")
        self.assertEqual(decide(0., .1, .1), "compatible_explanation")


if __name__ == "__main__":
    unittest.main(verbosity=2)
