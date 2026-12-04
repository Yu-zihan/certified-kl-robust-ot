"""Independent finite-precision endpoint regressions."""
from decimal import Decimal, localcontext
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import linprog

from src.sinkhorn_ot import sinkhorn_balanced
from src.lv_certificates import lv_certificate
from src.balanced_ot import lp, plan_cost_certificate


class NumericEndpointTests(unittest.TestCase):
    def test_large_cost_lp_endpoints_are_outward_even_without_requested_padding(self):
        expensive = 1e12 + 3 * np.spacing(1e12)
        C = np.array([[0., expensive], [0., expensive]])
        a, b = np.array([.5, .5]), np.array([.625, .375])
        with localcontext() as context:
            context.prec = 80
            exact = Decimal.from_float(expensive) * Decimal(3) / Decimal(8)
        result = lp(C, a, b, 0.)
        self.assertLessEqual(Decimal.from_float(result['L']), exact)
        self.assertLessEqual(exact, Decimal.from_float(result['U']))
        self.assertGreater(result['endpoint_error_budget'], 0)

    def test_large_cost_sinkhorn_endpoints_enclose_exact_fixed_marginal_cost(self):
        expensive = 1e12 + 3 * np.spacing(1e12)
        C = np.array([[0., expensive], [0., expensive]])
        a, b = np.array([.5, .5]), np.array([.625, .375])
        with localcontext() as context:
            context.prec = 80
            exact = Decimal.from_float(expensive) * Decimal(3) / Decimal(8)
        result = sinkhorn_balanced(C, a, b, entropy=10.)
        self.assertLessEqual(Decimal.from_float(result["lower"]), exact)
        self.assertLessEqual(exact, Decimal.from_float(result["upper"]))

    def test_feasibility_cost_budget_covers_stored_plan_residual(self):
        C = np.array([[0., 1e12]])
        a, b = np.array([1.]), np.array([.625, .375])
        approximate = np.array([[.625, .375 - 5e-12]])
        result = plan_cost_certificate(C, approximate, a, b)
        self.assertLess(result['value'], 375000000000.)
        self.assertGreaterEqual(result['upper'], 375000000000.)
        self.assertGreater(result['feasibility_cost_budget'], 0)

    def test_large_entropy_uses_scale_aware_gap_validation(self):
        C = np.array([[0., 1.], [1., 0.]])
        a, b = np.array([.125, .875]), np.array([.375, .625])
        result = sinkhorn_balanced(C, a, b, entropy=1e8)
        self.assertLessEqual(result["lower"], .25)
        self.assertGreaterEqual(result["upper"], .25)
        self.assertGreater(result["diagnostics"]['entropic_gap_tolerance'], 1e-8)

    def test_finite_iteration_dual_with_zero_support_and_entropy_shift(self):
        C = np.array([[.5, 4., 1.7, .2], [2., .1, 3., .2],
                      [.8, 1.9, .3, .2], [.2, .2, .2, .2]])
        a, b = np.array([.2, .3, .5, 0.]), np.array([.55, .15, .3, 0.])
        constraints = np.vstack((np.kron(np.eye(4), np.ones((1, 4))),
                                 np.kron(np.ones((1, 4)), np.eye(4))))
        reference = linprog(C.ravel(), A_eq=constraints, b_eq=np.r_[a, b],
                            bounds=(0, None), method='highs')
        self.assertTrue(reference.success)
        results = [sinkhorn_balanced(C, a, b, entropy=.17, max_iter=1,
                                    stop_thr=1e-12, entropy_convention=convention)
                   for convention in ('shannon', 'shifted')]
        for result in results:
            self.assertEqual(result["status"], 'iteration_limit_certified')
            self.assertLessEqual(result["lower"], reference.fun)
            self.assertGreaterEqual(result["upper"], reference.fun)
            self.assertLessEqual(result["diagnostics"]['entropic_dual'], reference.fun)
            self.assertTrue(np.all(result["plan"][-1, :] == 0))
            self.assertTrue(np.all(result["plan"][:, -1] == 0))
            np.testing.assert_allclose(result["plan"].sum(1), a, atol=1e-14)
            np.testing.assert_allclose(result["plan"].sum(0), b, atol=1e-14)
        self.assertAlmostEqual(results[0]["diagnostics"]['entropic_dual']
                               - results[1]["diagnostics"]['entropic_dual'], .17, delta=1e-14)

    def test_public_zero_budget_endpoints_enclose_large_cost_exact_value(self):
        expensive = 1e12 + 3 * np.spacing(1e12)
        C = np.array([[0., expensive], [0., expensive]])
        a, b = np.array([.5, .5]), np.array([.625, .375])
        with localcontext() as context:
            context.prec = 80
            exact = Decimal.from_float(expensive) * Decimal(3) / Decimal(8)
        for method in ('lp', 'sinkhorn'):
            with self.subTest(method=method):
                result = lv_certificate(C, a, b, rho_source=0., rho_target=0.,
                                        method=method, tau=10.)
                self.assertLessEqual(Decimal.from_float(result['L']), exact)
                self.assertLessEqual(exact, Decimal.from_float(result['U']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
