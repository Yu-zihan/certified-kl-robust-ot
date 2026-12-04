"""Independent sign checks for the certified floating-point root proposals."""
from decimal import Context, Decimal, localcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.numerical_bounds as lv


class CertifiedRootFastPathTests(unittest.TestCase):
    def setUp(self):
        lv._lv_inner_bounds.cache_clear()
        lv._lv_outer_bounds.cache_clear()

    def test_common_roots_need_only_two_decimal_sign_evaluations(self):
        measured = []
        original = lv._certified_float_bracket

        def instrument(rho, weight, lo, hi, tol, iterations, residual, upward):
            calls = []

            def counted(x):
                calls.append(x)
                return residual(x)

            result = original(rho, weight, lo, hi, tol, iterations, counted, upward)
            measured.append((result, calls))
            return result

        with patch.object(lv, '_certified_float_bracket', side_effect=instrument):
            for rho, mass in ((.01, .1), (.1, .2), (.4, .35), (1., .05)):
                lv._lv_inner_bounds(rho, mass)
                lv._lv_outer_bounds(rho, mass)
        self.assertEqual(len(measured), 8)
        self.assertTrue(all(result is not None for result, _ in measured))
        self.assertTrue(all(len(calls) == 2 for _, calls in measured))

    def test_failed_sign_or_width_proposal_cannot_replace_original_bracket(self):
        upward = Context(prec=64)
        lo, hi, tol = Decimal(0), Decimal(1), Decimal('1e-12')
        # Every sign interval contains zero, so neither direction is proved.
        uncertain = lambda x: (Decimal(-1), Decimal(1))
        self.assertIsNone(lv._certified_float_bracket(
            .1, .5, lo, hi, tol, 80, uncertain, upward))
        # A tolerance below float spacing cannot be silently widened.
        self.assertIsNone(lv._certified_float_bracket(
            .1, .5, lo, hi, Decimal('1e-100'), 80, uncertain, upward))

    def test_small_iteration_budget_and_extreme_scale_keep_fallback(self):
        original = lv._certified_float_bracket
        for inverse in (lv._lv_inner_bounds, lv._lv_outer_bounds):
            for rho, mass, controls in ((.1, .5, {'max_iter': 1}),
                                        (1e308, 1e-300, {}),
                                        (.1, .5, {'tol': 1e308})):
                inverse.cache_clear()
                actual = inverse(rho, mass, **controls)
                inverse.cache_clear()
                with patch.object(lv, '_certified_float_bracket', return_value=None):
                    expected = inverse(rho, mass, **controls)
                self.assertEqual(actual, expected)
        self.assertIs(lv._certified_float_bracket, original)

    def test_independent_high_precision_kl_signs(self):
        rng = np.random.default_rng(20261018)
        cases = [(10.**rng.uniform(-12, 2), 10.**rng.uniform(-5, -.01))
                 for _ in range(70)]
        cases += [(10.**rng.uniform(-10, 1), 1-10.**rng.uniform(-12, -1))
                  for _ in range(20)]
        cases += [(rho, mass) for rho in (1e-20, 1e-12, .1, 40.)
                  for mass in (.0004, .125, .5, .9)]
        with localcontext() as ctx:
            ctx.prec = 110
            one = Decimal(1)
            for rho, mass in cases:
                with self.subTest(rho=rho, mass=mass):
                    m, r = Decimal.from_float(mass), Decimal.from_float(rho)
                    _, scale = lv._lv_inner_bounds(rho, mass)
                    s = Decimal.from_float(scale)
                    if s > 0:
                        # Direct Bernoulli KL at the worst inner vertex.
                        q = one-(one-m)*s
                        divergence = m*(m/q).ln()-(one-m)*s.ln()
                        self.assertLessEqual(divergence, r)
                    _, floor = lv._lv_outer_bounds(rho, mass)
                    q = Decimal.from_float(floor)
                    if q > 0:
                        # A downward coordinate endpoint has KL >= rho.
                        divergence = m*(m/q).ln()+(one-m)*((one-m)/(one-q)).ln()
                        self.assertGreaterEqual(divergence, r)

    def test_controls_are_not_relaxed(self):
        for inverse in (lv._lv_inner_bounds, lv._lv_outer_bounds):
            for controls in ({'max_iter': 0}, {'max_iter': 1.5},
                             {'tol': 0.}, {'tol': np.nan}):
                with self.subTest(inverse=inverse.__name__, controls=controls):
                    with self.assertRaises(ValueError):
                        inverse(.1, .5, **controls)
        self.assertEqual(lv._lv_inner_bounds.cache_info().maxsize, 4096)
        self.assertEqual(lv._lv_outer_bounds.cache_info().maxsize, 4096)


if __name__ == '__main__':
    unittest.main(verbosity=2)
