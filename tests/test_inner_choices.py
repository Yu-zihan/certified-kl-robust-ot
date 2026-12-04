"""Public inner-ball choice and unchanged numerical-certificate checks."""
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.lv_certificates as lv


def decimal_fraction(value):
    return Decimal(value.numerator)/Decimal(value.denominator)


class InnerChoiceTests(unittest.TestCase):
    def assert_same_ball(self, first, second):
        self.assertEqual(first['radius'], second['radius'])
        self.assertEqual(first['_exact_lower'], second['_exact_lower'])
        for key in ('center', 'lower'):
            np.testing.assert_array_equal(first[key], second[key])

    def test_default_is_sharp_and_outer_does_not_depend_on_inner_choice(self):
        for nominal in ([.1, .2, .7], [0., .1, .9], [.5, .5], [1.]):
            for rho in (0., 1e-20, .1, 40., 1e308):
                with self.subTest(nominal=nominal, rho=rho):
                    default = lv.lv_balls(nominal, rho)
                    sharp = lv.lv_balls(nominal, rho, inner='sharp')
                    simple = lv.lv_balls(nominal, rho, inner='simple')
                    for a, b in zip(default, sharp):
                        self.assert_same_ball(a, b)
                    self.assert_same_ball(sharp[1], simple[1])
                    if min(nominal) == 0:
                        self.assert_same_ball(sharp[0], simple[0])

    def test_simple_uses_the_existing_directed_analytic_scale(self):
        with patch.object(lv, '_lv_inner_bounds', wraps=lv._lv_inner_bounds) as inverse:
            lv.lv_balls([.1, .2, .7], .1, inner='simple')
        inverse.assert_called_once_with(.1, 0.)
        with patch.object(lv, '_lv_inner_bounds', wraps=lv._lv_inner_bounds) as inverse:
            lv.lv_balls([.1, .2, .7], 0., inner='simple')
        inverse.assert_not_called()
        self.assertEqual(lv._lv_inner_bounds.cache_info().maxsize, 4096)
        self.assertEqual(lv._lv_outer_bounds.cache_info().maxsize, 4096)

    def test_simple_vertices_respect_kl_in_high_precision_including_zero_bins(self):
        with localcontext() as context:
            context.prec = 140
            for nominal in ([.1, .2, .7], [0., .1, .9], [.5, .5], [1.]):
                raw = tuple(Fraction.from_float(float(x)) for x in nominal)
                exact = tuple(x/sum(raw) for x in raw)
                for rho in (0., 1e-20, 1e-5, .1, 40., 1e308):
                    lower = lv.lv_balls(nominal, rho, inner='simple')[0]['_exact_lower']
                    remainder = 1-sum(lower)
                    for column in range(len(nominal)):
                        vertex = tuple(value+(remainder if j == column else 0)
                                       for j, value in enumerate(lower))
                        divergence = sum((decimal_fraction(p)*(
                            decimal_fraction(p)/decimal_fraction(q)).ln()
                            for p, q in zip(exact, vertex) if p > 0), Decimal(0))
                        self.assertLessEqual(divergence, Decimal.from_float(rho))

    def test_simple_is_contained_in_sharp_before_underflow_fallback(self):
        for nominal in ([.1, .2, .7], [0., .1, .9], [.5, .5]):
            for rho in (1e-20, 1e-5, .1, 1., 40.):
                simple = lv.lv_balls(nominal, rho, inner='simple')[0]
                sharp = lv.lv_balls(nominal, rho, inner='sharp')[0]
                self.assertTrue(all(a >= b for a, b in
                                    zip(simple['_exact_lower'], sharp['_exact_lower'])))

    def test_both_modes_keep_full_lp_and_finite_sinkhorn_certificates(self):
        cost, source, target, rho = np.array([[0., 1.], [1., 0.]]), [.75, .25], [.5, .5], .1
        with localcontext() as context:
            context.prec = 100
            radius = (1-(-2*Decimal.from_float(rho)).exp()).sqrt()
            exact = float(Decimal('.75')-(1+radius)/2)
        for choice in ('simple', 'sharp'):
            for method in ('lp', 'sinkhorn'):
                result = lv.lv_certificate(cost, source, target, rho_target=rho,
                    method=method, tau=.05, max_iter=1, inner=choice)
                self.assertLessEqual(result['L'], exact)
                self.assertGreaterEqual(result['U'], exact)
                for name in ('outer', 'inner'):
                    endpoint = result[name]
                    self.assertTrue(np.isfinite([endpoint['lower'], endpoint['upper']]).all())
                    self.assertLessEqual(endpoint['lower'], endpoint['upper'])
                    self.assertIn('feasibility_cost_budget', endpoint['diagnostics'])
                    self.assertIn('augmented_marginal_error_budget', endpoint['diagnostics'])

    def test_invalid_choice_is_rejected_even_at_zero_budget(self):
        for choice in ('SHARP', 'analytic', '', None, False, np.array(['sharp'])):
            for rho in (0., .1):
                with self.subTest(choice=choice, rho=rho):
                    with self.assertRaises(ValueError):
                        lv.lv_balls([.5, .5], rho, inner=choice)
                    with self.assertRaises(ValueError):
                        lv.lv_certificate(np.zeros((2, 2)), [.5, .5], [.5, .5],
                                          rho_target=rho, inner=choice)


if __name__ == '__main__':
    unittest.main(verbosity=2)
