"""Independent mathematical audit of the simple/sharp LV inner choice."""
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lv_certificates import lv_balls, lv_certificate


def rational(value):
    return Fraction.from_float(float(value))


def decimal_ratio(value):
    return Decimal(value.numerator)/Decimal(value.denominator)


def normalized(values):
    raw = tuple(map(rational, values))
    return tuple(value/sum(raw, Fraction()) for value in raw)


def upper_bernoulli_coordinate(mass, radius):
    """Independent mass-domain reverse-KL inversion at the active upper end."""
    m, r = Decimal.from_float(mass), Decimal.from_float(radius)
    lo, hi = m, Decimal(1)
    for _ in range(700):
        q = (lo+hi)/2
        if q == lo or q == hi:
            break
        divergence = m*(m/q).ln()+(1-m)*((1-m)/(1-q)).ln()
        if divergence <= r:
            lo = q
        else:
            hi = q
    return lo, hi


class InnerChoiceAuditTests(unittest.TestCase):
    def test_simple_inner_vertices_respect_reference_first_kl_without_tolerance(self):
        vectors = ([.1, .2, .7], [0., .1, .9], [.5, .5], [1e-300, 1.],
                   [np.nextafter(0., 1.), 1.], np.full(40, 1/40), [1.])
        radii = (0., np.nextafter(0., 1.), 1e-300, 1e-20, 1e-5, .1, 40., 1e308)
        with localcontext() as reference:
            reference.prec = 700
            for nominal in vectors:
                p = normalized(nominal)
                for rho in radii:
                    with self.subTest(nominal=nominal, rho=rho):
                        inner, _ = lv_balls(nominal, rho, inner='simple')
                        lower = inner['_exact_lower']
                        retained = sum(lower, Fraction())
                        self.assertLessEqual(retained, 1)
                        self.assertLessEqual(rational(inner['radius'])+retained, 1)
                        residual = 1-retained
                        for j in range(len(p)):
                            q = tuple(value+(residual if i == j else 0) for i, value in enumerate(lower))
                            divergence = sum((decimal_ratio(pi)*(decimal_ratio(pi)/decimal_ratio(qi)).ln()
                                              for pi, qi in zip(p, q) if pi), Decimal(0))
                            self.assertLessEqual(divergence, Decimal.from_float(rho))
                        if 0 < rho <= 40 and len(p) > 1 and all(p):
                            # q >= exp(-rho) p is the direct sufficient
                            # condition, independent of a root implementation.
                            exact_scale = (-Decimal.from_float(rho)).exp()
                            for pi, li in zip(p, lower):
                                self.assertGreaterEqual(decimal_ratio(li), exact_scale*decimal_ratio(pi))

    def test_simple_is_contained_in_sharp_and_the_outer_ball_is_identical(self):
        for nominal in ([.1, .2, .7], [0., .1, .9], [.5, .5], [1e-300, 1.],
                        np.full(40, 1/40), [1.]):
            for rho in (0., 1e-300, 1e-20, 1e-5, .1, 40., 1e308):
                with self.subTest(nominal=nominal, rho=rho):
                    simple, outer_simple = lv_balls(nominal, rho, inner='simple')
                    sharp, outer_sharp = lv_balls(nominal, rho, inner='sharp')
                    self.assertEqual(outer_simple['_exact_lower'], outer_sharp['_exact_lower'])
                    self.assertEqual(outer_simple['radius'], outer_sharp['radius'])
                    np.testing.assert_array_equal(outer_simple['lower'], outer_sharp['lower'])
                    np.testing.assert_array_equal(outer_simple['center'], outer_sharp['center'])
                    self.assertTrue(all(x >= y for x, y in zip(simple['_exact_lower'], sharp['_exact_lower'])))
                    self.assertLessEqual(simple['radius'], sharp['radius'])
                    if 0 in nominal or rho in (0., 1e-300, 1e308) or len(nominal) == 1:
                        self.assertEqual(simple['_exact_lower'], sharp['_exact_lower'])

    def test_default_remains_the_sharp_choice(self):
        nominal, rho = [.1, .2, .7], .1
        default = lv_balls(nominal, rho)
        explicit = lv_balls(nominal, rho, inner='sharp')
        for first, second in zip(default, explicit):
            self.assertEqual(first['_exact_lower'], second['_exact_lower'])
            self.assertEqual(first['radius'], second['radius'])
            np.testing.assert_array_equal(first['center'], second['center'])
            np.testing.assert_array_equal(first['lower'], second['lower'])
        cost = np.array([[0., 1.], [1., 0.]])
        a, b = [.75, .25], [.25, .75]
        default = lv_certificate(cost, a, b, rho_target=.02)
        explicit = lv_certificate(cost, a, b, rho_target=.02, inner='sharp')
        self.assertEqual(default['L'], explicit['L'])
        self.assertEqual(default['U'], explicit['U'])

    def test_extreme_budget_fallback_preserves_feasibility_without_forcing_nesting(self):
        # A sharp scale can underflow before the simple scale. The existing
        # sharp nominal-point fallback is valid but does not retain inclusion
        # of the representable simple ball; no global nesting claim is made.
        with localcontext() as reference:
            reference.prec = 700
            for rho in (400., 700.):
                simple, _ = lv_balls([.5, .5], rho, inner='simple')
                sharp, _ = lv_balls([.5, .5], rho, inner='sharp')
                self.assertEqual(sharp['_exact_lower'], (Fraction(1, 2), Fraction(1, 2)))
                self.assertLess(sum(simple['_exact_lower'], Fraction()), 1)
                lower = simple['_exact_lower']
                residual = 1-sum(lower, Fraction())
                for j in range(2):
                    q = tuple(value+(residual if i == j else 0) for i, value in enumerate(lower))
                    divergence = sum((Decimal('.5')*(Decimal('.5')/decimal_ratio(value)).ln()
                                      for value in q), Decimal(0))
                    self.assertLessEqual(divergence, Decimal.from_float(rho))

    def test_both_choices_certify_analytic_one_and_two_sided_problems(self):
        cost = np.array([[0., 1.], [1., 0.]])
        a, b, rho = [.75, .25], [.25, .75], .02
        with localcontext() as reference:
            reference.prec = 180
            root_lo, root_hi = upper_bernoulli_coordinate(.25, rho)
            values = {0.: (Decimal('.75')-root_hi, Decimal('.75')-root_lo),
                      rho: (1-2*root_hi, 1-2*root_lo)}
            for source_radius, (value_lo, value_hi) in values.items():
                for method in ('lp', 'sinkhorn'):
                    results = {}
                    for choice in ('simple', 'sharp'):
                        result = lv_certificate(cost, a, b, rho_source=source_radius,
                            rho_target=rho, method=method, tau=.05, max_iter=1, inner=choice)
                        self.assertLessEqual(Decimal.from_float(result['L']), value_lo)
                        self.assertGreaterEqual(Decimal.from_float(result['U']), value_hi)
                        results[choice] = result
                    self.assertEqual(results['simple']['L'], results['sharp']['L'])

    def test_invalid_inner_choice_is_rejected(self):
        for choice in ('', 'closed-form', None, 0):
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                lv_balls([.5, .5], .1, inner=choice)
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                lv_certificate(np.array([[0., 1.], [1., 0.]]), [.5, .5], [.5, .5],
                               rho_target=.1, inner=choice)


if __name__ == '__main__':
    unittest.main(verbosity=2)
