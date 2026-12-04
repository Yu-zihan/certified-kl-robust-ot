"""Exact rational audit of the second-round arithmetic evaluation changes."""
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.balanced_ot import (_decimal_contexts, _dyadic_plan_sums,
                           _outward_float, _probability_intervals,
                           _weighted_sum_bounds, _weighted_sum_lower,
                           lp, plan_cost_certificate)


def rational(value):
    return Fraction.from_float(float(value))


class TransportRoundTwoTests(unittest.TestCase):
    def test_exact_integer_sums_enclose_all_fraction_products(self):
        rng = np.random.default_rng(20261018)
        cases = []
        for shape in ((1, 1), (3, 7), (6, 6), (15, 9)):
            for scale in (1e-200, 1., 1e12, 1e200):
                P = rng.random(shape)
                P[P < .6] = 0.
                P /= max(P.sum(), 1.)
                C = rng.normal(size=shape) * scale
                cases.append((C, P))
        tiny = np.nextafter(0., 1.)
        cases.extend([
            (np.array([[tiny, -tiny], [1e308, -1e308]]),
             np.array([[tiny, tiny], [.5, .5]])),
            (np.ones((3, 4)), np.zeros((3, 4))),
        ])
        down, up = _decimal_contexts()
        for C, P in cases:
            lo, hi, cost_lo, cost_hi = _dyadic_plan_sums(C, P, down, up)
            exact_sums = ([sum(map(rational, row), Fraction()) for row in P]
                          + [sum(map(rational, col), Fraction()) for col in P.T])
            for left, right, exact in zip(lo, hi, exact_sums):
                self.assertLessEqual(Fraction(left), exact)
                self.assertGreaterEqual(Fraction(right), exact)
            exact_cost = sum((rational(c) * rational(p) for c, p in zip(C.flat, P.flat)), Fraction())
            self.assertLessEqual(Fraction(cost_lo), exact_cost)
            self.assertGreaterEqual(Fraction(cost_hi), exact_cost)

    def test_lower_only_evaluation_matches_previous_directed_endpoint(self):
        rng = np.random.default_rng(214)
        down, up = _decimal_contexts()
        for size in (1, 6, 47):
            p = rng.random(size)
            p /= p.sum()
            intervals = _probability_intervals(p, down, up)
            for scale in (1e-200, 1., 1e200):
                values = rng.normal(size=size) * scale
                previous, _ = _weighted_sum_bounds(intervals, values, down, up)
                self.assertEqual(_weighted_sum_lower(intervals, values, down), previous)

    def test_scalar_outward_conversion_does_not_reverse_extreme_endpoints(self):
        for value in map(Decimal, ('0', '1e-1000', '-1e-1000', '1e1000', '-1e1000',
                                    '0.1', '-0.1', '1.00000000000000000001')):
            for upward in (False, True):
                result = _outward_float(value, upward)
                enclosed = Decimal.from_float(result)
                if upward:
                    self.assertGreaterEqual(enclosed, value)
                else:
                    self.assertLessEqual(enclosed, value)

    def test_lp_reported_value_is_the_evaluated_plan_objective(self):
        C = np.array([[0., .3, .9], [.2, .8, .1]])
        a, b = np.array([.4, .6]), np.array([.1, .3, .6])
        result = lp(C, a, b, 0.)
        self.assertEqual(result['value'], float(np.sum(C * result['plan'])))
        direct = plan_cost_certificate(C, result['plan'], a, b)
        self.assertEqual(direct['upper'], result['U'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
