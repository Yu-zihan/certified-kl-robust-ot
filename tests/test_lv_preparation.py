"""Exact arithmetic equivalence and per-call LV preparation checks."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.lv_certificates as lv


def reference_float(value, upward):
    result = float(value)
    rounded = Fraction.from_float(result)
    if upward and rounded < value:
        result = float(np.nextafter(result, np.inf))
    elif not upward and rounded > value:
        result = float(np.nextafter(result, -np.inf))
    return result


class LVPreparationTests(unittest.TestCase):
    def test_directed_rational_conversion_is_bitwise_identical(self):
        rng = np.random.default_rng(2026101805)
        values = [Fraction(1, 10**320), Fraction(1, 2**1074), Fraction(0),
                  Fraction(1, 3), Fraction(2**1023)]
        values += [Fraction(int(rng.integers(-10**12, 10**12)),
                            int(rng.integers(1, 10**12))) for _ in range(200)]
        for value in values:
            for upward in (False, True):
                with self.subTest(value=value, upward=upward):
                    self.assertEqual(lv._fraction_float(value, upward),
                                     reference_float(value, upward))

    def test_prepared_marginal_and_tv_equal_original_fraction_formula(self):
        tiny = np.nextafter(0., 1.)
        examples = [(Fraction(1, 7), Fraction(1, 11), Fraction(1, 13)),
                    (Fraction(1, 10**400), Fraction(1, 3)),
                    tuple(Fraction.from_float(float(x)) for x in (.1, .2, .7)),
                    (Fraction.from_float(tiny), Fraction(0), Fraction(1, 2))]
        for lower in examples:
            with self.subTest(size=len(lower)):
                ball = dict(lower=np.array([float(x) for x in lower]), _exact_lower=lower)
                marginal, budget = lv._prepare_lv_marginal(ball)
                exact = lower+(1-sum(lower),)
                expected = np.array([float(x) for x in exact])
                expected /= expected.sum()
                np.testing.assert_array_equal(marginal, expected)
                rounded = tuple(Fraction.from_float(float(x)) for x in expected)
                total = sum(rounded)
                reference = sum(abs(a-b/total) for a, b in zip(exact, rounded))/2
                self.assertEqual(budget, reference)

    def test_fixed_source_preparation_is_reused_only_within_one_call(self):
        cost = np.array([[0., 1.], [1., 0.]])
        for rho_source, rho_target, calls in ((0., .1, 3), (0., 0., 2), (.1, .1, 4)):
            with self.subTest(rho_source=rho_source, rho_target=rho_target):
                with patch.object(lv, '_prepare_lv_marginal',
                                  wraps=lv._prepare_lv_marginal) as prepare:
                    lv.lv_certificate(cost, [.75, .25], [.25, .75],
                                      rho_source=rho_source, rho_target=rho_target)
                self.assertEqual(prepare.call_count, calls)

    def test_public_solve_does_not_reuse_stale_mutated_ball(self):
        ball = lv.lv_balls([.5, .5], 0.)[0]
        lv.solve_lv(np.zeros((3, 3)), ball, ball)
        ball['lower'][0] = -1
        with self.assertRaises(ValueError):
            lv.solve_lv(np.zeros((3, 3)), ball, ball)


if __name__ == '__main__':
    unittest.main(verbosity=2)
