"""Independent checks of the final exponential-interval arithmetic shortcut."""
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lv_certificates import _exponential_root_signs, lv_balls


class CountingContext:
    """Delegate exact Decimal operations while recording exponential calls."""
    def __init__(self, precision):
        self.context = Context(prec=precision)
        self.exponentials = []

    def exp(self, value):
        self.exponentials.append(value)
        return self.context.exp(value)

    def __getattr__(self, name):
        return getattr(self.context, name)


def context_and_signs(wl, wh, vl, vh, radius, precision=64):
    nearest = CountingContext(precision)
    down, up = nearest.context.copy(), nearest.context.copy()
    down.rounding, up.rounding = ROUND_FLOOR, ROUND_CEILING
    signs = _exponential_root_signs(wl, wh, vl, vh, radius, nearest, down, up)
    return nearest, signs


class RootReuseTests(unittest.TestCase):
    def test_narrow_sign_interval_uses_two_exponentials_and_encloses_truth(self):
        # One exponential evaluates the interval's lower argument, and one
        # evaluates exp(-x). The upper argument is certified algebraically.
        with localcontext() as reference:
            reference.prec = 700
            for precision in (48, 64):
                for radius in (Decimal('.1'), Decimal.from_float(.1), Decimal.from_float(1e-12)):
                    for x in (Decimal('.3'), Decimal('1.25'), Decimal('15.')):
                        with self.subTest(precision=precision, radius=radius, x=x):
                            half = Decimal('.5')
                            nearest, signs = context_and_signs(half, half, half, half, radius, precision)
                            lower, upper = signs(x)
                            truth = half*((half*x-radius)/half).exp()-(1-half*(-x).exp())
                            self.assertLessEqual(lower, truth)
                            self.assertGreaterEqual(upper, truth)
                            self.assertEqual(len(nearest.exponentials), 2)

    def test_wide_or_unit_argument_width_uses_direct_upper_exponential(self):
        with localcontext() as reference:
            reference.prec = 700
            half = Decimal('.5')
            for wh in (half, Decimal(1)):
                nearest, signs = context_and_signs(Decimal(0), wh, half, half, Decimal(0))
                lower, upper = signs(Decimal(1))
                truth = half*Decimal(1).exp()-(1-half*Decimal(-1).exp())
                self.assertLessEqual(lower, truth)
                self.assertGreaterEqual(upper, truth)
                self.assertEqual(len(nearest.exponentials), 3)

    def test_positive_width_near_one_preserves_upper_direction(self):
        with localcontext() as reference:
            reference.prec = 700
            wl, wh = Decimal(0), Decimal('.499999999999999999999999')
            vl, vh = Decimal('.5'), Decimal('.75')
            nearest, signs = context_and_signs(wl, wh, vl, vh, Decimal(0))
            lower, upper = signs(Decimal(1))
            w, v = Decimal('.25'), Decimal('.75')
            truth = v*(w/v).exp()-(1-w*Decimal(-1).exp())
            self.assertLessEqual(lower, truth)
            self.assertGreaterEqual(upper, truth)
            self.assertEqual(len(nearest.exponentials), 2)

    def test_retained_endpoint_bounds_are_local_and_enclose_the_exponential(self):
        nearest = Context(prec=64)
        down, up = nearest.copy(), nearest.copy()
        down.rounding, up.rounding = ROUND_FLOOR, ROUND_CEILING
        retained = {}
        half = Decimal('.5')
        signs = _exponential_root_signs(half, half, half, half, Decimal('.1'),
                                        nearest, down, up, retained)
        for x in (Decimal('.3'), Decimal('.4'), Decimal('.5')):
            signs(x)
        self.assertEqual(tuple(retained), (Decimal('.3'), Decimal('.4')))
        with localcontext() as reference:
            reference.prec = 700
            for x, (lower, upper) in retained.items():
                truth = (-x).exp()
                self.assertLessEqual(lower, truth)
                self.assertGreaterEqual(upper, truth)
        other = {}
        _exponential_root_signs(half, half, half, half, Decimal('.1'),
                                nearest, down, up, other)(Decimal('.7'))
        self.assertEqual(tuple(other), (Decimal('.7'),))
        self.assertEqual(tuple(retained), (Decimal('.3'), Decimal('.4')))

    def test_zero_radius_preserves_public_and_exact_point_ball_fields(self):
        for nominal in ([.1, .2, .7], [0., .1, .9], [np.nextafter(0., 1.), 1.],
                        np.full(40, 1/40), [1.]):
            weights = np.asarray(nominal, float)
            p = weights/weights.sum()
            raw = tuple(Fraction.from_float(float(value)) for value in weights)
            exact = tuple(value/sum(raw, Fraction()) for value in raw)
            inner, outer = lv_balls(weights, 0.)
            np.testing.assert_array_equal(inner['center'], p)
            np.testing.assert_array_equal(outer['center'], p/float(p.sum()))
            for result in (inner, outer):
                np.testing.assert_array_equal(result['lower'], p)
                self.assertEqual(result['radius'], 0.)
                self.assertEqual(result['_exact_lower'], exact)


if __name__ == '__main__':
    unittest.main(verbosity=2)
