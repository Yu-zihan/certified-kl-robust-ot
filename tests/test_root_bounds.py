"""One-sided inversion checks using analytic and independent mass-domain roots."""
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lv_certificates import (_coordinate_lower, _lv_inner_bounds, _lv_outer_bounds,
                    lv_balls, lv_certificate)


def reference_floor(rho, mass):
    """Independently invert d_Ber(mass || q) directly in q at 100 digits."""
    with localcontext() as ctx:
        ctx.prec = 100
        m, r = Decimal.from_float(mass), Decimal.from_float(rho)
        lo, hi = Decimal(0), m
        for _ in range(800):
            q = (lo+hi)/2
            if q == lo or q == hi:
                break
            kl = m*(m/q).ln() + (1-m)*((1-m)/(1-q)).ln()
            if kl > r:
                lo = q
            else:
                hi = q
        return lo, hi


class RootBoundTests(unittest.TestCase):
    def test_inner_scalar_radius_and_scale_are_jointly_inward(self):
        cases = ((0., .5), (1e-300, .5), (1e-20, .125),
                 (.1, 0.), (.1, .125), (.1, .5), (.1, .9),
                 (40., .5), (.1, 1e-300), (1e308, .5))
        for rho, mass in cases:
            for controls in ({}, dict(max_iter=1), dict(tol=1e308)):
                with self.subTest(rho=rho, mass=mass, controls=controls):
                    radius, scale = _lv_inner_bounds(rho, mass, **controls)
                    self.assertTrue(np.isfinite([radius, scale]).all())
                    self.assertTrue(0 <= radius <= 1 and 0 <= scale <= 1)
                    # Separately valid endpoints must still describe an inward
                    # ball when a caller combines their returned float values.
                    self.assertLessEqual(Fraction.from_float(radius)
                                         +Fraction.from_float(scale), 1)

    def test_outer_scalar_radius_and_floor_are_jointly_outward(self):
        cases = ((0., .5), (1e-300, .5), (1e-20, .125),
                 (.1, .125), (.1, .5), (.1, .9), (.1, 1.),
                 (40., .5), (.1, 1e-300), (1e308, 1e-300))
        for rho, mass in cases:
            for controls in ({}, dict(max_iter=1), dict(tol=1e308)):
                with self.subTest(rho=rho, mass=mass, controls=controls):
                    radius, floor = _lv_outer_bounds(rho, mass, **controls)
                    self.assertTrue(np.isfinite([radius, floor]).all())
                    self.assertTrue(0 <= radius <= 1 and 0 <= floor <= mass)
                    retained = Fraction.from_float(floor)/Fraction.from_float(mass)
                    # Rounding the coordinate floor down must not make its
                    # paired radius smaller than the corresponding outer set.
                    self.assertGreaterEqual(Fraction.from_float(radius)+retained, 1)

    def test_scale_rounded_to_one_has_zero_inner_radius(self):
        for mass in (0., .125, .5, .9):
            for controls in ({}, dict(max_iter=1), dict(tol=1e308)):
                with self.subTest(mass=mass, controls=controls):
                    radius, scale = _lv_inner_bounds(1e-300, mass, **controls)
                    self.assertEqual(scale, 1.)
                    self.assertEqual(radius, 0.)
        nominal = np.array([.1, .2, .7])
        raw = tuple(Fraction.from_float(float(v)) for v in nominal)
        exact_nominal = tuple(v/sum(raw) for v in raw)
        inner, _ = lv_balls(nominal, 1e-300)
        self.assertEqual(inner['radius'], 0.)
        self.assertEqual(inner['_exact_lower'], exact_nominal)

    def test_public_radii_preserve_exact_retained_mass_direction(self):
        for nominal in (np.array([.1, .2, .7]), np.full(40, 1/40),
                        np.array([1e-300, 1.])):
            raw = tuple(Fraction.from_float(float(v)) for v in nominal)
            self.assertNotEqual(sum(raw), 1)
            exact_nominal = tuple(v/sum(raw) for v in raw)
            for rho in (0., 1e-300, 1e-20, .1, 40., 1e308):
                with self.subTest(nominal=nominal, rho=rho):
                    inner, outer = lv_balls(nominal, rho)
                    inner_total = sum(inner['_exact_lower'])
                    outer_total = sum(outer['_exact_lower'])
                    self.assertLessEqual(Fraction.from_float(inner['radius'])+inner_total, 1)
                    self.assertGreaterEqual(Fraction.from_float(outer['radius'])+outer_total, 1)
                    if rho in (0., 1e-300, 1e308):
                        # Zero budgets, rounding to the nominal point, and
                        # extreme-budget underflow all keep the same singleton.
                        self.assertEqual(inner['_exact_lower'], exact_nominal)
                        self.assertEqual(inner['radius'], 0.)

    def test_exact_nominal_normalization_and_lower_masses(self):
        for nominal in (np.array([.1, .2, .7]), np.full(40, 1/40)):
            raw = tuple(Fraction.from_float(float(v)) for v in nominal)
            self.assertNotEqual(sum(raw), 1)
            exact_nominal = tuple(v/sum(raw) for v in raw)
            for rho in (0., 1e-20, .1, 40., 1e308):
                with self.subTest(size=len(nominal), rho=rho):
                    with patch('src.lv_certificates._lv_inner_bounds', wraps=_lv_inner_bounds) as inverse:
                        inner, outer = lv_balls(nominal, rho)
                    if rho == 0:
                        inverse.assert_not_called()  # The zero-budget ball is exact.
                    else:
                        used_minimum = Fraction.from_float(inverse.call_args.args[1])
                        self.assertLessEqual(used_minimum, min(exact_nominal))
                    for ball in (inner, outer):
                        exact_lower = ball['_exact_lower']
                        self.assertTrue(all(isinstance(v, Fraction) for v in exact_lower))
                        self.assertLessEqual(sum(exact_lower), 1)
                        self.assertTrue(all(0 <= lower <= mass for lower, mass
                                            in zip(exact_lower, exact_nominal)))
                    if rho == 0:
                        self.assertEqual(inner['_exact_lower'], exact_nominal)
                        self.assertEqual(outer['_exact_lower'], exact_nominal)
                        self.assertEqual(sum(inner['_exact_lower']), 1)

    def test_sharp_inner_half_mass_encloses_closed_form(self):
        for rho in (1e-20, 1e-12, 1e-5, .1, 5., 40.):
            with self.subTest(rho=rho), localcontext() as ctx:
                ctx.prec = 100
                r = Decimal.from_float(rho)
                tail = (-2*r).exp()
                sharp_radius = (1-tail).sqrt()
                sharp_scale = tail/(1+sharp_radius)
                radius, scale = _lv_inner_bounds(rho, .5)
                self.assertLessEqual(Decimal.from_float(radius), sharp_radius)
                self.assertGreaterEqual(Decimal.from_float(scale), sharp_scale)
                self.assertLess(float(sharp_radius-Decimal.from_float(radius)), 2e-12)
                inner, _ = lv_balls([.5, .5], rho)
                for mass in inner['lower']:
                    self.assertGreaterEqual(Decimal.from_float(float(mass)), sharp_scale/2)

    def test_inner_all_vertices_respect_asymmetric_kl_budget(self):
        for p in (np.array([.25, .75]), np.array([.125, .25, .625])):
            for rho in (1e-20, 1e-5, .1, 5., 40.):
                with self.subTest(p=p, rho=rho), localcontext() as ctx:
                    ctx.prec = 100
                    inner, _ = lv_balls(p, rho)
                    nominal = [Decimal.from_float(float(v)) for v in p]
                    lower = [Decimal.from_float(float(v)) for v in inner['lower']]
                    residual = 1-sum(lower)
                    self.assertGreaterEqual(residual, 0)
                    for j in range(len(p)):
                        vertex = [v+(residual if i == j else 0) for i, v in enumerate(lower)]
                        divergence = sum(v*(v/q).ln() for v, q in zip(nominal, vertex))
                        self.assertLessEqual(divergence, Decimal.from_float(rho))

    def test_inner_iteration_limit_retains_inward_endpoint(self):
        with localcontext() as ctx:
            ctx.prec = 100
            r = Decimal.from_float(.1)
            sharp = (1-(-2*r).exp()).sqrt()
            early, early_scale = _lv_inner_bounds(.1, .5, max_iter=1)
            refined, refined_scale = _lv_inner_bounds(.1, .5)
            self.assertLessEqual(Decimal.from_float(early), sharp)
            self.assertLessEqual(Decimal.from_float(refined), sharp)
            self.assertGreaterEqual(refined, early)
            self.assertLessEqual(refined_scale, early_scale)

    def test_sharp_inner_closes_two_point_upper_bound(self):
        cost = np.array([[0., 1.], [1., 0.]])
        source, target, rho = np.array([.75, .25]), np.array([.25, .75]), .1
        result = lv_certificate(cost, source, target, rho_target=rho)
        old_upper = .75*np.exp(-rho)-.25
        self.assertLess(result['U'], old_upper-.1)
        self.assertLess(result['U']-result['L'], 1e-7)

    def test_inner_zero_entries_tiny_budgets_and_underflow(self):
        inner, _ = lv_balls([1., 0.], .1)
        self.assertGreaterEqual(inner['lower'][0], np.exp(-.1))
        self.assertEqual(inner['lower'][1], 0.)
        for rho in (0., 1e-300, 1e308):
            inner, _ = lv_balls([.25, .75], rho)
            np.testing.assert_array_equal(inner['lower'], [.25, .75])
            self.assertEqual(inner['radius'], 0.)
        inner, _ = lv_balls([1e-300, 1.], .1)
        self.assertTrue(np.all(np.isfinite(inner['lower'])))
        self.assertTrue(np.all(inner['lower'] > 0))
        for options in (dict(max_iter=0), dict(max_iter=1.5), dict(tol=0.), dict(tol=np.nan)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                _lv_inner_bounds(.1, .5, **options)

    def test_half_mass_radius_and_floor_enclose_closed_form(self):
        for rho in (1e-20, 1e-12, 1e-5, .1, 5.):
            with self.subTest(rho=rho), localcontext() as ctx:
                ctx.prec = 100
                r = Decimal.from_float(rho)
                sharp_radius = (1-(-2*r).exp()).sqrt()
                sharp_floor = (1-sharp_radius)/2
                radius, floor = _lv_outer_bounds(rho, .5)
                self.assertGreaterEqual(Decimal.from_float(radius), sharp_radius)
                self.assertLessEqual(Decimal.from_float(floor), sharp_floor)
                self.assertLess(float(Decimal.from_float(radius)-sharp_radius), 2e-12)

    def test_nonuniform_floors_have_correct_direction_without_tolerance(self):
        for mass, rho in ((.1, 1e-5), (.025, 1e-5), (.025, .1),
                          (.001, .01), (.0004, .1), (.9, .1)):
            with self.subTest(mass=mass, rho=rho), localcontext() as ctx:
                ctx.prec = 100
                root_lo, root_hi = reference_floor(rho, mass)
                radius, _ = _lv_outer_bounds(rho, mass)
                floor = float(_coordinate_lower(np.array([mass]), rho)[0])
                self.assertLessEqual(Decimal.from_float(floor), root_lo)
                self.assertGreaterEqual(Decimal.from_float(radius),
                                        1-root_lo/Decimal.from_float(mass))
                self.assertLess(float(root_hi-Decimal.from_float(floor)), 2e-12)

    def test_iteration_limit_keeps_safe_endpoint(self):
        with localcontext() as ctx:
            ctx.prec = 100
            sharp = (1-(-2*Decimal.from_float(.1)).exp()).sqrt()
            early, _ = _lv_outer_bounds(.1, .5, max_iter=1)
            refined, _ = _lv_outer_bounds(.1, .5, tol=1e-14)
            self.assertGreaterEqual(Decimal.from_float(early), sharp)
            self.assertGreaterEqual(Decimal.from_float(refined), sharp)
            self.assertLessEqual(refined, early)

    def test_recenter_preserves_tiny_floors_and_radius_direction(self):
        weights = np.arange(1, 41, dtype=float)**-2
        weights /= weights.sum()
        _, outer = lv_balls(weights, .1)
        self.assertEqual(_lv_outer_bounds(.1, float(weights[-1]))[0], 1.)
        self.assertGreater(outer['lower'][-1], 0.)
        np.testing.assert_allclose((1-outer['radius'])*outer['center'],
                                   outer['lower'], atol=1e-15)
        with localcontext() as ctx:
            ctx.prec = 100
            mass = sum((Decimal.from_float(float(v)) for v in outer['lower']), Decimal(0))
            self.assertGreaterEqual(Decimal.from_float(outer['radius']), 1-mass)

    def test_zero_radius_singleton_and_unobserved_bins(self):
        nominal = np.array([.25, .75])
        inner, outer = lv_balls(nominal, 0.)
        for ball in (inner, outer):
            self.assertEqual(ball['radius'], 0.)
            np.testing.assert_array_equal(ball['lower'], nominal)
            np.testing.assert_array_equal(ball['center'], nominal)
        for ball in lv_balls([1.], .1):
            self.assertEqual(ball['radius'], 0.)
            np.testing.assert_array_equal(ball['lower'], [1.])
        _, outer = lv_balls([1., 0.], .1)
        with localcontext() as ctx:
            ctx.prec = 100
            self.assertLessEqual(Decimal.from_float(float(outer['lower'][0])),
                                 (-Decimal.from_float(.1)).exp())
        self.assertEqual(outer['lower'][1], 0.)

    def test_extreme_inputs_and_invalid_controls(self):
        self.assertEqual(_lv_outer_bounds(.1, 1e-300), (1., 0.))
        self.assertEqual(_lv_outer_bounds(1e308, 1e-300), (1., 0.))
        for options in (dict(max_iter=0), dict(max_iter=1.5), dict(tol=0.), dict(tol=np.nan)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                _lv_outer_bounds(.1, .5, **options)


if __name__ == '__main__':
    unittest.main(verbosity=2)
