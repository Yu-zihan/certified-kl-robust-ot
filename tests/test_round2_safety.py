"""Independent exact-rational checks for second-round certificate arithmetic."""
from decimal import Context, Decimal, DecimalException, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lv_certificates import _exponential_root_signs, lv_balls, solve_lv
from src.balanced_ot import _decimal_contexts, _probability_intervals, plan_cost_certificate


def ratio(value):
    return Fraction.from_float(float(value))


def normalize(values):
    values = tuple(map(ratio, values))
    total = sum(values, Fraction())
    return tuple(value/total for value in values)


def ball(lower):
    return dict(lower=np.array([float(value) for value in lower]),
                _exact_lower=tuple(lower))


class RoundTwoSafetyTests(unittest.TestCase):
    def test_augmented_marginal_tv_is_exactly_budgeted(self):
        examples = [
            (Fraction(1, 7), Fraction(1, 11), Fraction(1, 13)),
            (Fraction(0), Fraction(1, 10), Fraction(9, 10)),
            (Fraction(1, 10**400), Fraction(1, 3), Fraction(1, 7)),
            normalize(np.full(40, 1/40)),
        ]
        for source in examples:
            for target in examples[:3]:
                for scale in (1e-200, 1., 1e200):
                    with self.subTest(source_size=len(source), target_size=len(target), scale=scale):
                        cost = np.linspace(-scale, scale, (len(source)+1)*(len(target)+1)).reshape(
                            len(source)+1, len(target)+1)
                        passed = []

                        def endpoint(C, a, b, padding):
                            passed.extend((a.copy(), b.copy()))
                            plan = np.outer(a, b)
                            return dict(L=0., U=1., gap=1., plan=plan,
                                        value=float(np.sum(C*plan)), solver_status='audit_stub')

                        with patch('src.lv_certificates.lp', side_effect=endpoint):
                            result = solve_lv(cost, ball(source), ball(target), method='lp')
                        error = Fraction()
                        for exact_lower, rounded in zip((source, target), passed):
                            exact_marginal = tuple(exact_lower)+(1-sum(exact_lower, Fraction()),)
                            expected_float = np.array([float(value) for value in exact_marginal])
                            expected_float /= expected_float.sum()
                            np.testing.assert_array_equal(rounded, expected_float)
                            represented = normalize(rounded)
                            error += sum((abs(x-y) for x, y in zip(exact_marginal, represented)), Fraction())/2
                        error *= ratio(cost.max())-ratio(cost.min())
                        diagnostic = result['diagnostics']['augmented_marginal_error_budget']
                        self.assertGreaterEqual(ratio(diagnostic), error)
                        self.assertLessEqual(ratio(result['lower']), -error)
                        self.assertGreaterEqual(ratio(result['upper']), 1+error)

    def test_public_ball_metadata_preserves_exact_normalization(self):
        tiny = np.nextafter(0., 1.)
        for nominal in ([.1, .2, .7], [0., .1, .9], [tiny, 1.], np.full(40, 1/40)):
            expected = normalize(nominal)
            for rho in (0., tiny, 1e-20, 1e-5, .1, 40., 1e308):
                with self.subTest(nominal=nominal, rho=rho):
                    inner, outer = lv_balls(nominal, rho)
                    for result in (inner, outer):
                        self.assertTrue(all(isinstance(value, Fraction) for value in result['_exact_lower']))
                        self.assertTrue(all(0 <= x <= y for x, y in zip(result['_exact_lower'], expected)))
                        self.assertLessEqual(sum(result['_exact_lower'], Fraction()), 1)
                    self.assertLessEqual(ratio(inner['radius'])+sum(inner['_exact_lower'], Fraction()), 1)
                    self.assertGreaterEqual(ratio(outer['radius'])+sum(outer['_exact_lower'], Fraction()), 1)
                    if rho == 0:
                        self.assertEqual(inner['_exact_lower'], expected)
                        self.assertEqual(outer['_exact_lower'], expected)
                        np.testing.assert_array_equal(inner['lower'], np.asarray(nominal)/np.sum(nominal))

    def test_exponential_sign_transform_encloses_independent_high_precision_values(self):
        evaluated = 0
        with localcontext() as reference:
            reference.prec = 700
            one = Decimal(1)
            radius = Decimal.from_float(.1)
            for mass in (1e-200, .0004, .125, .5, .9, np.nextafter(1., 0.)):
                exact_mass = Decimal.from_float(mass)
                for inner in (False, True):
                    nearest = Context(prec=64 if inner else 48)
                    down, up = nearest.copy(), nearest.copy()
                    down.rounding, up.rounding = ROUND_FLOOR, ROUND_CEILING
                    complement_lo = down.subtract(one, exact_mass)
                    complement_hi = up.subtract(one, exact_mass)
                    if inner:
                        wl, wh, vl, vh = complement_lo, complement_hi, exact_mass, exact_mass
                        w, v = one-exact_mass, exact_mass
                    else:
                        wl, wh, vl, vh = exact_mass, exact_mass, complement_lo, complement_hi
                        w, v = exact_mass, one-exact_mass
                    signs = _exponential_root_signs(wl, wh, vl, vh, radius, nearest, down, up)
                    for factor in (Decimal(0), Decimal('.5'), one):
                        x = radius/w*factor
                        try:
                            lower, upper = signs(x)
                        except DecimalException:
                            # The production fast proposal catches these and
                            # keeps the original logarithmic root fallback.
                            continue
                        target = v*((w*x-radius)/v).exp()-(one-w*(-x).exp())
                        self.assertLessEqual(lower, target)
                        self.assertGreaterEqual(upper, target)
                        evaluated += 1
        self.assertGreaterEqual(evaluated, 24)

    def test_probability_intervals_enclose_unusual_exact_float_totals(self):
        down, up = _decimal_contexts()
        tiny = np.nextafter(0., 1.)
        vectors = [np.array([tiny, 1.]), np.array([.1, .2, .7]), np.full(40, 1/40),
                   np.array([0., .5, .5, tiny]), np.array([1.-2e-12, 1e-12, 1e-12])]
        for weights in vectors:
            exact = normalize(weights)
            intervals = _probability_intervals(weights, down, up)
            for reference, (lower, upper) in zip(exact, intervals):
                self.assertLessEqual(Fraction(lower), reference)
                self.assertGreaterEqual(Fraction(upper), reference)

    def test_plan_objective_and_repair_use_exact_normalized_marginals(self):
        rng = np.random.default_rng(2026101804)
        for n, m in ((1, 3), (3, 4), (8, 6), (40, 3)):
            for scale in (1e-200, 1., 1e200):
                with self.subTest(n=n, m=m, scale=scale):
                    cost = rng.normal(size=(n, m))*scale
                    a, b = rng.dirichlet(np.ones(n)), rng.dirichlet(np.ones(m))
                    a[0] = np.nextafter(a[0], np.inf)
                    plan = np.outer(a, b)
                    plan[rng.random(size=plan.shape) < .6] = 0.
                    plan[0, 0] = np.nextafter(0., 1.)
                    result = plan_cost_certificate(cost, plan, a, b)
                    exact_a, exact_b = normalize(a), normalize(b)
                    rows = tuple(sum(map(ratio, row), Fraction()) for row in plan)
                    cols = tuple(sum(map(ratio, plan[:, j]), Fraction()) for j in range(m))
                    objective = sum((ratio(c)*ratio(p) for c, p in zip(cost.flat, plan.flat)), Fraction())
                    residual = sum((abs(x-y) for x, y in zip(rows+cols, exact_a+exact_b)), Fraction())
                    repair = 2*residual*max(map(abs, map(ratio, cost.flat)))
                    self.assertLessEqual(ratio(result['cost_lower']), objective)
                    self.assertGreaterEqual(ratio(result['cost_upper']), objective)
                    self.assertGreaterEqual(ratio(result['marginal_residual_l1']), residual)
                    self.assertGreaterEqual(ratio(result['feasibility_cost_budget']), repair)
                    self.assertGreaterEqual(ratio(result['upper']), objective+repair)

    def test_exact_ball_input_validation_is_retained(self):
        cost = np.ones((3, 3))
        good = ball((Fraction(1, 4), Fraction(1, 4)))
        bad = [dict(lower=np.array([.2, .3]), _exact_lower=(Fraction(1, 4),)),
               dict(lower=np.array([.2, .3]), _exact_lower=(Fraction(-1, 4), Fraction(1, 4))),
               dict(lower=np.array([.2, .3]), _exact_lower=(Fraction(3, 4), Fraction(3, 4))),
               dict(lower=np.array([-.2, .3])), dict(lower=np.array([np.nan, .3]))]
        for invalid in bad:
            with self.assertRaises(ValueError):
                solve_lv(cost, invalid, good, method='lp')


if __name__ == '__main__':
    unittest.main(verbosity=2)
