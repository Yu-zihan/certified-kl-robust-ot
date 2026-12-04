"""Exact-arithmetic checks for the transport certificate evaluation fast paths."""
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.balanced_ot import (_correct_dual_potentials, _decimal_contexts,
                           _probability_intervals, lp, plan_cost_certificate)


def rational(value):
    return Fraction.from_float(float(value))


class CertificateOptimizationTests(unittest.TestCase):
    def test_dyadic_normalization_encloses_exact_fraction_ratios(self):
        rng = np.random.default_rng(20261018)
        marginals = [np.full(40, 1 / 40), np.array([0., .1, .2, .7]),
                     np.array([1., np.nextafter(0., 1.), 0.])]
        for size in (2, 5, 41, 200):
            values = rng.random(size)
            values[::3] = 0.
            marginals.append(values / values.sum())
        down, up = _decimal_contexts()
        for weights in marginals:
            total = sum(map(rational, weights), Fraction())
            for weight, (lo, hi) in zip(weights, _probability_intervals(weights, down, up)):
                exact = rational(weight) / total
                self.assertLessEqual(Fraction(lo), exact)
                self.assertGreaterEqual(Fraction(hi), exact)

    def test_directed_vector_dual_is_exactly_feasible(self):
        rng = np.random.default_rng(135)
        cases = []
        for scale in (1e-200, 1., 1e12, 1e200):
            f, g = rng.normal(size=7) * scale, rng.normal(size=9) * scale
            C = f[:, None] + g[None, :] + rng.normal(size=(7, 9)) * scale * 1e-12
            cases.append((C, f, g))
        cases.extend([
            (np.array([[-1.]]), np.array([2. ** 100]), np.array([-2. ** 100])),
            (np.array([[0.]]), np.array([np.nextafter(0., 1.)]), np.array([0.])),
            # The addition overflows in binary64 and exercises Decimal fallback.
            (np.array([[np.finfo(float).max]]), np.array([np.finfo(float).max]),
             np.array([np.finfo(float).max])),
        ])
        down, up = _decimal_contexts()
        for C, f, g in cases:
            corrected = _correct_dual_potentials(C, f, g, down, up)
            self.assertTrue(np.isfinite(corrected).all())
            for i, j in np.ndindex(C.shape):
                self.assertLessEqual(rational(corrected[i]) + rational(g[j]), rational(C[i, j]))

    def test_sparse_zero_arcs_preserve_objective_and_repair_enclosures(self):
        cases = [
            (np.array([[0., 1e12], [2e12, 3e12]]),
             np.array([[.5, 0.], [0., .5 - 5e-12]]),
             np.array([.5, .5]), np.array([.5, .5])),
            (np.array([[1e200, -1e200], [1., -1.]]),
             np.array([[.25, .25], [.25, .25]]),
             np.array([.5, .5]), np.array([.5, .5])),
            (np.array([[0., 1.], [-1., .3]]),
             np.array([[np.nextafter(0., 1.), 0.], [0., 1.]]),
             np.array([0., 1.]), np.array([0., 1.])),
            (np.ones((2, 2)), np.zeros((2, 2)),
             np.array([.2, .8]), np.array([.4, .6])),
        ]
        for C, P, a, b in cases:
            result = plan_cost_certificate(C, P, a, b)
            exact_cost = sum((rational(c) * rational(p) for c, p in zip(C.flat, P.flat)), Fraction())
            ai = [rational(x) / sum(map(rational, a), Fraction()) for x in a]
            bi = [rational(x) / sum(map(rational, b), Fraction()) for x in b]
            row = [sum(map(rational, P[i]), Fraction()) for i in range(len(a))]
            col = [sum(map(rational, P[:, j]), Fraction()) for j in range(len(b))]
            exact_residual = sum((abs(x - y) for x, y in zip(row + col, ai + bi)), Fraction())
            self.assertLessEqual(rational(result['cost_lower']), exact_cost)
            self.assertGreaterEqual(rational(result['cost_upper']), exact_cost)
            self.assertGreaterEqual(rational(result['marginal_residual_l1']), exact_residual)
            self.assertGreaterEqual(rational(result['feasibility_cost_budget']),
                                    2 * exact_residual * max(map(abs, map(rational, C.flat))))

    def test_lp_encloses_column_only_exact_cost_at_multiple_scales(self):
        a = np.full(40, 1 / 40)
        b = np.array([0., .1, .2, .7])
        total_b = sum(map(rational, b), Fraction())
        for scale in (1e-100, 1., 1e12, 1e100):
            costs = np.array([0., .3, -1., 2.]) * scale
            C = np.repeat(costs[None, :], len(a), axis=0)
            exact = sum((rational(x) * rational(y) / total_b for x, y in zip(costs, b)), Fraction())
            result = lp(C, a, b, 0.)
            self.assertLessEqual(rational(result['L']), exact)
            self.assertGreaterEqual(rational(result['U']), exact)

    def test_public_entry_points_still_reject_invalid_inputs(self):
        down, up = _decimal_contexts()
        for values in ([0., 0.], [-.1, 1.1], [np.nan, 1.], [.5, .4]):
            with self.assertRaises(ValueError):
                _probability_intervals(values, down, up)
        for plan, padding in ((np.array([[-1.]]), 0.),
                              (np.array([[np.inf]]), 0.),
                              (np.array([[1.]]), -.1)):
            with self.assertRaises(ValueError):
                plan_cost_certificate(np.zeros((1, 1)), plan, [1.], [1.], padding)


if __name__ == '__main__':
    unittest.main(verbosity=2)
