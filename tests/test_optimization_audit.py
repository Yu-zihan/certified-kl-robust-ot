"""Independent exact-rational and high-precision endpoint audit.

The tests check mathematical inequalities at returned endpoints, rather than
repeating the production inversion or its residual interval implementation.
They deliberately use precision beyond the production Decimal contexts.
"""
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lv_certificates import _lv_inner_bounds, _lv_outer_bounds, lv_balls
from src.balanced_ot import lp, plan_cost_certificate


def rational(value):
    return Fraction.from_float(float(value))


def decimal_fraction(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def bernoulli_kl(mass, coordinate):
    """Reference-first Bernoulli KL, evaluated independently at 700 digits."""
    m, q = Decimal.from_float(mass), Decimal.from_float(coordinate)
    if not m:
        return -(1-q).ln()
    if m == 1:
        return -q.ln()
    return m*(m/q).ln() + (1-m)*((1-m)/(1-q)).ln()


def inner_envelope(mass, scale):
    """Worst vertex KL for retained scale s, with independent log formula."""
    m, s = Decimal.from_float(mass), Decimal.from_float(scale)
    if s == 1 or m == 1:
        return Decimal(0)
    if not m:
        return -s.ln()
    q = 1-(1-m)*s
    return -(1-m)*s.ln() + m*(m/q).ln()


class OptimizationAuditTests(unittest.TestCase):
    def test_scalar_root_endpoints_respect_inequalities_without_float_tolerance(self):
        cases = [
            (0., 0.), (0., .4), (0., 1.),
            (np.nextafter(0., 1.), .5), (1e-300, .125),
            (1e-20, .5), (1e-12, 1e-300), (1e-12, 1e-12),
            (.1, np.nextafter(0., 1.)), (.1, 1e-300),
            (.1, .001), (.1, .025), (.1, .1), (.1, .5), (.1, .9),
            (.1, np.nextafter(1., 0.)), (.1, 1.),
            (40., .5), (745., .1), (1e308, .5), (1e308, 1e-300),
        ]
        rng = np.random.default_rng(2026101801)
        for _ in range(40):
            rho = float(10.**rng.uniform(-18, 3))
            branch = int(rng.integers(3))
            mass = (float(10.**rng.uniform(-300, -.0001)) if branch == 0 else
                    float(1-10.**rng.uniform(-15, -.0001)) if branch == 1 else
                    float(rng.uniform(.001, .999)))
            cases.append((rho, mass))
        controls = ({}, {"max_iter": 1}, {"tol": 1e308})
        with localcontext() as context:
            context.prec = 700
            for rho, mass in cases:
                for options in controls:
                    with self.subTest(rho=rho, mass=mass, options=options):
                        outer_radius, floor = _lv_outer_bounds(rho, mass, **options)
                        inner_radius, scale = _lv_inner_bounds(rho, mass, **options)
                        self.assertTrue(np.isfinite([outer_radius, floor, inner_radius, scale]).all())
                        self.assertTrue(0 <= floor <= mass and 0 <= scale <= 1)
                        self.assertTrue(0 <= outer_radius <= 1 and 0 <= inner_radius <= 1)
                        if mass and floor:
                            self.assertGreaterEqual(bernoulli_kl(mass, floor), Decimal.from_float(rho))
                            self.assertGreaterEqual(rational(outer_radius) + rational(floor)/rational(mass), 1)
                        if scale:
                            self.assertLessEqual(inner_envelope(mass, scale), Decimal.from_float(rho))
                        self.assertLessEqual(rational(inner_radius)+rational(scale), 1)

    def test_exactly_normalized_inner_vertices_stay_inside_budget(self):
        vectors = ([.1, .2, .7], [0., .1, .9], [1e-300, 1.],
                   [np.nextafter(0., 1.), 1.], np.full(40, 1/40),
                   [1.])
        radii = (0., np.nextafter(0., 1.), 1e-20, 1e-5, .1, 40., 1e308)
        with localcontext() as context:
            context.prec = 700
            for nominal in vectors:
                raw = tuple(map(rational, nominal))
                p = tuple(v/sum(raw) for v in raw)
                for rho in radii:
                    with self.subTest(nominal=nominal, rho=rho):
                        inner, outer = lv_balls(nominal, rho)
                        il, ol = inner['_exact_lower'], outer['_exact_lower']
                        self.assertLessEqual(sum(il), 1)
                        self.assertLessEqual(sum(ol), 1)
                        self.assertLessEqual(rational(inner['radius'])+sum(il), 1)
                        self.assertGreaterEqual(rational(outer['radius'])+sum(ol), 1)
                        residual = 1-sum(il)
                        for j in range(len(p)):
                            q = tuple(value+(residual if i == j else 0) for i, value in enumerate(il))
                            divergence = sum((decimal_fraction(pi)*(decimal_fraction(pi)/decimal_fraction(qi)).ln()
                                              for pi, qi in zip(p, q) if pi), Decimal(0))
                            self.assertLessEqual(divergence, Decimal.from_float(rho))

    def test_plan_certificates_cover_exact_cost_and_exact_residual_repair(self):
        rng = np.random.default_rng(2026101802)
        for n, m, scale in ((1, 3, 1.), (3, 4, 1e12), (5, 5, 1e-12), (8, 6, 3.)):
            for sparse in (False, True):
                with self.subTest(n=n, m=m, scale=scale, sparse=sparse):
                    cost = rng.normal(size=(n, m))*scale
                    a, b = rng.dirichlet(np.ones(n)), rng.dirichlet(np.ones(m))
                    plan = np.outer(a, b)
                    if sparse:
                        plan[rng.uniform(size=plan.shape) < .5] = 0.
                    plan *= 1-7e-12
                    result = plan_cost_certificate(cost, plan, a, b)
                    exact_a, exact_b = tuple(map(rational, a)), tuple(map(rational, b))
                    exact_a = tuple(v/sum(exact_a) for v in exact_a)
                    exact_b = tuple(v/sum(exact_b) for v in exact_b)
                    exact_plan = [[rational(v) for v in row] for row in plan]
                    exact_cost = sum((rational(cost[i, j])*exact_plan[i][j]
                                      for i in range(n) for j in range(m)), Fraction())
                    residual = (sum((abs(sum(row)-target) for row, target in zip(exact_plan, exact_a)), Fraction())
                                +sum((abs(sum(exact_plan[i][j] for i in range(n))-exact_b[j]) for j in range(m)), Fraction()))
                    repair = 2*residual*max(map(abs, map(rational, cost.flat)))
                    self.assertLessEqual(rational(result['cost_lower']), exact_cost)
                    self.assertGreaterEqual(rational(result['cost_upper']), exact_cost)
                    self.assertGreaterEqual(rational(result['marginal_residual_l1']), residual)
                    self.assertGreaterEqual(rational(result['feasibility_cost_budget']), repair)
                    self.assertGreaterEqual(rational(result['upper']), exact_cost+repair)

    def test_lp_dual_feasibility_and_directed_objective_are_exact(self):
        rng = np.random.default_rng(2026101803)
        for n, m, scale in ((2, 3, 1.), (5, 4, 1e12), (7, 6, 1e-12)):
            cost = rng.normal(size=(n, m))*scale
            a, b = rng.dirichlet(np.ones(n)), rng.dirichlet(np.ones(m))
            result = lp(cost, a, b, 0.)
            f, g = tuple(map(rational, result['dual_f'])), tuple(map(rational, result['dual_g']))
            for i in range(n):
                for j in range(m):
                    self.assertLessEqual(f[i]+g[j], rational(cost[i, j]))
            aa, bb = tuple(map(rational, a)), tuple(map(rational, b))
            exact_dual = (sum((x*y/sum(aa) for x, y in zip(aa, f)), Fraction())
                          +sum((x*y/sum(bb) for x, y in zip(bb, g)), Fraction()))
            self.assertLessEqual(rational(result['L']), max(exact_dual, min(map(rational, cost.flat))))


if __name__ == '__main__':
    unittest.main(verbosity=2)
