"""Public certificate API checks against an analytic two-point problem."""
from pathlib import Path
from decimal import Decimal, localcontext
from fractions import Fraction
import sys
import unittest

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.kl_radius_calibration import estimate_kl_radius
from src.lv_certificates import augmented_cost, lv_balls, lv_certificate, solve_lv
from src.kl_constrained_ot import (build_two_sided_reference,
                                   solve_two_sided_reference)
from src.balanced_ot import collapse_augmented, kl


class CertificateTests(unittest.TestCase):
    def setUp(self):
        self.cost = np.array([[0., 1.], [1., 0.]])
        self.a, self.b = np.array([.75, .25]), np.array([.25, .75])
        self.rho = .02
        self.q = brentq(lambda q: .25*np.log(.25/q)+.75*np.log(.75/(1-q))-self.rho,
                         .25, .75)

    def test_lp_and_two_sided_reference_contain_analytic_values(self):
        exact = solve_two_sided_reference(build_two_sided_reference(self.cost, self.a, self.b), self.rho, self.rho)
        self.assertTrue(exact["exact_certified"], exact)
        two_value = 1.-2*self.q
        self.assertLessEqual(exact["exact_lower"], two_value+2e-8)
        self.assertGreaterEqual(exact["exact_upper"], two_value-2e-8)
        for source_rho, value in ((0., .75-self.q), (self.rho, two_value)):
            result = lv_certificate(self.cost, self.a, self.b, source_rho, self.rho)
            self.assertLessEqual(result["L"], value+2e-9)
            self.assertGreaterEqual(result["U"], value-2e-9)
            plan = result["inner"]["plan"]
            self.assertLessEqual(kl(self.a, plan.sum(1)), source_rho+1e-10)
            self.assertLessEqual(kl(self.b, plan.sum(0)), self.rho+1e-10)
            if source_rho:
                # Compute the two hybrid endpoints explicitly. This keeps the
                # width decomposition outside the method's four-step API.
                si, so = lv_balls(self.a, source_rho)
                ti, to = lv_balls(self.b, self.rho)
                augmented = augmented_cost(self.cost)
                io = solve_lv(augmented, si, to)["value"]
                oi = solve_lv(augmented, so, ti)["value"]
                vo, vi = result["outer"]["value"], result["inner"]["value"]
                source_width = ((io-vo)+(vi-oi))/2
                target_width = ((oi-vo)+(vi-io))/2
                self.assertGreaterEqual(source_width, -2e-9)
                self.assertGreaterEqual(target_width, -2e-9)
                self.assertAlmostEqual(source_width+target_width, result["U"]-result["L"],
                                       delta=3e-9)

    def test_finite_sinkhorn_certificate_encloses_lp_interval(self):
        for source_rho in (0., self.rho):
            lp = lv_certificate(self.cost, self.a, self.b, source_rho, self.rho)
            sh = lv_certificate(self.cost, self.a, self.b, source_rho, self.rho,
                                method="sinkhorn", tau=.05, max_iter=1)
            self.assertLessEqual(sh["L"], lp["L"]+1e-9)
            self.assertGreaterEqual(sh["U"], lp["U"]-1e-9)
            plan = sh["inner"]["plan"]
            self.assertLessEqual(kl(self.a, plan.sum(1)), source_rho+1e-10)
            self.assertLessEqual(kl(self.b, plan.sum(0)), self.rho+1e-10)
            self.assertLessEqual(sh["inner"]["diagnostics"]["reconstruction_residual"], 1e-10)

    def test_small_radius_keeps_a_checked_reference_interval(self):
        # Regress the tiny-budget case where mixing with a costly product plan
        # widened the interval beyond CHECK. A balanced OT anchor stays tight.
        for family, k in ((0, 5), (1, 10)):
            rng_x, rng_y = [np.random.default_rng(np.random.SeedSequence(
                [20261001, family, 2, side])) for side in (0, 1)]
            if family == 0:
                x = rng_x.normal(size=(40, 2))[:k]
                y = rng_y.normal(size=(40, 2))[:k]+2.
            else:
                centers = np.array([[-1.5, -.6], [1.3, -.5], [0., 1.5]])
                theta = np.deg2rad(20.)
                rotation = np.array([[np.cos(theta), -np.sin(theta)],
                                     [np.sin(theta), np.cos(theta)]])
                x = (centers[rng_x.integers(3, size=40)]+rng_x.normal(scale=.65, size=(40, 2)))[:k]
                y = ((centers@rotation.T+[.8, .6])[rng_y.integers(3, size=40)]
                     +rng_y.normal(scale=.65, size=(40, 2)))[:k]
            cost = ((x[:, None]-y[None, :])**2).sum(2)
            cost /= cost.max()
            nominal = np.full(k, 1./k)
            with self.subTest(family=family, k=k):
                exact = solve_two_sided_reference(build_two_sided_reference(cost, nominal, nominal), 1e-5, 1e-5)
                self.assertTrue(exact["exact_certified"], exact)
                self.assertLessEqual(exact["exact_gap"], 2e-7)
                bounds = lv_certificate(cost, nominal, nominal, 1e-5, 1e-5)
                self.assertLessEqual(bounds["L"], exact["exact_lower"])
                self.assertGreaterEqual(bounds["U"], exact["exact_upper"])

    def test_endpoint_with_zero_trusted_mass_is_whole_simplex(self):
        cost = np.array([[.4, .9], [.8, .2]])
        zeros = np.zeros(2)
        ball = dict(center=np.full(2, .5), radius=1., lower=zeros)
        result = solve_lv(augmented_cost(cost), ball, ball)
        self.assertAlmostEqual(result["lower"], .2, delta=2e-9)
        self.assertAlmostEqual(result["upper"], .2, delta=2e-9)
        self.assertAlmostEqual(result["plan"].sum(), 1.)
        self.assertAlmostEqual(result["plan"][-1, -1], 1.)
        # Free-node mass is realized on the cheapest original arc.
        plan = collapse_augmented(result["plan"], cost)
        self.assertAlmostEqual(plan[1, 1], 1.)
        self.assertAlmostEqual(float(np.sum(cost*plan)), result["value"], places=12)

    def test_four_steps_equal_convenience_certificate(self):
        counts = np.array([25, 75])
        rho = estimate_kl_radius(counts)
        fixed = lv_balls(self.a, 0.)[1]
        inner, outer = lv_balls(counts/counts.sum(), rho)
        cost = augmented_cost(self.cost)
        lower = solve_lv(cost, fixed, outer)
        upper = solve_lv(cost, fixed, inner)
        result = lv_certificate(self.cost, self.a, self.b, rho_target=rho)
        self.assertAlmostEqual(lower["lower"], result["L"], places=12)
        self.assertAlmostEqual(upper["upper"], result["U"], places=12)
        for endpoint, ball in ((lower, outer), (upper, inner)):
            expected = np.r_[ball["lower"], 1.-ball["lower"].sum()]
            np.testing.assert_allclose(endpoint["plan"].sum(0), expected, atol=1e-11)
            self.assertAlmostEqual(float(np.sum(cost*endpoint["plan"])), endpoint["value"], places=12)

    def test_underflow_keeps_the_inner_endpoint_kl_feasible(self):
        cost = np.array([[.4, .9], [.8, .2]])
        nominal = np.array([.5, .5])
        result = lv_certificate(cost, nominal, nominal, 1000., 1000.)
        self.assertAlmostEqual(result["L"], .2, delta=2e-9)
        self.assertAlmostEqual(result["outer"]["plan"][1, 1], 1.)
        plan = result["inner"]["plan"]
        self.assertTrue(np.isfinite(kl(nominal, plan.sum(1))))
        self.assertTrue(np.isfinite(kl(nominal, plan.sum(0))))
        self.assertLessEqual(kl(nominal, plan.sum(1)), 1000.)
        self.assertLessEqual(kl(nominal, plan.sum(0)), 1000.)
        self.assertGreaterEqual(result["U"], .2)
        with localcontext() as context:
            context.prec = 80
            plan_cost = sum((Decimal.from_float(float(c))*Decimal.from_float(float(p))
                             for c, p in zip(cost.flat, plan.flat)), Decimal(0))
            self.assertGreaterEqual(Decimal.from_float(result["U"]), plan_cost)
        self.assertLess(result["U"]-float(plan_cost), 1e-8)

    def test_exact_normalization_handles_float_weights_above_unit_mass(self):
        source = np.full(40, 1/40)
        target = np.array([.625, .375])
        costs = np.arange(40, dtype=float)/40
        cost = np.repeat(costs[:, None], 2, axis=1)
        total = sum(map(Fraction.from_float, source), Fraction())
        exact = sum((Fraction.from_float(float(c))*Fraction.from_float(float(p))/total
                     for c, p in zip(costs, source)), Fraction())
        self.assertGreater(total, 1)
        for method in ("lp", "sinkhorn"):
            with self.subTest(method=method):
                result = lv_certificate(cost, source, target, method=method, tau=.1)
                self.assertLessEqual(Fraction.from_float(result["L"]), exact)
                self.assertGreaterEqual(Fraction.from_float(result["U"]), exact)

    def test_augmented_rounding_budget_preserves_exact_lv_endpoint_costs(self):
        source, target = np.array([.5, .5]), np.array([.1, .2, .7])
        costs = np.array([0., 1e12+3*np.spacing(1e12), .3])
        cost = np.repeat(costs[None, :], 2, axis=0)
        for method in ("lp", "sinkhorn"):
            with self.subTest(method=method):
                result = lv_certificate(cost, source, target, rho_target=.1,
                                        method=method, tau=1e10)
                for name, endpoint_key in (("outer", "L"), ("inner", "U")):
                    endpoint = result[name]
                    lower = endpoint["target_ball"]["_exact_lower"]
                    exact = sum((Fraction.from_float(float(c))*p
                                 for c, p in zip(costs, lower)), Fraction())
                    self.assertGreater(endpoint["diagnostics"]["augmented_marginal_error_budget"], 0.)
                    if name == "outer":
                        self.assertLessEqual(Fraction.from_float(result[endpoint_key]), exact)
                    else:
                        self.assertGreaterEqual(Fraction.from_float(result[endpoint_key]), exact)


if __name__ == "__main__":
    unittest.main(verbosity=2)
