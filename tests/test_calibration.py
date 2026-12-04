"""Independent checks for the additive CIFAR radius; no OT solvers are run."""
import inspect
from decimal import Decimal, localcontext
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta, binom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.kl_radius_calibration import (
    calibrate_radius, estimate_kl_radius, noise_upper_table, radius_from_upper, sampling_threshold,
)


class CalibrationTests(unittest.TestCase):
    def test_tiny_failure_probability_has_a_finite_sampling_root(self):
        delta = 1e-310
        threshold = sampling_threshold(5, delta)
        self.assertTrue(np.isfinite(threshold))
        self.assertGreater(threshold, 4.)
        self.assertAlmostEqual(threshold-4-4*np.log(threshold/4)+np.log(delta),
                               0., delta=1e-11)

    def test_tiny_clean_mass_keeps_log_radius_finite(self):
        eta = np.array([0., .1, 1.])
        for ell in (1e-310, np.nextafter(0., 1.)):
            with self.subTest(ell=ell):
                result = radius_from_upper(k=5, n=100, ell=ell,
                                           delta_sampling=.025, eta_upper=eta)
                with localcontext() as context:
                    context.prec = 80
                    floor = Decimal.from_float(float(ell))
                    expected = []
                    for value in eta:
                        probability = Decimal.from_float(float(value))
                        ratio = 1-probability+probability/4*(1/floor-1)
                        expected.append(float(ratio.ln()))
                np.testing.assert_allclose(result["rho_eta"], expected, rtol=0, atol=2e-13)
                self.assertTrue(np.isfinite(result["rho_kl"]).all())
                np.testing.assert_allclose(result["rho_kl"],
                    np.minimum(result["rho_s"]+np.asarray(expected), -np.log(ell)), rtol=0, atol=2e-13)
                self.assertEqual(result["r_plus"][0], 1.)

    def test_simple_count_interface_matches_sampling_formula(self):
        counts = np.array([20, 15, 0, 40, 25])
        threshold = brentq(lambda x: x-4-4*np.log(x/4)-np.log(20), 4., 100.)
        self.assertAlmostEqual(estimate_kl_radius(counts), threshold/counts.sum(), places=14)
        # Permutations and empirical imbalance leave this sampling bound unchanged.
        self.assertEqual(estimate_kl_radius(counts[::-1]), estimate_kl_radius(counts))
        self.assertLess(estimate_kl_radius(2*counts), estimate_kl_radius(counts))

    def test_simple_calibrated_interface_matches_existing_additive_radius(self):
        counts = np.array([20, 15, 0, 40, 25])
        for errors in (0, 20, 50, 100, 500):
            expected = calibrate_radius(k=5, n=100, m=500, errors=errors, ell=.02)
            radius = estimate_kl_radius(counts, errors=errors, calibration_size=500,
                                        min_mass=.02)
            self.assertAlmostEqual(radius, expected["rho_kl"], places=14)

    def test_simple_interface_rejects_invalid_counts_and_partial_calibration(self):
        for counts in ([], [0, 0], [1, -1], [1, np.nan], [1., .5]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                estimate_kl_radius(counts)
        counts = [25, 75]
        for args in (dict(errors=1), dict(calibration_size=500), dict(min_mass=.02),
                     dict(errors=1, calibration_size=500),
                     dict(errors=1, min_mass=.02), dict(calibration_size=500, min_mass=.02)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                estimate_kl_radius(counts, **args)

    def test_independent_additive_formula(self):
        errors = np.array([0, 20, 50, 100, 500])
        result = calibrate_radius(k=5, n=100, m=500, errors=errors, ell=.02)
        # Independently solve the displayed scalar equation with a fixed bracket.
        t = brentq(lambda x: x-4-4*np.log(x/4)-np.log(40), 4., 100.)
        upper = np.r_[beta.ppf(.975, errors[:-1]+1, 500-errors[:-1]), 1.]
        expected_noise = np.log(1-upper+upper/4*(50-1))
        expected_joint = t/100+expected_noise
        np.testing.assert_allclose(result["eta_upper"], upper, rtol=0, atol=1e-15)
        np.testing.assert_allclose(result["rho_s"], t/100, rtol=0, atol=1e-14)
        np.testing.assert_allclose(result["rho_eta"], expected_noise, rtol=0, atol=1e-15)
        np.testing.assert_allclose(result["rho_joint"], expected_joint, rtol=0, atol=1e-14)
        np.testing.assert_allclose(result["rho_kl"], np.minimum(expected_joint, np.log(50)), atol=1e-14)
        np.testing.assert_array_equal(result["eta_hat"], errors/500)
        self.assertEqual(result["delta_s"], .025)
        self.assertEqual(result["delta_eta"], .025)
        self.assertEqual(result["delta_sampling"], result["delta_s"])
        self.assertEqual(result["delta_noise"], result["delta_eta"])
        for old in ("r_minus", "R", "kappa", "interaction_component", "pointwise_bound"):
            self.assertNotIn(old, result)

    def test_one_sided_cp_boundaries_and_coverage(self):
        m, delta = 500, .025
        upper = noise_upper_table(m, delta)
        self.assertAlmostEqual(upper[0], 1-delta**(1/m), places=14)
        self.assertGreater(upper[0], 0.)
        self.assertEqual(upper[-1], 1.)
        self.assertFalse(upper.flags.writeable)
        self.assertTrue(np.all(upper >= np.arange(m+1)/m))
        self.assertTrue(np.all(np.diff(upper) >= 0))
        self.assertTrue(np.all((upper >= 0) & (upper <= 1)))
        for eta in (0., .001, .05, .1, .2, .8, 1.):
            coverage = np.sum(binom.pmf(np.arange(m+1), m, eta)[eta <= upper])
            self.assertGreaterEqual(coverage, 1-delta-1e-12)

    def test_monotonicity_and_strict_cap(self):
        noise_grid = np.linspace(0., 1., 101)
        radii = []
        for n in (1, 50, 100, 200, 500, 1000):
            result = radius_from_upper(k=5, n=n, ell=.02,
                                       delta_sampling=.025, eta_upper=noise_grid)
            self.assertTrue(np.all(np.diff(result["rho_eta"]) >= 0))
            self.assertTrue(np.all(result["rho_eta"] >= 0))
            self.assertTrue(np.all(result["rho_kl"] <= np.log(50)))
            radii.append(result["rho_s"])
            np.testing.assert_array_equal(result["rho_kl"],
                np.minimum(result["rho_s"]+result["rho_eta"], np.log(50)))
            if n == 1:
                np.testing.assert_array_equal(result["rho_kl"], np.full(101, np.log(50)))
                np.testing.assert_array_equal(result["tightening_branch"], np.ones(101, dtype=int))
        self.assertTrue(np.all(np.diff(radii) < 0))

    def test_uniform_floor_and_valid_k_boundaries(self):
        for k in (2, 3, 5, 40):
            for eta_upper in (0., .5, 1.):
                result = radius_from_upper(k=k, n=100, ell=1/k,
                                           delta_sampling=.025, eta_upper=eta_upper)
                self.assertEqual(result["r_plus"], 1.)
                self.assertEqual(result["rho_eta"], 0.)
                self.assertGreater(sampling_threshold(k, .025), k-1)

    def test_invalid_inputs_and_no_true_eta_argument(self):
        base = dict(k=5, n=100, m=500, errors=10, ell=.02)
        cases = [dict(k=v) for v in (0, 1, 2.5, np.nan, np.inf)]
        cases += [dict(n=v) for v in (0, -1, 1.5, np.inf)]
        cases += [dict(m=v) for v in (0, -1, 1.5, np.nan)]
        cases += [dict(ell=v) for v in (0., -.1, .2001, np.nan)]
        cases += [dict(errors=v) for v in (-1, 501, .5, np.nan, np.inf)]
        cases += [dict(delta=v) for v in (0., 1., np.nan)]
        for changed in cases:
            with self.subTest(**changed), self.assertRaises(ValueError):
                calibrate_radius(**(base | changed))
        parameters = inspect.signature(calibrate_radius).parameters
        self.assertNotIn("eta", parameters)
        self.assertNotIn("eta_hat", parameters)
        self.assertNotIn("true_eta", parameters)
        with self.assertRaises(TypeError):
            calibrate_radius(**base, eta=.1)


if __name__ == "__main__":
    unittest.main()
