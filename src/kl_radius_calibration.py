"""Additive sampling + calibrated label-noise radius.

The API receives paired-sample mismatch counts, never the true corruption
rate, a clean target distribution, or test performance.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta


def estimate_kl_radius(counts, delta=.05, *, errors=None, calibration_size=None, min_mass=None):
    """Estimate a KL budget from class counts and optional paired-noise calibration.

    Without noise calibration the radius is t(K, delta)/N. With calibration,
    errors is the mismatch count in calibration_size independent pairs and
    min_mass is a prespecified lower bound on the clean class probabilities.
    The noisy case uses the paper's additive sampling-plus-noise radius
    (Proposition 2), with delta split equally between the two allowances.
    """
    counts = np.asarray(counts)
    if (counts.ndim != 1 or counts.size < 2 or not np.isfinite(counts).all()
            or np.any(counts < 0) or np.any(counts != np.floor(counts)) or counts.sum() <= 0):
        raise ValueError("counts must contain nonnegative integer class counts with positive total")
    # With no audit information, use only the multinomial sampling allowance.
    if errors is None and calibration_size is None and min_mass is None:
        return sampling_threshold(counts.size, delta)/float(counts.sum())
    if errors is None or calibration_size is None or min_mass is None or np.ndim(errors) != 0:
        raise ValueError("Provide errors, calibration_size and min_mass together")
    calibration = calibrate_radius(
        k=counts.size, n=int(counts.sum()), m=calibration_size,
        errors=errors, ell=min_mass, delta=delta,
    )
    return float(calibration["rho_kl"])


@lru_cache(None)
def sampling_threshold(k, delta_sampling):
    """Solve equation (5): t-d-d*log(t/d)=log(1/delta), with d=K-1."""
    if not np.isfinite(k) or int(k) != k or k < 2 or not 0 < delta_sampling < 1:
        raise ValueError("Require K >= 2 and a failure probability in (0, 1)")
    degrees_of_freedom = k-1

    def equation(t):
        d = degrees_of_freedom
        return t-d-d*np.log(t/d)+np.log(delta_sampling)

    # Double the upper endpoint until the increasing branch contains the root.
    upper = 2*degrees_of_freedom
    while equation(upper) < 0:
        upper *= 2
    root = brentq(equation, degrees_of_freedom, upper, xtol=1e-12)
    return float(np.nextafter(root, np.inf))


@lru_cache(None)
def noise_upper_table(m, delta_noise):
    """One-sided Clopper--Pearson upper endpoint with confidence 1-delta_noise."""
    if not np.isfinite(m) or int(m) != m or m < 1 or not 0 < delta_noise < 1:
        raise ValueError("Require m >= 1 and a failure probability in (0, 1)")
    errors = np.arange(int(m))
    upper = np.r_[beta.ppf(1-delta_noise, errors+1, m-errors), 1.]
    upper.setflags(write=False)
    return upper


def radius_from_upper(*, k, n, ell, delta_sampling, eta_upper):
    """Return min(t_s/N + log(r_plus), log(1/ell)) from a noise upper bound."""
    threshold = sampling_threshold(k, delta_sampling)
    if (not np.isfinite(n) or int(n) != n or n <= 0
            or not np.isfinite(ell) or not 0 < ell <= 1/k):
        raise ValueError("Require N > 0 and a prespecified lower mass 0 < ell <= 1/K")
    eta_upper = np.asarray(eta_upper, dtype=float)
    if not np.isfinite(eta_upper).all() or np.any((eta_upper < 0) | (eta_upper > 1)):
        raise ValueError("eta_U must be in [0, 1]")
    sampling = threshold/n
    with np.errstate(over="ignore", invalid="ignore"):
        plus = 1-eta_upper + eta_upper/(k-1)*(1/ell-1)
    # At ell=1/K, r_plus is exactly one. Clamp only floating-point undershoot.
    plus = np.ones_like(plus) if ell == 1/k else np.maximum(plus, 1.)
    noise = np.log(plus)
    if not np.isfinite(noise).all():
        # The log allowance stays finite even when its ratio overflows.
        with np.errstate(divide="ignore", over="ignore"):
            noise = np.logaddexp(np.log1p(-eta_upper),
                np.log(eta_upper)-np.log(k-1)+np.log1p(-ell)-np.log(ell))
            plus = np.exp(noise)
    joint = sampling+noise
    universal = -np.log(ell)
    radius = np.minimum(joint, universal)
    branch = np.asarray(joint > universal, dtype=int)
    return {
        "eta_upper": eta_upper, "sampling_component": sampling,
        "noise_component": noise, "rho_s": sampling, "rho_eta": noise,
        "r_plus": plus, "rho_joint": joint, "universal_bound": universal,
        "rho_kl": radius, "tightening_branch": branch,
    }


def calibrate_radius(*, k, n, m, errors, ell, delta=.05):
    """Use sample sizes, an independent audit's error count, and fixed assumptions."""
    errors = np.asarray(errors)
    if (not 0 < delta < 1 or not np.isfinite(errors).all()
            or np.any(errors != np.floor(errors)) or np.any((errors < 0) | (errors > m))):
        raise ValueError("Invalid error count or failure probability delta")
    delta_sampling = delta_noise = delta/2
    upper = noise_upper_table(m, delta_noise)[errors.astype(int)]
    result = radius_from_upper(k=k, n=n, ell=ell, delta_sampling=delta_sampling, eta_upper=upper)
    result["eta_hat"] = errors/m
    result["delta_sampling"] = delta_sampling
    result["delta_noise"] = delta_noise
    result["delta_s"] = delta_sampling
    result["delta_eta"] = delta_noise
    return result
