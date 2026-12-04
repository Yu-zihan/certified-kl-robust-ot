"""Precise scalar bounds used by the LV construction.

Start with lv_certificates.py to understand the method. This file contains the
lower-level arithmetic needed to keep the inner set inside the KL ball and the
outer set outside it, even when floating-point numbers are very small.

A Decimal context chooses a precision and a rounding direction. We calculate
lower endpoints with ROUND_FLOOR and upper endpoints with ROUND_CEILING. Float
root estimates only propose brackets; Decimal sign checks accept or reject
them. The exact Fraction operations preserve the masses supplied by the caller.

These routines intentionally retain the paper implementation's arithmetic,
root tolerances, iteration limits, and per-function caches.
"""
import math
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from functools import lru_cache

import numpy as np


def _directed_float(value, upward):
    """Convert a Decimal bound to float without reversing its direction."""
    result = float(value)
    rounded = Decimal.from_float(result)
    if upward and rounded < value:
        result = float(np.nextafter(result, np.inf))
    elif not upward and rounded > value:
        result = float(np.nextafter(result, -np.inf))
    return result


def _fraction_float(value, upward):
    """Convert an exact rational bound to float in the requested direction."""
    result = float(value)
    numerator, denominator = result.as_integer_ratio()
    difference = numerator*value.denominator-value.numerator*denominator
    if upward and difference < 0:
        result = float(np.nextafter(result, np.inf))
    elif not upward and difference > 0:
        result = float(np.nextafter(result, -np.inf))
    return result


def _dyadic_numerators(values):
    """Represent binary64 values over one exact power-of-two denominator."""
    ratios = [float(value).as_integer_ratio() for value in values]
    denominator = max((q for _, q in ratios), default=1)
    return tuple(p*(denominator//q) for p, q in ratios), denominator


def _exponential_root_signs(weight_lo, weight_hi, complement_lo, complement_hi,
                            rho, nearest, down, up, retained_bounds=None):
    """Enclose a monotone transform with the same sign as the KL residual.

    For w+v=1 and v>0, the sign of
    w*x-v*log((1-w*exp(-x))/v)-rho equals the sign of
    v*exp((w*x-rho)/v)-(1-w*exp(-x)).  Only signs, never residual
    magnitudes or Newton derivatives, are used from this transform.
    """
    one, zero = Decimal(1), Decimal(0)

    def exp_interval(lo, hi):
        left = nearest.exp(lo)
        upper = nearest.next_plus(left)
        if lo != hi:
            delta = up.subtract(hi, lo)
            denominator = down.subtract(one, delta)
            # exp(delta) <= 1/(1-delta) avoids a second transcendental call.
            # Both delta and the positive denominator retain their directions.
            if zero <= delta < one and denominator > zero:
                upper = up.divide(upper, denominator)
            else:
                upper = nearest.next_plus(nearest.exp(hi))
        return max(zero, nearest.next_minus(left)), upper

    def signs(x):
        numerator_lo = down.subtract(down.multiply(weight_lo, x), rho)
        numerator_hi = up.subtract(up.multiply(weight_hi, x), rho)
        argument_lo = down.divide(numerator_lo,
            complement_hi if numerator_lo >= 0 else complement_lo)
        argument_hi = up.divide(numerator_hi,
            complement_lo if numerator_hi >= 0 else complement_hi)
        exponential_lo, exponential_hi = exp_interval(argument_lo, argument_hi)
        t_lo, t_hi = exp_interval(x.copy_negate(), x.copy_negate())
        if retained_bounds is not None and len(retained_bounds) < 2:
            retained_bounds[x] = t_lo, t_hi
        right_lo = down.subtract(one, up.multiply(weight_hi, t_hi))
        right_hi = up.subtract(one, down.multiply(weight_lo, t_lo))
        return (down.subtract(down.multiply(complement_lo, exponential_lo), right_hi),
                up.subtract(up.multiply(complement_hi, exponential_hi), right_lo))

    return signs


def _certified_float_bracket(rho, weight, lo, hi, tolerance, max_iter,
                             residual_bounds, upward):
    """Propose a root bracket cheaply, then certify it with Decimal intervals.

    Both root equations have the increasing form
    ``weight*x-(1-weight)*log1p(weight/(1-weight)*(1-exp(-x)))-rho``.
    Float arithmetic is only a proposal mechanism: no float residual may
    discard an endpoint of the authoritative Decimal bracket. Acceptance
    requires certified signs at *both* endpoints and the original tolerance.
    A failed proposal leaves the original Decimal iteration unchanged.
    """
    # Keep deliberately small iteration budgets on their original path.
    if max_iter < 16 or upward.subtract(hi, lo) <= tolerance:
        return None
    left, right, tol = float(lo), float(hi), float(tolerance)
    if (not all(math.isfinite(v) for v in (left, right, tol))
            or not 0 < weight < 1 or not left < right):
        return None
    x = left+(right-left)/2
    complement = 1-weight
    try:
        for _ in range(int(max_iter)):
            deficit = -math.expm1(-x)
            residual = (weight*x-complement*math.log1p(
                (weight/complement)*deficit)-rho)
            derivative = weight*deficit/(complement+weight*deficit)
            if not math.isfinite(residual) or not derivative > 0:
                return None
            if residual == 0:
                break
            if residual < 0:
                left = x
            else:
                right = x
            candidate = x-residual/derivative
            if not left < candidate < right:
                candidate = left+(right-left)/2
            if abs(candidate-x) <= max(tol/32, math.ulp(x)):
                x = candidate
                break
            x = candidate
        # Form this proposal in Decimal: binary64 endpoint spacing can exceed
        # the requested tolerance even when its root estimate is accurate.
        center = Decimal.from_float(x)
        padding = upward.divide(tolerance, Decimal(4))
        downward = upward.copy()
        downward.rounding = ROUND_FLOOR
        trial_lo = max(lo, downward.subtract(center, padding))
        trial_hi = min(hi, upward.add(center, padding))
        if (trial_lo >= trial_hi
                or upward.subtract(trial_hi, trial_lo) > tolerance):
            return None
        _, lower_hi = residual_bounds(trial_lo)
        upper_lo, _ = residual_bounds(trial_hi)
        if lower_hi <= 0 and upper_lo >= 0:
            return trial_lo, trial_hi
    except (ArithmeticError, ValueError):
        # Extreme scales and ambiguous signs use the established fallback.
        pass
    return None


@lru_cache(maxsize=4096)
def _lv_outer_bounds(rho, m, max_iter=50, tol=1e-12):
    """Return (radius upper bound, coordinate-mass lower bound).

    The mass bound is l_i of Proposition 8, equation (9). For 0 < m < 1,
    l_i solves d_Ber(m || l_i) = rho with l_i <= m, where m is one nominal
    coordinate. The coordinate's fixed-center radius is 1 - l_i/m for m > 0.

    Invert the Bernoulli reverse-KL equation from Appendix C in x=-log(t),
    where t is the retained ratio l_i/m. Decimal intervals determine bracket
    updates, and float Newton steps only propose trial points. Iteration limits
    or an ambiguous sign keep the current bracket and can reduce tightness.
    The enclosure refers to the exact values of the supplied float inputs.
    """
    rho, m = float(rho), float(m)
    if not np.isfinite(rho) or rho < 0:
        raise ValueError("rho must be finite and >= 0.")
    if not np.isfinite(m) or not 0 <= m <= 1:
        raise ValueError("m must lie in [0, 1].")
    if int(max_iter) != max_iter or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive.")
    if rho == 0:
        return 0., m
    if m == 0:
        return 1., 0.

    nearest = Context(prec=48)
    down, up = nearest.copy(), nearest.copy()
    down.rounding, up.rounding = ROUND_FLOOR, ROUND_CEILING
    r, mass = Decimal.from_float(rho), Decimal.from_float(m)
    one, two, zero = Decimal(1), Decimal(2), Decimal(0)

    def exp_bounds(x):
        # Decimal exp/ln are correctly rounded to nearest, irrespective of
        # context.rounding. Adjacent Decimal values therefore enclose them.
        value = nearest.exp(x)
        return max(zero, nearest.next_minus(value)), nearest.next_plus(value)

    def log_bounds(lo, hi):
        return (nearest.next_minus(nearest.ln(lo)),
                nearest.next_plus(nearest.ln(hi)))

    if m == 1:
        t_lower, _ = exp_bounds(r.copy_negate())
    else:
        complement_lo = down.subtract(one, mass)
        complement_hi = up.subtract(one, mass)
        complement_logs = None

        def residual_bounds(x):
            nonlocal complement_logs
            if complement_logs is None:
                complement_logs = log_bounds(complement_lo, complement_hi)
            log_lo, log_hi = complement_logs
            t_lo, t_hi = exp_bounds(x.copy_negate())
            denominator_lo = max(complement_lo,
                down.subtract(one, up.multiply(mass, t_hi)))
            denominator_hi = min(one,
                up.subtract(one, down.multiply(mass, t_lo)))
            den_log_lo, den_log_hi = log_bounds(denominator_lo, denominator_hi)
            difference_lo = down.subtract(log_lo, den_log_hi)
            difference_hi = min(zero, up.subtract(log_hi, den_log_lo))
            # The logarithmic difference is nonpositive for x >= 0.
            term_lo = down.multiply(complement_hi, difference_lo)
            term_hi = up.multiply(complement_lo, difference_hi)
            return (down.subtract(down.add(down.multiply(mass, x), term_lo), r),
                    up.subtract(up.add(up.multiply(mass, x), term_hi), r))

        # rho/m <= x* <= rho/m + 1, since -(1-m) log(1-m) <= m.
        lo = down.divide(r, mass)
        hi = up.add(up.divide(r, mass), one)
        x = nearest.divide(nearest.add(lo, hi), two)
        tolerance = Decimal.from_float(float(tol))
        retained_bounds = {}
        sign_bounds = _exponential_root_signs(mass, mass, complement_lo,
            complement_hi, r, nearest, down, up, retained_bounds)
        bracket = _certified_float_bracket(rho, m, lo, hi, tolerance,
                                           max_iter, sign_bounds, up)
        if bracket is not None:
            lo, hi = bracket
        for _ in range(int(max_iter)):
            if up.subtract(hi, lo) <= tolerance:
                break
            f_lo, f_hi = residual_bounds(x)
            if f_hi < 0:
                lo = x
            elif f_lo > 0:
                hi = x
            else:
                break  # No uncertain sign is used to discard a root interval.

            midpoint = nearest.divide(nearest.add(lo, hi), two)
            xf = float(x)
            if not np.isfinite(xf):
                x = midpoint
                continue
            derivative = m * (-np.expm1(-xf)) / (1 - m * np.exp(-xf))
            fx = float(nearest.divide(nearest.add(f_lo, f_hi), two))
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                candidate = xf - fx / derivative if derivative > 0 else np.nan
            trial = Decimal.from_float(candidate) if np.isfinite(candidate) else midpoint
            x = trial if lo < trial < hi else midpoint

        t_lower = (retained_bounds[hi][0] if bracket is not None else
                    exp_bounds(hi.copy_negate())[0])

    mass_lower = _directed_float(down.multiply(mass, t_lower), upward=False)
    # Pair the radius with the returned lower mass, including float rounding.
    radius_upper = _fraction_float(
        1 - Fraction.from_float(mass_lower)/Fraction.from_float(m), upward=True)
    return radius_upper, mass_lower


def _coordinate_lower(p, rho):
    """Return safe lower endpoints of the Bernoulli reverse-KL minima."""
    if rho == 0:
        return p.copy()
    return np.array([_lv_outer_bounds(float(rho), float(mass))[1] for mass in p])


@lru_cache(maxsize=4096)
def _lv_inner_bounds(rho, m, max_iter=80, tol=1e-14):
    """Return an inward sharp radius and an upward retained-mass scale.

    This is epsilon_in of Proposition 5 (H_m(epsilon) = rho, with m the
    smallest nominal mass); the scale is the retained fraction 1-epsilon_in.

    For positive minimum nominal mass m, invert H_m(epsilon)=rho in
    x=-log(1-epsilon). Decimal intervals guard root signs, and the lower
    x endpoint gives an upward scale. For m=0 use the limiting H_0=x.
    The retained masses, rather than radius subtraction, remain authoritative
    when the sharp radius is too close to one for float64 subtraction.
    """
    rho, m = float(rho), float(m)
    if not np.isfinite(rho) or rho < 0:
        raise ValueError("rho must be finite and >= 0.")
    if not np.isfinite(m) or not 0 <= m <= 1:
        raise ValueError("m must lie in [0, 1].")
    if int(max_iter) != max_iter or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive.")
    if rho == 0 or m == 1:
        return 0., 1.

    nearest = Context(prec=64)
    down, up = nearest.copy(), nearest.copy()
    down.rounding, up.rounding = ROUND_FLOOR, ROUND_CEILING
    r, mass = Decimal.from_float(rho), Decimal.from_float(m)
    one, two, zero = Decimal(1), Decimal(2), Decimal(0)

    def exp_bounds(x):
        value = nearest.exp(x)
        return max(zero, nearest.next_minus(value)), nearest.next_plus(value)

    if m == 0:
        lo = r
        retained_bounds = {}
        bracket = None
    else:
        complement_lo = down.subtract(one, mass)
        complement_hi = up.subtract(one, mass)
        log_mass = nearest.ln(mass)
        log_mass_lo = nearest.next_minus(log_mass)
        log_mass_hi = nearest.next_plus(log_mass)

        def residual_bounds(x):
            t_lo, t_hi = exp_bounds(x.copy_negate())
            q_lo = max(mass, down.subtract(one, up.multiply(complement_hi, t_hi)))
            q_hi = min(one, up.subtract(one, down.multiply(complement_lo, t_lo)))
            log_q_lo = nearest.next_minus(nearest.ln(q_lo))
            log_q_hi = nearest.next_plus(nearest.ln(q_hi))
            difference_lo = down.subtract(log_mass_lo, log_q_hi)
            difference_hi = min(zero, up.subtract(log_mass_hi, log_q_lo))
            return (
                down.subtract(down.add(down.multiply(complement_lo, x),
                                       down.multiply(mass, difference_lo)), r),
                up.subtract(up.add(up.multiply(complement_hi, x),
                                   up.multiply(mass, difference_hi)), r),
            )

        # H_m(x)=(1-m)x+m log(m)-m log(1-(1-m)exp(-x)).
        lo = down.divide(r, complement_hi)
        hi = up.divide(up.subtract(r, down.multiply(mass, log_mass_lo)), complement_lo)
        x = nearest.divide(nearest.add(lo, hi), two)
        tolerance = Decimal.from_float(float(tol))
        retained_bounds = {}
        sign_bounds = _exponential_root_signs(complement_lo, complement_hi,
            mass, mass, r, nearest, down, up, retained_bounds)
        bracket = _certified_float_bracket(rho, 1-m, lo, hi, tolerance,
                                           max_iter, sign_bounds, up)
        if bracket is not None:
            lo, hi = bracket
        for _ in range(int(max_iter)):
            if up.subtract(hi, lo) <= tolerance:
                break
            f_lo, f_hi = residual_bounds(x)
            if f_hi < 0:
                lo = x
            elif f_lo > 0:
                hi = x
            else:
                break
            midpoint = nearest.divide(nearest.add(lo, hi), two)
            xf = float(x)
            if not np.isfinite(xf):
                x = midpoint
                continue
            deficit = -np.expm1(-xf)
            derivative = (1-m) * deficit / (m + (1-m)*deficit)
            fx = float(nearest.divide(nearest.add(f_lo, f_hi), two))
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                candidate = xf - fx / derivative if derivative > 0 else np.nan
            trial = Decimal.from_float(candidate) if np.isfinite(candidate) else midpoint
            x = trial if lo < trial < hi else midpoint

    scale_hi = (retained_bounds[lo][1] if bracket is not None else
                exp_bounds(lo.copy_negate())[1])
    scale_upper = min(1., _directed_float(min(one, scale_hi), upward=True))
    # Use this same rounded endpoint for both outputs; scale_upper=1 gives 0.
    radius_lower = _fraction_float(1 - Fraction.from_float(scale_upper), upward=False)
    return max(0., radius_lower), scale_upper
