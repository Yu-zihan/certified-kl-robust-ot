"""Shared balanced-OT backend for the paper's LV functions.

LP endpoints use corrected dual potentials and residual-budgeted transport plans.
LP and Sinkhorn plans share the same marginal rounding routine.
"""
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from math import isfinite, isinf, nextafter
import os

# This release uses NumPy; prevent POT from loading optional ML backends.
for backend in ("PYTORCH", "JAX", "CUPY", "TENSORFLOW"):
    os.environ.setdefault(f"POT_BACKEND_DISABLE_{backend}", "1")

import numpy as np
import ot
from scipy.special import rel_entr


def pad(C):
    """Legacy scale margin; endpoint evaluation also budgets actual residuals."""
    return 2e-10 * max(1., float(np.max(np.abs(C))))


def _decimal_contexts():
    # Float inputs are converted exactly; each subsequent operation is enclosed.
    return (Context(prec=80, rounding=ROUND_FLOOR),
            Context(prec=80, rounding=ROUND_CEILING))


def _outward_float(value, upward):
    """Convert a Decimal enclosure endpoint without reversing its direction."""
    result = float(value)
    if value.is_finite() and isinf(result):
        if result > 0 and not upward:
            return float(np.finfo(float).max)
        if result < 0 and upward:
            return -float(np.finfo(float).max)
    if isfinite(result):
        rounded = Decimal.from_float(result)
        if (upward and rounded < value) or (not upward and rounded > value):
            result = nextafter(result, np.inf if upward else -np.inf)
    return result


def _probability_intervals(weights, down, up):
    """Enclose the exactly normalized distribution proportional to float weights.

    Near-unit floating inputs need not sum to exactly one as real numbers.
    Certificates use this precise normalization, rather than assuming a floating
    reduction is exactly one.
    """
    weights = np.asarray(weights, float)
    if (weights.ndim != 1 or not np.isfinite(weights).all()
            or np.any(weights < 0) or abs(float(weights.sum()) - 1.) > 1e-10):
        raise ValueError("Require finite nonnegative unit-mass marginals")
    # Every finite binary64 weight is an integer divided by a power of two.
    # Accumulate that common-denominator representation exactly.  This avoids
    # repeated Fraction gcd/reduction work without replacing normalization by a
    # floating sum.  Unreduced integer ratios give the same directed divisions.
    ratios = []
    denominator = 1
    for weight in weights:
        numerator, divisor = float(weight).as_integer_ratio()
        ratios.append((numerator, divisor))
        denominator = max(denominator, divisor)
    numerators = []
    for numerator, divisor in ratios:
        numerators.append(numerator * (denominator // divisor))
    total = sum(numerators)
    if total <= 0:
        raise ValueError("Require positive marginal mass")
    total_d = Decimal(total)
    # Repeated masses are common (uniform marginals, duplicate histogram bins).
    # Reuse only within this call, after exact integer normalization.
    unique = {}
    for numerator in numerators:
        if numerator not in unique:
            value = Decimal(numerator)
            unique[numerator] = (down.divide(value, total_d),
                                 up.divide(value, total_d))
    intervals = []
    for numerator in numerators:
        intervals.append(unique[numerator])
    return intervals


def _weighted_sum_bounds(intervals, values, down, up):
    lower = upper = Decimal(0)
    for (lo, hi), value in zip(intervals, values):
        value = Decimal.from_float(float(value))
        left, right = (lo, hi) if value >= 0 else (hi, lo)
        lower = down.add(lower, down.multiply(left, value))
        upper = up.add(upper, up.multiply(right, value))
    return lower, upper


def _weighted_sum_lower(intervals, values, down):
    """Evaluate only the downward endpoint needed by LP/Sinkhorn duals."""
    lower = Decimal(0)
    for (lo, hi), value in zip(intervals, values):
        value = Decimal.from_float(float(value))
        lower = down.add(lower, down.multiply(lo if value >= 0 else hi, value))
    return lower


def plan_cost_certificate(C, plan, a, b, padding=0.):
    """Enclose a feasible plan's cost, including residual feasibility repair.

    The stored nonnegative float plan need only be approximately feasible. The
    standard row/column scaling and residual-fill lemma gives an exact feasible
    plan within 2*(row L1 residual + column L1 residual). Directed Decimal sums
    bound those residuals and the objective; this is separate from any user
    supplied padding. Marginals mean the exact normalized float inputs.
    """
    C, plan = np.asarray(C, float), np.asarray(plan, float)
    if (C.shape != plan.shape or C.shape != (len(a), len(b)) or not np.isfinite(C).all()
            or not np.isfinite(plan).all() or np.any(plan < 0)
            or not np.isfinite(padding) or padding < 0):
        raise ValueError("Invalid plan, cost, or endpoint padding")
    down, up = _decimal_contexts()
    ai = _probability_intervals(a, down, up)
    bi = _probability_intervals(b, down, up)
    return _plan_cost_certificate(C, plan, ai, bi, padding, down, up)


def _plan_cost_certificate(C, plan, ai, bi, padding, down, up):
    """Internal evaluator for already validated arrays and marginal intervals.

    LP and Sinkhorn can reuse the exact same marginal intervals for their dual
    and primal endpoints.  The public entry point always validates its inputs.
    """
    sums_lo, sums_hi, cost_lo, cost_hi = _dyadic_plan_sums(C, plan, down, up)
    residual = Decimal(0)
    for lo, hi, (target_lo, target_hi) in zip(sums_lo, sums_hi, ai + bi):
        left, right = down.subtract(lo, target_hi), up.subtract(hi, target_lo)
        residual = up.add(residual, max(left.copy_abs(), right.copy_abs()))
    max_cost = Decimal.from_float(float(np.max(np.abs(C))))
    repair = up.multiply(up.multiply(Decimal(2), residual), max_cost)
    value = float(np.sum(C * plan))
    if not np.isfinite(value):
        raise RuntimeError("Nonfinite transport objective")
    nominal = Decimal.from_float(value)
    upper = max(up.add(nominal, Decimal.from_float(float(padding))),
                up.add(cost_hi, repair))
    return dict(
        value=value,
        upper=_outward_float(upper, True),
        cost_lower=_outward_float(cost_lo, False),
        cost_upper=_outward_float(cost_hi, True),
        marginal_residual_l1=_outward_float(residual, True),
        feasibility_cost_budget=_outward_float(repair, True),
        objective_error_budget=_outward_float(max(Decimal(0), up.subtract(upper, nominal)), True),
        marginal_interpretation="exactly_normalized_float_weights",
    )


def _dyadic_plan_sums(C, plan, down, up):
    """Enclose exact row sums, column sums, and the binary64 product sum.

    Binary64 masses and costs are integer multiples of powers of two. Common
    denominators permit exact Python-integer additions/products, followed by
    directed divisions only at the final endpoints. Signed costs, subnormals,
    and cancellation therefore retain the same rigorous enclosure as Decimal
    evaluation, without repeated rounding work on every arc.
    """
    # Zero arcs contribute exactly zero to every sum.  Network-simplex plans
    # are sparse, so visiting only nonzero arcs removes most Decimal work.
    rows, cols = np.nonzero(plan)
    entries = []
    mass_denominator = 1
    cost_denominator = 1
    for i, j in zip(rows, cols):
        mass_ratio = float(plan[i, j]).as_integer_ratio()
        cost_ratio = float(C[i, j]).as_integer_ratio()
        entries.append((i, j, mass_ratio, cost_ratio))
        mass_denominator = max(mass_denominator, mass_ratio[1])
        cost_denominator = max(cost_denominator, cost_ratio[1])
    row_numerators, col_numerators = [0] * plan.shape[0], [0] * plan.shape[1]
    cost_numerator = 0
    for i, j, (p, pd), (c, cd) in entries:
        mass = p * (mass_denominator // pd)
        row_numerators[i] += mass
        col_numerators[j] += mass
        cost_numerator += mass * c * (cost_denominator // cd)
    denominator = Decimal(mass_denominator)
    numerators = []
    for value in row_numerators + col_numerators:
        numerators.append(Decimal(value))
    sums_lo = []
    for value in numerators:
        sums_lo.append(down.divide(value, denominator))
    sums_hi = []
    for value in numerators:
        sums_hi.append(up.divide(value, denominator))
    objective_denominator = Decimal(mass_denominator * cost_denominator)
    objective_numerator = Decimal(cost_numerator)
    return (sums_lo, sums_hi,
            down.divide(objective_numerator, objective_denominator),
            up.divide(objective_numerator, objective_denominator))


def _correct_dual_potentials(C, f, g, down, up):
    """Correct every LP dual inequality using directed binary64 enclosures.

    A nextafter step toward +infinity encloses an IEEE-754 rounded addition or
    subtraction, including subnormal results.  Consequently each row maximum
    bounds its exact violation, and a downward corrected potential is feasible
    for all columns.  Exceptional overflow uses the directed Decimal path.
    This changes evaluation arithmetic only, not the dual or a tolerance.
    """
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        sums = np.nextafter(f[:, None] + g[None, :], np.inf)
        violations = np.nextafter(sums - C, np.inf)
        shift = np.maximum(0., np.max(violations, axis=1))
        corrected = np.nextafter(f - shift, -np.inf)
    if np.isfinite(violations).all() and np.isfinite(corrected).all():
        return corrected
    # Costs or potentials near the binary64 range can overflow intermediates.
    # Retain the original arbitrary-exponent directed arithmetic in that case.
    corrected = f.copy()
    for i in range(len(f)):
        fi = Decimal.from_float(float(f[i]))
        violation = Decimal(0)
        for j in range(len(g)):
            violation = max(violation, up.subtract(
                up.add(fi, Decimal.from_float(float(g[j]))),
                Decimal.from_float(float(C[i, j]))))
        corrected[i] = _outward_float(down.subtract(fi, violation), False)
    return corrected


def kl(a, p):
    """Reference-first divergence D_KL(a || p), including zero nominal masses."""
    return float(np.sum(rel_entr(np.asarray(a, float), np.asarray(p, float))))


def round_plan(pi, a, b):
    """Nonnegative rounding to given marginals, including rank-one residual fill.

    Scale down rows exceeding a, then columns exceeding b, and add the outer
    product of the remaining deficits (Altschuler et al., 2017).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not np.isfinite(pi).all():
        raise ValueError("Require a finite plan")
    pi = np.maximum(np.asarray(pi, float), 0.).copy()
    rows = pi.sum(1)
    pi *= np.minimum(
        1., np.divide(a, rows, out=np.ones_like(a), where=rows > 0)
    )[:, None]
    cols = pi.sum(0)
    pi *= np.minimum(
        1., np.divide(b, cols, out=np.ones_like(b), where=cols > 0)
    )[None, :]
    da = np.maximum(a - pi.sum(1), 0.)
    db = np.maximum(b - pi.sum(0), 0.)
    if da.sum() > 0 and db.sum() > 0:
        pi += np.outer(da, db) / da.sum()
    if max(np.max(abs(pi.sum(1) - a)), np.max(abs(pi.sum(0) - b))) > 1e-11:
        raise RuntimeError('Marginal rounding failed')
    return pi


def lp(C, a, b, pad):
    """Solve balanced OT exactly and return a certified interval for its value.

    C is an (n, m) cost, a and b are unit-mass marginals, pad >= 0 is an extra
    endpoint margin. L is a directed-rounded dual lower bound from corrected
    network-simplex potentials; U bounds the cost of a feasibility-repaired
    plan. The dictionary also holds value (plan cost), plan, duals and budgets.
    """
    C, a, b = np.asarray(C, float), np.asarray(a, float), np.asarray(b, float)
    down, up = _decimal_contexts()
    ai, bi = _probability_intervals(a, down, up), _probability_intervals(b, down, up)
    if (C.shape != (len(a), len(b)) or not np.isfinite(C).all()
            or not np.isfinite(pad) or pad < 0):
        raise ValueError("Invalid balanced OT input")
    A, B = a / a.sum(), b / b.sum()
    pi, log = ot.emd(
        np.ascontiguousarray(A),
        np.ascontiguousarray(B),
        np.ascontiguousarray(C),
        log=True,
        numItermax=1_000_000,
        numThreads=1,
    )
    if log.get('warning'):
        raise RuntimeError(log['warning'])
    f, g = np.asarray(log['u']).copy(), np.asarray(log['v'])
    if not np.isfinite(f).all() or not np.isfinite(g).all():
        raise RuntimeError("Nonfinite LP dual potentials")
    f = _correct_dual_potentials(C, f, g, down, up)
    lower_a = _weighted_sum_lower(ai, f, down)
    lower_b = _weighted_sum_lower(bi, g, down)
    dual_lower = down.add(lower_a, lower_b)
    dual_lower = max(dual_lower, Decimal.from_float(float(C.min())))
    L = _outward_float(down.subtract(dual_lower, Decimal.from_float(float(pad))), False)
    pi = round_plan(pi, A, B)
    certificate = _plan_cost_certificate(C, pi, ai, bi, pad, down, up)
    U = certificate['upper']
    if not np.isfinite([L, U]).all() or L > U:
        raise RuntimeError('Invalid LP bounds')
    return dict(
        L=L,
        U=U,
        value=certificate['value'],
        plan=pi,
        dual_f=f,
        dual_g=g,
        solver_status='optimal_lp',
        gap=U - L,
        endpoint_error_budget=certificate['objective_error_budget'],
        marginal_residual_l1=certificate['marginal_residual_l1'],
        feasibility_cost_budget=certificate['feasibility_cost_budget'],
        marginal_interpretation=certificate['marginal_interpretation'],
    )


def collapse_augmented(plan, C):
    """Realize every free-node arc on a cheapest original cost entry.

    Plan reconstruction from Appendix A.6: mass sent to the auxiliary column from
    row i is placed at argmin_j C[i, j], and similarly for the auxiliary row,
    so the original-space plan has the same transport cost.
    """
    p = plan[:-1, :-1].copy()
    for i, j in enumerate(np.argmin(C, axis=1)):
        p[i, j] += plan[i, -1]
    for j, i in enumerate(np.argmin(C, axis=0)):
        p[i, j] += plan[-1, j]
    i, j = np.unravel_index(np.argmin(C), C.shape)
    p[i, j] += plan[-1, -1]
    return p
