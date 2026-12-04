"""Entropy sandwich for balanced (including augmented LV) transport.

Default entropy H(P)=-sum(P log P). Optional shifted convention adds sum(P)
to H; on the unit-mass polytope it subtracts exactly tau from OT^reg.

Finite Sinkhorn iterates use a directed dual LOWER bound and a rounded plan's
transport-cost UPPER bound with an explicit residual feasibility budget. A primal regularized objective is
never misused as an OT lower bound. No network simplex is called here.
"""
from time import perf_counter
from decimal import Decimal, DecimalException
import warnings
import numpy as np

from .balanced_ot import (round_plan, pad, _plan_cost_certificate,
                        _decimal_contexts, _outward_float,
                        _probability_intervals, _weighted_sum_lower)

import ot
from scipy.special import xlogy


def entropy_value(P, convention="shannon"):
    if convention not in ("shannon", "shifted"):
        raise ValueError("entropy_convention must be shannon or shifted")
    shift = 0.
    if convention == "shifted":
        shift = float(P.sum())
    return -float(np.sum(xlogy(P, P))) + shift


def _entropic_dual_lower(C, a, b, logu, logv, tau, shift, convention,
                         marginal_intervals=None):
    """Directed evaluation of the finite-potential entropic dual.

    The exponent uses the supplied costs, rather than rounded shifted costs or
    the computed primal plan's mass. Decimal.exp is correctly rounded to nearest;
    its next representable upper neighbor therefore encloses the exact exp.
    Zero marginal rows/columns have already been removed.
    """
    down, up = _decimal_contexts()
    if marginal_intervals is None:
        ai, bi = _probability_intervals(a, down, up), _probability_intervals(b, down, up)
    else:
        ai, bi = marginal_intervals
    linear_a = _weighted_sum_lower(ai, logu, down)
    linear_b = _weighted_sum_lower(bi, logv, down)
    linear = down.add(linear_a, linear_b)
    if convention == "shannon":
        linear = down.add(linear, Decimal(1))
    tau_d, shift_d = Decimal.from_float(float(tau)), Decimal.from_float(float(shift))
    exponentials = Decimal(0)
    try:
        for i, j in np.ndindex(C.shape):
            exponent = up.divide(up.subtract(shift_d, Decimal.from_float(float(C[i, j]))), tau_d)
            exponent = up.add(up.add(Decimal.from_float(float(logu[i])),
                                    Decimal.from_float(float(logv[j]))), exponent)
            exponentials = up.add(exponentials, up.next_plus(up.exp(exponent)))
        dual = down.add(shift_d, down.multiply(tau_d, down.subtract(linear, exponentials)))
    except DecimalException:
        # A poor finite potential can have an enormous exponential penalty.
        # The minimum-cost bound remains valid even when this dual is unusable.
        return -np.inf
    return _outward_float(dual, False)


def sinkhorn_balanced(
    C, a, b, entropy=.1, max_iter=1000, stop_thr=1e-9,
    entropy_convention="shannon",
):
    """Return a dictionary containing an OT interval, plan, time and diagnostics.

    value is the transport cost of plan; lower and upper bound the
    unregularized OT optimum. status describes solver stopping, and the
    diagnostics dictionary records residuals and how the endpoints were checked.
    """
    start = perf_counter()
    C = np.ascontiguousarray(C, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if C.shape != (len(a), len(b)) or not np.isfinite(C).all():
        raise ValueError("Invalid cost")
    if (
        not (np.isfinite(a).all() and np.isfinite(b).all())
        or np.any(a < 0)
        or np.any(b < 0)
    ):
        raise ValueError("Invalid augmented marginal")
    if max(abs(a.sum() - 1), abs(b.sum() - 1)) > 1e-10:
        raise ValueError("Require unit total mass")
    if not np.isfinite(entropy) or entropy <= 0 or max_iter < 1 or stop_thr <= 0:
        raise ValueError("Require positive entropy, iteration budget, and tolerance")
    entropy_value(np.ones((1, 1)), entropy_convention)  # Validates the convention name.

    # Algorithm 1, steps 9-13. P is the Sinkhorn plan on the active support,
    # R its feasibility-rounded version, and G the plan extended by zeros.
    # Dummy masses can be zero at epsilon=0/1: remove those exact zero rows/cols.
    rows, cols = a > 0, b > 0
    A, B = a[rows].copy(), b[cols].copy()
    A /= A.sum()
    B /= B.sum()
    D = C[np.ix_(rows, cols)]
    shift = float(D.min())
    D0 = np.ascontiguousarray(D - shift)
    method = "sinkhorn_log" if float(D0.max()) / entropy > 500 else "sinkhorn"
    solver_start = perf_counter()
    fallback = False
    for _ in range(2):  # Second pass only after switching to log-domain Sinkhorn.
        with warnings.catch_warnings(record=True) as notes:
            P, log = ot.sinkhorn(
                A, B, D0, entropy,
                method=method,
                numItermax=max_iter,
                stopThr=stop_thr,
                log=True,
                warn=False,
            )
        if method == "sinkhorn_log":
            logu, logv = np.asarray(log["log_u"]), np.asarray(log["log_v"])
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                logu, logv = np.log(log["u"]), np.log(log["v"])
        numerical_warning = False
        for note in notes:
            if "numerical" in str(note.message).lower():
                numerical_warning = True
                break
        if (
            np.isfinite(P).all()
            and np.isfinite(logu).all()
            and np.isfinite(logv).all()
            and not numerical_warning
        ):
            break
        if method == "sinkhorn_log":
            raise RuntimeError("Log Sinkhorn numerical failure")
        method = "sinkhorn_log"
        fallback = True
    solver_seconds = perf_counter() - solver_start

    # For P=exp(logu+logv-D0/tau), use f=tau*(logu+1), g=tau*logv
    # in the Shannon-entropy Fenchel dual. The +tau constant is essential.
    dual_estimate = shift + entropy * (float(A @ logu + B @ logv) + 1 - float(P.sum()))
    if entropy_convention == "shifted":
        dual_estimate -= entropy
    dual_start = perf_counter()
    down, up = _decimal_contexts()
    ai = _probability_intervals(a[rows], down, up)
    bi = _probability_intervals(b[cols], down, up)
    dual = _entropic_dual_lower(D, a[rows], b[cols], logu, logv,
                                entropy, shift, entropy_convention, (ai, bi))
    dual_seconds = perf_counter() - dual_start
    residual_before = max(
        float(abs(P.sum(1) - A).max()), float(abs(P.sum(0) - B).max())
    )
    repair_start = perf_counter()
    R = round_plan(P, A, B)
    repair_seconds = perf_counter() - repair_start
    residual_after = max(
        float(abs(R.sum(1) - A).max()), float(abs(R.sum(0) - B).max())
    )
    H = entropy_value(R, entropy_convention)
    certificate = _plan_cost_certificate(D, R, ai, bi, pad(C), down, up)
    transport = certificate['value']
    regularized = transport - entropy * H
    gap = regularized - dual
    # The regularized primal is a floating diagnostic, not an endpoint. Its
    # evaluation error grows with tau and cost scale; an absolute 1e-8 test
    # incorrectly rejects otherwise valid problems.
    gap_tolerance = 64 * np.finfo(float).eps * max(
        1., abs(regularized), abs(dual_estimate), entropy * (1 + abs(H)))
    residual_budget = 2 * certificate['marginal_residual_l1']
    if 0 < residual_budget < 1:
        gap_tolerance += entropy * residual_budget * (1 + np.log(R.size / residual_budget))
    gap_tolerance += certificate['objective_error_budget']
    if (
        not np.isfinite([transport, regularized]).all()
        or (np.isfinite(dual) and gap < -gap_tolerance)
        or residual_after > 1e-9
    ):
        raise RuntimeError("Invalid entropic primal/dual or rounded-marginal certificate")
    G = np.zeros_like(C)
    G[np.ix_(rows, cols)] = R

    # mass=1 and every ground cost >= min(C), independently of entropy.
    raw_lower = max(float(C.min()), dual)
    lower = _outward_float(down.subtract(Decimal.from_float(raw_lower),
                                        Decimal.from_float(pad(C))), False)
    upper = certificate['upper']
    if not np.isfinite([lower, upper]).all() or lower > upper:
        raise RuntimeError("Invalid entropic OT endpoint enclosure")
    converged = residual_before <= stop_thr and gap <= max(gap_tolerance, 10 * stop_thr)
    return {
        "value": transport,
        "lower": lower,
        "upper": upper,
        "plan": G,
        "seconds": perf_counter() - start,
        "status": "converged" if converged else "iteration_limit_certified",
        "diagnostics": {
            "backend": "sinkhorn",
            "entropy": entropy,
            "entropy_convention": entropy_convention,
            "entropy_value": H,
            "entropic_primal": regularized,
            "entropic_dual": dual,
            "entropic_dual_estimate": dual_estimate,
            "entropic_dual_downward_adjustment": max(0., dual_estimate - dual),
            "entropic_gap": max(0., gap),
            "entropic_gap_tolerance": gap_tolerance,
            "certificate_lower_raw": raw_lower,
            "trivial_lower": float(C.min()),
            "transport_cost": transport,
            "residual_before": residual_before,
            "residual_after": residual_after,
            "rounding_l1": float(np.sum(abs(P - R))),
            "iterations": int(log["niter"]) + 1,
            "converged": int(converged),
            "solver_method": method,
            "fallback": int(fallback),
            "solver_seconds": solver_seconds,
            "repair_seconds": repair_seconds,
            "dual_evaluation_seconds": dual_seconds,
            "objective_error_budget": certificate['objective_error_budget'],
            "feasibility_cost_budget": certificate['feasibility_cost_budget'],
            "marginal_residual_l1": certificate['marginal_residual_l1'],
            "marginal_interpretation": certificate['marginal_interpretation'],
            "active_rows": int(rows.sum()),
            "active_cols": int(cols.sum()),
        },
    }
