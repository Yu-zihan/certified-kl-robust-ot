"""Elementary certificates for fixed-source reverse-KL constrained OT.

These helpers leave the supplied costs and probabilities unchanged. The KL
orientation is always ``KL(b || q)``. Balanced-OT endpoints use the shared
directed-arithmetic LP certificates. The additional KL/TV screening operations
use conservative float64 padding rather than interval arithmetic.
"""

from math import fsum

import numpy as np
from scipy.special import rel_entr

from .balanced_ot import lp, pad as transport_pad

PAD = 1e-9


def geometry_conditions(cost):
    """Check the actual matrix, without rounding a near-zero diagonal to zero."""
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2 or not all(cost.shape) or not np.isfinite(cost).all():
        raise ValueError("A nonempty finite cost matrix is required")
    square = cost.shape[0] == cost.shape[1]
    if square:
        diagonal = np.diag(cost)
        offdiagonal = cost[~np.eye(len(cost), dtype=bool)]
    else:
        diagonal = np.array([], dtype=float)
        offdiagonal = np.array([])
    return dict(
        nonnegative=bool(np.min(cost) >= 0.),
        square=bool(square),
        zero_diagonal=bool(square and np.all(diagonal == 0.)),
        max_diagonal=float(diagonal.max()) if square else None,
        min_cost=float(cost.min()),
        max_cost=float(cost.max()),
        c_min_offdiagonal=float(offdiagonal.min()) if offdiagonal.size else 0.,
    )


def _inputs(cost, source, observed, rho):
    cost = np.asarray(cost, dtype=float)
    source, observed = np.asarray(source, dtype=float), np.asarray(observed, dtype=float)
    geometry = geometry_conditions(cost)
    if not geometry["nonnegative"]:
        raise ValueError("Screening requires nonnegative supplied costs")
    for marginal in (source, observed):
        if (marginal.ndim != 1 or not np.isfinite(marginal).all()
                or np.any(marginal < 0.)
                or not np.isclose(fsum(marginal), 1., atol=1e-12, rtol=0.)):
            raise ValueError("Marginals must be nonnegative probabilities summing to one")
    if cost.shape != (source.size, observed.size):
        raise ValueError("Cost shape must match the two marginal sizes")
    rho = float(rho)
    if not np.isfinite(rho) or rho < 0.:
        raise ValueError("rho must be finite and nonnegative")
    return cost, source, observed, rho, geometry


def _padding(cost):
    return max(PAD, transport_pad(cost))


def decide(lower, upper, threshold):
    """Use a verified interval: strict alarm, inclusive compatible decision."""
    lower, upper, threshold = float(lower), float(upper), float(threshold)
    if (not np.isfinite(lower) or np.isnan(upper) or upper == -np.inf
            or not np.isfinite(threshold) or lower > upper):
        raise ValueError("A valid interval and finite threshold are required")
    if lower > threshold:
        return "alarm"
    if upper <= threshold:
        return "compatible_explanation"
    return "unresolved"


def kl_precheck(cost, source, observed, rho, threshold):
    """Certify compatibility using the feasible diagonal plan with target q=a.

    An exactly zero diagonal gives V=0 when KL(b||a)<=rho. For a positive
    floating-point diagonal the actual diagonal-plan cost is the upper bound;
    no zero-cost claim is made. A nontrivial KL calculation must pass a
    conservatively padded feasibility check rather than a tolerance-expanded
    budget. Unobserved zero bins contribute zero, and positive b on zero a
    gives an infinite KL and no certification.
    """
    cost, source, observed, rho, geometry = _inputs(cost, source, observed, rho)
    if not geometry["square"]:
        raise ValueError("The KL diagonal pre-check requires the same source/target labels")
    if np.array_equal(source, observed):
        divergence = upper_kl = 0.  # The identical-distribution case is analytic.
    else:
        terms = rel_entr(observed, source)
        divergence = float(fsum(terms))
        upper_kl = (float(np.nextafter(max(0., divergence) + PAD, np.inf))
                    if np.isfinite(divergence) else np.inf)
    feasible = bool(upper_kl <= rho)
    diagonal_cost = float(fsum(source * np.diag(cost)))
    upper = ((0. if geometry["zero_diagonal"] else diagonal_cost + _padding(cost))
             if feasible else np.inf)
    return dict(
        L=0., U=float(upper), decision=decide(0., upper, threshold),
        kl_to_source=divergence, kl_upper=upper_kl, kl_feasible=feasible,
        diagonal_cost=diagonal_cost,
        zero_cost_certificate=bool(feasible and geometry["zero_diagonal"]),
    )


def tv_bounds(cost, source, observed, rho):
    """No-OT lower bound c_min [TV(a,b)-sqrt(rho/2)]_+.

    For any coupling, its off-diagonal mass is at least TV(a,q). Pinsker
    bounds TV(b,q) by sqrt(KL(b||q)/2), and the triangle inequality finishes
    the lower bound. Nonnegative diagonal entries suffice; a zero diagonal
    is not needed. The upper bound max(C) is feasible for any unit-mass plan.
    """
    cost, source, observed, rho, geometry = _inputs(cost, source, observed, rho)
    if not geometry["square"]:
        raise ValueError("The TV bound requires the same source/target labels")
    total_variation = .5 * float(fsum(np.abs(source - observed)))
    pinsker = float(np.nextafter(np.sqrt(rho / 2.), np.inf))
    safe_tv = max(0., total_variation - PAD)
    lower = max(0., geometry["c_min_offdiagonal"] * max(0., safe_tv - pinsker)
                - _padding(cost))
    return dict(
        L=float(lower), U=geometry["max_cost"] + _padding(cost),
        total_variation=total_variation, pinsker_radius=pinsker,
        c_min_offdiagonal=geometry["c_min_offdiagonal"],
    )


def basic_bounds(cost, source, observed, rho):
    """Balanced OT plus Pinsker, using a corrected dual and feasible LP plan.

    Changing the target by TV distance t changes a fixed-source OT value by
    at most max(C)*t: retain unchanged mass and redirect the removed mass at
    cost at most max(C). Thus the balanced dual lower endpoint, minus
    max(C)*sqrt(rho/2), is a lower bound. The balanced feasible plan is an
    upper bound since q=b always satisfies the reverse-KL constraint.
    No solver-reported objective is treated as an exact balanced value.
    """
    cost, source, observed, rho, geometry = _inputs(cost, source, observed, rho)
    padding = _padding(cost)
    balanced = lp(cost, source, observed, padding)
    pinsker = float(np.nextafter(np.sqrt(rho / 2.), np.inf))
    lower = max(0., balanced["L"] - geometry["max_cost"] * pinsker - padding)
    return dict(
        L=float(lower), U=float(balanced["U"]),
        balanced_lo=float(balanced["L"]), balanced_hi=float(balanced["U"]),
        balanced_value=float(np.sum(cost * balanced["plan"])),
        balanced_gap=float(balanced["gap"]),
        balanced_status=balanced["solver_status"], pinsker_radius=pinsker,
        max_cost=geometry["max_cost"],
    )
