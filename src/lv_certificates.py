"""LV certificates: construct sets, augment costs, solve OT, return bounds.

Read lv_balls -> augmented_cost -> solve_lv -> lv_certificate (Algorithm 1).
An LV set is q >= ball["lower"], equivalently q >= (1-radius)*center. We keep
exact lower masses too: subtracting a radius close to one can lose precision.
The scalar radius calculations are in numerical_bounds.py.

Paper correspondence:
  inner set, sharp radius   Proposition 5 (universal radius: Theorem 4)
  outer set, recentered     Proposition 8, equations (9) and (10)
  augmented cost/marginals  Proposition 11, equation (16)
  interval [L, U]           equation (14); numerical details in Appendix D
"""
import math
from fractions import Fraction

import numpy as np

from .balanced_ot import collapse_augmented, kl, lp, pad
from .sinkhorn_ot import sinkhorn_balanced
# Several private helpers are imported here only so that existing tests and
# experiment code can keep importing them from this module.
from .numerical_bounds import (
    _directed_float, _fraction_float, _dyadic_numerators,
    _exponential_root_signs, _certified_float_bracket,
    _lv_outer_bounds, _coordinate_lower, _lv_inner_bounds,
)


def _probability(p):
    p = np.asarray(p, dtype=float)
    if (p.ndim != 1 or not p.size or not np.isfinite(p).all() or np.any(p < 0)
            or not np.isclose(p.sum(), 1., atol=1e-12, rtol=0.)):
        raise ValueError("nominal must be a nonnegative probability vector")
    return p/p.sum()


def lv_balls(nominal, rho, *, inner="sharp"):
    """Return LV inner and recentered outer approximations of a KL ball.

    nominal is a probability vector; rho bounds KL(nominal || q). Each ball
    contains center, radius, lower, and _exact_lower. Pass the whole dictionary
    to solve_lv so the exact masses are retained. sharp uses the largest
    same-center inner radius; simple uses the retained fraction exp(-rho).
    Zero bins are retained. At rho=0 both sets are the unchanged nominal point.
    """
    if not isinstance(inner, str) or inner not in ("sharp", "simple"):
        raise ValueError("inner must be sharp or simple")
    p = _probability(nominal)
    if not np.isfinite(rho) or rho < 0:
        raise ValueError("rho must be finite and nonnegative")

    # 1. Normalize the input float weights exactly, using integer ratios.
    numerators, _ = _dyadic_numerators(np.asarray(nominal, float))
    total = sum(numerators)
    exact_weights = []
    for value in numerators:
        exact_weights.append(Fraction(value, total))
    exact_nominal = tuple(exact_weights)
    if rho == 0:
        inner_lower = p.copy()
        outer_lower = p.copy()
        inner_ball = {
            "center": p.copy(), "radius": 0., "lower": inner_lower,
            "_exact_lower": exact_nominal,
        }
        outer_ball = {
            "center": outer_lower/float(outer_lower.sum()), "radius": 0.,
            "lower": outer_lower, "_exact_lower": exact_nominal,
        }
        return inner_ball, outer_ball

    # 2. Find the inner retained fraction and round lower masses inward.
    # The simple choice uses the limiting H_0 equation: scale = exp(-rho).
    if inner == "simple":
        minimum = 0.
    else:
        minimum = _fraction_float(min(exact_nominal), upward=False)
    _, inner_scale = _lv_inner_bounds(float(rho), minimum)
    inner_total = Fraction.from_float(inner_scale)
    exact_inner_values = []
    inner_lower_values = []
    for weight in exact_nominal:
        mass = weight*inner_total
        exact_inner_values.append(mass)
        inner_lower_values.append(_fraction_float(mass, upward=True))
    exact_inner = tuple(exact_inner_values)
    inner_lower = np.array(inner_lower_values)
    if inner_scale == 1.:
        inner_lower = p.copy()
    if inner_scale < np.finfo(float).tiny or np.any((p > 0) & (inner_lower == 0)):
        # After underflow, the nominal point remains a valid inner set.
        inner_lower = p.copy()
        exact_inner = exact_nominal
        inner_total = Fraction(1)

    # 3. Bound each coordinate from below, rounding outward.
    # The Bernoulli lower root increases with the nominal coordinate mass.
    outer_lower_values = []
    for weight in exact_nominal:
        nominal_lower = _fraction_float(weight, upward=False)
        _, mass_lower = _lv_outer_bounds(float(rho), nominal_lower)
        outer_lower_values.append(mass_lower)
    outer_lower = np.array(outer_lower_values)
    numerators, denominator = _dyadic_numerators(outer_lower)
    exact_outer_values = []
    for value in numerators:
        exact_outer_values.append(Fraction(value, denominator))
    exact_outer = tuple(exact_outer_values)
    outer_total = Fraction(sum(numerators), denominator)
    if p.size == 1:
        inner_lower = outer_lower = p.copy()
        exact_inner = exact_outer = exact_nominal
        inner_total = outer_total = Fraction(1)

    # 4. Convert the lower masses into the center/radius description.
    trusted_mass = float(outer_lower.sum())
    if trusted_mass:
        outer_center = outer_lower/trusted_mass
    else:
        outer_center = p.copy()
    inner_radius = max(0., _fraction_float(1-inner_total, upward=False))
    outer_radius = max(0., _fraction_float(1-outer_total, upward=True))
    inner_ball = {
        "center": p.copy(), "radius": inner_radius, "lower": inner_lower,
        "_exact_lower": exact_inner,
    }
    outer_ball = {
        "center": outer_center, "radius": outer_radius, "lower": outer_lower,
        "_exact_lower": exact_outer,
    }
    return inner_ball, outer_ball


def augmented_cost(C):
    """Add one auxiliary row and column to the original cost matrix C.

    The last column uses each row's cheapest cost; the last row uses each
    column's cheapest cost. The bottom-right entry is min(C).
    """
    C = np.asarray(C, dtype=float)
    if C.ndim != 2 or not all(C.shape) or not np.isfinite(C).all():
        raise ValueError("C must be a nonempty finite matrix")
    augmented = np.empty((C.shape[0]+1, C.shape[1]+1))
    augmented[:-1, :-1] = C
    augmented[:-1, -1] = C.min(axis=1)
    augmented[-1, :-1] = C.min(axis=0)
    augmented[-1, -1] = C.min()
    return augmented


def _solver_method(method, scale, M_thres):
    """Choose the backend from the full augmented size before dropping zeros."""
    if (isinstance(M_thres, (bool, np.bool_))
            or not isinstance(M_thres, (int, np.integer)) or M_thres < 0):
        raise ValueError("M_thres must be a nonnegative integer")
    if method not in ("auto", "lp", "sinkhorn", "sh"):
        raise ValueError("method must be auto, lp, or sinkhorn")
    if method == "auto":
        if scale <= M_thres:
            return "lp"
        return "sinkhorn"
    if method == "sh":
        return "sinkhorn"
    return method


def _prepare_lv_marginal(ball):
    """Build one augmented marginal (lower masses, free mass) of Proposition 11.

    Returns (marginal, tv_error). marginal is the float vector
    [lower_1, ..., lower_K, 1 - sum(lower)] used by the OT solver; tv_error is
    the exact (Fraction) total-variation distance between it and the exact
    augmented marginal, later turned into an objective error budget.
    """
    lower = np.asarray(ball["lower"], dtype=float)
    if (lower.ndim != 1 or not lower.size or not np.isfinite(lower).all()
            or np.any(lower < 0) or lower.sum() > 1.+1e-12):
        raise ValueError("Ball lower masses must be nonnegative with sum <= 1")
    exact_values = []
    if "_exact_lower" in ball:
        for value in ball["_exact_lower"]:
            if not isinstance(value, Fraction):
                value = Fraction(value)
            exact_values.append(value)
    else:
        for mass in lower:
            exact_values.append(Fraction.from_float(float(mass)))
    exact_lower = tuple(exact_values)
    if len(exact_lower) != len(lower):
        raise ValueError("Exact ball lower masses must be nonnegative with sum <= 1")
    for mass in exact_lower:
        if mass < 0:
            raise ValueError("Exact ball lower masses must be nonnegative with sum <= 1")

    # Use a common integer denominator; the last atom gets all free mass.
    denominator = 1
    for mass in exact_lower:
        denominator = math.lcm(denominator, mass.denominator)
    numerator_values = []
    for mass in exact_lower:
        numerator_values.append(mass.numerator*(denominator//mass.denominator))
    numerators = tuple(numerator_values)
    remainder = denominator-sum(numerators)
    if remainder < 0:
        raise ValueError("Exact ball lower masses must be nonnegative with sum <= 1")
    exact_marginal = exact_lower+(Fraction(remainder, denominator),)
    float_masses = []
    for mass in exact_marginal:
        float_masses.append(float(mass))
    marginal = np.array(float_masses)
    marginal /= marginal.sum()

    # TV distance from exact masses to exactly normalized float weights.
    weights, _ = _dyadic_numerators(marginal)
    total = sum(weights)
    difference = 0
    for target, mass in zip(numerators+(remainder,), weights):
        difference += abs(target*total-mass*denominator)
    return marginal, Fraction(difference, 2*denominator*total)


def solve_lv(augmented, source_ball, target_ball, method="auto", tau=1e-3,
             *, M_thres=100_000, max_iter=5000, stop_thr=1e-10):
    """Solve one LV endpoint as balanced OT on the augmented supports.

    The balls come from lv_balls; the plan includes the auxiliary row/column.
    auto chooses LP at size <= M_thres, otherwise Sinkhorn. stop_thr controls
    Sinkhorn stopping; it is not an OT objective error bound.
    """
    source = _prepare_lv_marginal(source_ball)
    target = _prepare_lv_marginal(target_ball)
    return _solve_lv_prepared(
        augmented, source, target, method, tau,
        M_thres=M_thres, max_iter=max_iter, stop_thr=stop_thr,
    )


def _solve_lv_prepared(augmented, source, target, method, tau,
                       *, M_thres, max_iter, stop_thr):
    """Solve using marginal data already validated within the current call.

    source and target are (marginal, tv_error) pairs from _prepare_lv_marginal.
    """
    source_marginal, source_tv = source
    target_marginal, target_tv = target
    marginal_tv = source_tv+target_tv
    cost = np.asarray(augmented, dtype=float)
    if cost.shape != (len(source_marginal), len(target_marginal)) or not np.isfinite(cost).all():
        raise ValueError("Augmented cost shape must match the two balls")
    selected = _solver_method(method, int(cost.size), M_thres)
    # A marginal TV change t changes OT by at most t*cost_span.
    construction_error = marginal_tv * (Fraction.from_float(float(cost.max()))
                                       - Fraction.from_float(float(cost.min())))
    diagnostics = {
        "solver_method_selected": selected, "problem_scale": int(cost.size),
        "augmented_marginal_error_budget": _fraction_float(construction_error, True),
    }
    if selected == "lp":
        result = lp(cost, source_marginal, target_marginal, pad(cost))
        diagnostics.update(result.get("diagnostics", {}))
        diagnostics["gap"] = result["gap"]
        for key in ("endpoint_error_budget", "marginal_residual_l1",
                    "feasibility_cost_budget", "marginal_interpretation"):
            if key in result:
                diagnostics[key] = result[key]
        endpoint = {
            "value": result["value"], "lower": result["L"], "upper": result["U"],
            "plan": result["plan"], "status": result["solver_status"],
            "diagnostics": diagnostics,
        }
    else:
        result = sinkhorn_balanced(
            cost, source_marginal, target_marginal, entropy=tau,
            max_iter=max_iter, stop_thr=stop_thr,
        )
        diagnostics.update(result["diagnostics"])
        diagnostics["runtime"] = result["seconds"]
        endpoint = {
            "value": result["value"], "lower": result["lower"], "upper": result["upper"],
            "plan": result["plan"], "status": result["status"], "diagnostics": diagnostics,
        }
    # Widen the solver interval by the exact-to-float marginal error.
    endpoint["lower"] = _fraction_float(
        Fraction.from_float(endpoint["lower"])-construction_error, False)
    endpoint["upper"] = _fraction_float(
        Fraction.from_float(endpoint["upper"])+construction_error, True)
    return endpoint


def lv_certificate(C, a, b, rho_source=0., rho_target=0., method="auto", tau=1e-3,
                   *, M_thres=100_000, max_iter=5000, stop_thr=1e-10, inner="sharp"):
    """Return L <= KL-constrained OT value <= U and both endpoint plans.

    C is the original cost; a and b are nominal marginals; the rho values bound
    KL(a || p) and KL(b || q). A zero budget fixes that side. Outer minimization
    gives L; inner minimization gives U. Plans are in the original cost space.
    """
    # 1. Construct sets, add auxiliary costs, and prepare marginal masses.
    source_inner, source_outer = lv_balls(a, rho_source, inner=inner)
    target_inner, target_outer = lv_balls(b, rho_target, inner=inner)
    C = np.asarray(C, dtype=float)
    augmented = augmented_cost(C)
    source_outer_prepared = _prepare_lv_marginal(source_outer)
    if rho_source == 0:
        source_inner_prepared = source_outer_prepared
    else:
        source_inner_prepared = _prepare_lv_marginal(source_inner)
    target_outer_prepared = _prepare_lv_marginal(target_outer)
    if rho_target == 0:
        target_inner_prepared = target_outer_prepared
    else:
        target_inner_prepared = _prepare_lv_marginal(target_inner)

    # 2. Solve outer first, then inner, with unchanged backend options.
    # The outer problem gives the lower bound L, the inner problem the upper U.
    problems = {
        "outer": (source_outer, target_outer, source_outer_prepared, target_outer_prepared),
        "inner": (source_inner, target_inner, source_inner_prepared, target_inner_prepared),
    }
    endpoints = {}
    for name, (source_ball, target_ball, source_prepared, target_prepared) in problems.items():
        result = _solve_lv_prepared(
            augmented, source_prepared, target_prepared, method, tau,
            M_thres=M_thres, max_iter=max_iter, stop_thr=stop_thr,
        )
        # 3. Remove auxiliary nodes and check the original-space plan.
        plan = collapse_augmented(result["plan"], C)
        residual = max(abs(plan.sum()-1.), float(np.max(source_ball["lower"]-plan.sum(1))),
                       float(np.max(target_ball["lower"]-plan.sum(0))))
        if residual > 1e-10 or abs(float(np.sum(C*plan))-result["value"]) > pad(C):
            raise RuntimeError("Augmented plan reconstruction failed")
        for nominal, marginal, rho in ((a, plan.sum(1), rho_source), (b, plan.sum(0), rho_target)):
            if rho == 0 and np.max(abs(np.asarray(nominal)-marginal)) > 1e-10:
                raise RuntimeError("LV changed a fixed marginal")
            if name == "inner" and kl(nominal, marginal) > rho+1e-10:
                raise RuntimeError("Inner LV plan exceeds the KL budget")
        result["plan"] = plan
        result["source_ball"] = source_ball
        result["target_ball"] = target_ball
        result["diagnostics"]["reconstruction_residual"] = residual
        endpoints[name] = result

    # 4. Use the safe side of each solver interval.
    return {
        "L": endpoints["outer"]["lower"], "U": endpoints["inner"]["upper"],
        "outer": endpoints["outer"], "inner": endpoints["inner"],
    }
