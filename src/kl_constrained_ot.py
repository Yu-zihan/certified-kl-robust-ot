"""Direct KL-constrained OT references for experiment benchmarks only.

The paper's LV method lives in ``lv_certificates.py`` and does not use these cone models.
This module solves the original constraints KL(a || p) <= rho_source and
KL(b || q) <= rho_target with CVXPY. Here "reverse KL" refers only to the
order of the nominal and optimized marginal; it is not another LV step.
Accepted benchmark values include independently checked primal/dual bounds.
"""
from time import perf_counter
import warnings

import cvxpy as cp
import numpy as np

from .balanced_ot import kl, lp, round_plan

import ot
from scipy.optimize import brentq

PAD = 1e-9
CHECK = 2e-7
EXACT_OPTIONS = dict(solver="CLARABEL", warm_start=False, max_iter=700,
                     tol_gap_abs=2e-10, tol_gap_rel=2e-10, tol_feas=2e-10)
EXACT_RETRIES = ({}, {"max_step_fraction": .9}, {"equilibrate_enable": False})
ZERO_TARGET_RETRIES = EXACT_RETRIES + ({"max_step_fraction": .8},)


def reverse_kl(b, q):
    """Reference-first target KL, using the shared numerical helper."""
    return kl(b, q)


def validate(C, a, b):
    """Require a supplied cost matrix and normalized benchmark marginals."""
    C, a, b = np.asarray(C, float), np.asarray(a, float), np.asarray(b, float)
    for i, v in enumerate((a, b)):
        if (v.ndim != 1 or not v.size or not np.isfinite(v).all() or np.any(v < 0)
                or (i == 0 and np.any(v == 0))
                or not np.isclose(v.sum(), 1, atol=1e-12, rtol=0.)):
            raise ValueError('Positive source and nonnegative target probabilities are required')
    if C.shape != (a.size, b.size) or not np.isfinite(C).all() or np.any(C < 0):
        raise ValueError('Invalid nonnegative cost matrix')
    return C, a, b


def _probability(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or np.any(p < 0) or p.sum() <= 0:
        raise ValueError("Marginals must be finite nonnegative vectors with positive mass")
    return p/p.sum()


def build_kl_model(C, P, Q, solver="CLARABEL", fallback_solver="SCS",
                   formulation="auto", normalize_cost=False, fixed_marginals=(False, False)):
    """Build a KL-constrained OT problem and return its state in a dictionary.

    P and Q are nominal marginals. Only the two radius parameters change when
    this model is reused. Positive masses use marginal ratios and -P @ log(u);
    zero masses use rel_entr. Costs keep their units unless normalize_cost=True.
    The CVXPY variables and problem are ordinary entries in the returned model.
    """
    source, target = _probability(P), _probability(Q)
    cost = np.asarray(C, dtype=float)
    if (cost.shape != (source.size, target.size)
            or not np.isfinite(cost).all() or np.any(cost < 0)):
        raise ValueError("C must be a finite nonnegative cost matrix matching P and Q")
    if normalize_cost:
        cost = cost/max(float(cost.max()), 1e-12)
    if formulation == "auto":
        formulation = "log" if min(source.min(), target.min()) > 0 else "rel_entr"
    if formulation not in ("log", "rel_entr"):
        raise ValueError("formulation must be auto, log or rel_entr")
    if formulation == "log" and min(source.min(), target.min()) <= 0:
        raise ValueError("The log formulation requires positive nominal masses")
    if len(fixed_marginals) != 2:
        raise ValueError("fixed_marginals must specify source and target")

    source_radius = cp.Parameter(nonneg=True)
    target_radius = cp.Parameter(nonneg=True)
    plan = cp.Variable(cost.shape, nonneg=True)
    source_mass = cp.sum(plan, axis=1)
    target_mass = cp.sum(plan, axis=0)
    if formulation == "log":
        source_ratio = cp.Variable(source.size, pos=True)
        target_ratio = cp.Variable(target.size, pos=True)
        constraints = [
            source_mass == (source if fixed_marginals[0] else cp.multiply(source, source_ratio)),
            target_mass == (target if fixed_marginals[1] else cp.multiply(target, target_ratio)),
            cp.sum(plan) == 1,
            (cp.Constant(0.) if fixed_marginals[0] else -source @ cp.log(source_ratio)) <= source_radius,
            (cp.Constant(0.) if fixed_marginals[1] else -target @ cp.log(target_ratio)) <= target_radius,
        ]
    else:
        constraints = [
            cp.sum(plan) == 1,
            cp.sum(cp.rel_entr(source, source_mass)) <= source_radius,
            cp.sum(cp.rel_entr(target, target_mass)) <= target_radius,
        ]
        if fixed_marginals[0]:
            constraints.append(source_mass == source)
        if fixed_marginals[1]:
            constraints.append(target_mass == target)
    objective = cp.Minimize(cp.sum(cp.multiply(cost, plan)))
    problem = cp.Problem(objective, constraints)
    return {
        "source": source, "target": target, "cost": cost,
        "formulation": formulation, "solver": solver, "fallback_solver": fallback_solver,
        "source_radius": source_radius, "target_radius": target_radius,
        "plan": plan, "problem": problem,
    }


def solve_kl_model(model, rho_P, rho_Q):
    """Set the radii and return a solver objective, not a checked certificate."""
    model["source_radius"].value = float(rho_P)
    model["target_radius"].value = float(rho_Q)
    problem = model["problem"]
    for solver in (model["solver"], model["fallback_solver"]):
        if solver is None:
            continue
        options = dict(eps=1e-6, max_iters=50000) if solver == "SCS" else {}
        try:
            problem.solve(solver=solver, verbose=False, **options)
        except cp.error.SolverError:
            continue
        if (problem.status in ("optimal", "optimal_inaccurate")
                and problem.value is not None and np.isfinite(problem.value)):
            return dict(status=problem.status, value=float(problem.value), solver=solver)
    return dict(status="failed", value=None, solver=None)


def dual_lower(C, a, b, lam, source_dual, rho):
    """Evaluate an independently feasible reverse-KL dual certificate.

    For u_i+v_j<=C_ij and nu with v_j+nu>0, the dual is
      a.u + lambda*(1 + sum b log((v+nu)/lambda)) - nu - lambda*rho.
    The scalar root maximizes this certificate; feasibility does not depend
    on the primal solver's accuracy. The simplex constraint follows from a.
    """
    if lam <= 1e-13:
        return float(a@C.min(axis=1))-PAD
    u = -np.asarray(source_dual, float)
    v = np.min(C-u[:, None], axis=0)
    shift = float(v.min())
    v = np.maximum(v-shift, 0.)
    u = u+shift
    ratio = v/lam
    # nu/lambda is between the mass at min(v)=0 and 1.
    mass0 = float(b[v == 0].sum())
    observed = b > 0
    w, r = b[observed], ratio[observed]
    def equation(t):
        return float(np.sum(w/(r+t))-1.)

    # Unobserved columns require v+nu >= 0 and may absorb residual mass.
    if mass0 == 0 and equation(0.) <= 0:
        t = 0.
    else:
        t = 1. if abs(equation(1.)) < 1e-14 else brentq(equation, mass0/2, 1., xtol=5e-15)
    return float(a@u+lam*(1-t+np.sum(w*np.log(r+t))-rho))-PAD


def build_one_sided_reference(C, a, b, *, allow_zero_target=False):
    """Build a fixed-source reference model for repeated target-radius solves.

    Set allow_zero_target=True for zero-count CIFAR histograms. Those columns
    remain available to receive mass, and the original fourth retry is retained.
    The dictionary also stores the nominal plan and mutable call/retry counts.
    """
    cost, source, target = validate(C, a, b)
    if not allow_zero_target and np.any(target <= 0):
        raise ValueError('Set allow_zero_target=True for zero-count targets')
    plan = cp.Variable(cost.shape, nonneg=True)
    observed = target > 0
    weights = target[observed]
    ratio = cp.Variable(len(weights), pos=True)
    target_radius = cp.Parameter(nonneg=True)
    source_constraint = cp.sum(plan, axis=1) == source
    # Keep every cost column; zero-count columns remain free to receive mass.
    target_constraint = cp.sum(plan, axis=0)[observed] == cp.multiply(weights, ratio)
    budget_constraint = -weights@cp.log(ratio) <= target_radius
    problem = cp.Problem(cp.Minimize(cp.sum(cp.multiply(cost, plan))),
                         [source_constraint, target_constraint, budget_constraint])
    nominal_plan = ot.emd(source, target, np.ascontiguousarray(cost))
    balanced_cost = float(np.sum(cost*nominal_plan))
    return {
        "cost": cost, "source": source, "target": target,
        "allow_zero_target": allow_zero_target, "plan": plan, "ratio": ratio,
        "target_radius": target_radius, "source_constraint": source_constraint,
        "target_constraint": target_constraint, "budget_constraint": budget_constraint,
        "problem": problem, "nominal_plan": nominal_plan, "balanced_cost": balanced_cost,
        "calls": 0, "retries": 0,
    }


def solve_one_sided_reference(model, rho):
    """Solve one radius and verify a primal/dual interval for the fixed-source OT.

    Reuse model rather than rebuilding it at each radius. Its call and retry
    counters are updated in place; no earlier optimal plan is used as a warm start.
    """
    if not np.isfinite(rho) or rho < 0:
        raise ValueError('rho must be finite and nonnegative')
    if rho == 0:
        balanced = model["balanced_cost"]
        return dict(V=balanced, exact_lo=balanced-PAD,
                    exact_hi=balanced+PAD, exact_gap=2*PAD,
                    exact_kl=0., row_residual=0., lambda_star=np.nan)
    model["target_radius"].value = float(rho)
    cost, source, target = model["cost"], model["source"], model["target"]
    problem = model["problem"]
    errors = []
    options = ZERO_TARGET_RETRIES if model["allow_zero_target"] else EXACT_RETRIES
    for attempt, opts in enumerate(options):
        model["calls"] += 1
        model["retries"] += int(attempt > 0)
        try:
            problem.solve(**EXACT_OPTIONS, **opts)
            if problem.status != 'optimal':
                raise RuntimeError(problem.status)
            raw = np.asarray(model["plan"].value, float)
            residual = float(np.max(np.abs(raw.sum(axis=1)-source)))
            if not np.isfinite(raw).all() or residual > CHECK or raw.min() < -CHECK:
                raise RuntimeError('primal row residual')
            plan = np.maximum(raw, 0.)
            plan *= (source/plan.sum(axis=1))[:, None]
            target_mass = plan.sum(axis=0)
            used = reverse_kl(target, target_mass)
            if used > rho+CHECK:
                raise RuntimeError('reverse-KL feasibility residual')
            multiplier = max(0., float(model["budget_constraint"].dual_value))
            lower = dual_lower(cost, source, target, multiplier,
                               model["source_constraint"].dual_value, rho)
            if used > rho:
                def budget_residual(t):
                    return reverse_kl(target, (1-t)*target+t*target_mass)-rho

                fraction = brentq(budget_residual, 0., 1., xtol=5e-15)
                fraction = max(0., fraction-1e-13)
                plan = (1-fraction)*model["nominal_plan"]+fraction*plan
            upper = float(np.sum(plan*cost))+PAD
            gap = upper-lower
            if not 0 <= gap <= CHECK:
                raise RuntimeError(f'primal-dual gap {gap:g}')
            final_kl = reverse_kl(target, plan.sum(axis=0))
            if final_kl > rho+1e-11:
                raise RuntimeError('repaired primal violates reverse KL')
            return dict(V=(upper+lower)/2, exact_lo=lower, exact_hi=upper,
                        exact_gap=gap, exact_kl=final_kl, row_residual=residual,
                        lambda_star=multiplier)
        except (cp.error.SolverError, RuntimeError, ValueError) as exc:
            errors.append(str(exc))
    raise RuntimeError(f'Untrusted reverse-KL solve: {errors}')


def build_two_sided_reference(cost, a, b, *, options=None, retries=EXACT_RETRIES):
    """Build one positive-mass reference model for repeated pairs of KL radii.

    Keep the returned dictionary across the radius scan so model construction
    and the nominal balanced plan are not repeated for every query.
    """
    cost, source, target = validate(cost, a, b)
    if np.any(target <= 0):
        raise ValueError("The two-sided reference requires positive nominal masses")
    solver_options = dict(EXACT_OPTIONS, **(options or {}))
    retries = tuple(retries)
    if not retries:
        raise ValueError("At least one solver attempt is required")
    model = build_kl_model(cost, source, target, normalize_cost=False, formulation="log")
    nominal_plan = lp(cost, source, target, PAD)["plan"]
    balanced_cost = float(np.sum(cost * nominal_plan))
    return {
        "cost": cost, "source": source, "target": target,
        "options": solver_options, "retries": retries, "model": model,
        "nominal_plan": nominal_plan, "balanced_cost": balanced_cost,
    }


def solve_two_sided_reference(reference, rho_s, rho_t):
    """Solve a radius pair and check primal feasibility and the primal/dual gap.

    An optimal_inaccurate result is retained only when its interval passes
    the original acceptance checks. Later retries may improve that interval.
    """
    rhos = np.asarray([rho_s, rho_t], float)
    if not np.isfinite(rhos).all() or np.any(rhos <= 0):
        raise ValueError("The two-sided reference requires finite positive radii")
    start = perf_counter()
    model = reference["model"]
    model["source_radius"].value, model["target_radius"].value = map(float, rhos)
    cost, source, target = reference["cost"], reference["source"], reference["target"]
    problem = model["problem"]
    errors, best = [], None
    for attempt, retry in enumerate(reference["retries"], 1):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Solution may be inaccurate.*")
                problem.solve(**dict(reference["options"], **retry))
            if problem.status not in ("optimal", "optimal_inaccurate"):
                raise RuntimeError(problem.status)
            raw = np.asarray(model["plan"].value, float)
            mass_residual = abs(float(raw.sum()) - 1.)
            raw_kls = np.array([reverse_kl(source, raw.sum(1)),
                                reverse_kl(target, raw.sum(0))])
            if (not np.isfinite(raw).all() or mass_residual > CHECK or
                    raw.min() < -CHECK or np.max(raw_kls-rhos) > CHECK):
                raise RuntimeError("Raw primal feasibility residual")
            # Repair the primal and check an independently feasible dual.
            bounds = cone_bounds(model, cost, source, target, rhos, PAD,
                                 nominal=reference["nominal_plan"])
            if not 0 <= bounds["gap"] <= CHECK:
                raise RuntimeError(f"Primal-dual gap {bounds['gap']:g}")
            stats = problem.solver_stats
            row = dict(exact_value=(bounds["L"]+bounds["U"])/2,
                       exact_lower=bounds["L"], exact_upper=bounds["U"],
                       exact_gap=bounds["gap"], exact_source_kl=bounds["kl_g"],
                       exact_target_kl=bounds["kl_x"],
                       exact_mass_residual=mass_residual,
                       exact_status=problem.status, exact_certified=True,
                       exact_solver=stats.solver_name,
                       exact_iterations=stats.num_iters,
                       exact_solver_runtime=stats.solve_time,
                       exact_runtime=perf_counter()-start, exact_attempts=attempt,
                       failure="")
            for i, side in enumerate(("source", "target")):
                row[f"exact_{side}_kl_residual"] = row[f"exact_{side}_kl"]-rhos[i]
                row[f"exact_raw_{side}_kl_residual"] = raw_kls[i]-rhos[i]
                row[f"exact_{side}_constraint_residual"] = float(
                    np.max(abs(problem.constraints[i].violation())))
                row[f"lambda_{side}"] = max(0., float(problem.constraints[3+i].dual_value))
            row["exact_kl_residual"] = max(row["exact_source_kl_residual"],
                                            row["exact_target_kl_residual"])
            if problem.status == "optimal":
                return row
            if best is None or row["exact_gap"] < best["exact_gap"]:
                best = row
            errors.append("optimal_inaccurate, checked interval; retrying")
        except (cp.error.SolverError, RuntimeError, ValueError, TypeError) as exc:
            errors.append(str(exc))
    if best is not None:
        best.update(exact_runtime=perf_counter()-start, exact_attempts=len(reference["retries"]))
        return best
    return dict(exact_status="failed", exact_certified=False,
                failure="; ".join(errors), exact_runtime=perf_counter()-start,
                exact_attempts=len(reference["retries"]))


def solve_one_exact(model, rho):
    """Return the experiment's reference columns for a one-sided model dictionary."""
    start, before = perf_counter(), model["calls"]
    result = solve_one_sided_reference(model, rho)
    return dict(exact_value=result["V"], exact_lower=result["exact_lo"],
                exact_upper=result["exact_hi"], exact_gap=result["exact_gap"],
                exact_status=model["problem"].status, exact_certified=True,
                exact_source_kl=0., exact_target_kl=result["exact_kl"],
                exact_source_kl_residual=0., exact_target_kl_residual=result["exact_kl"]-rho,
                exact_row_residual=result["row_residual"],
                exact_runtime=perf_counter()-start, exact_attempts=model["calls"]-before)


def feasible_plan(pi, a, b, rhos, *, nominal=None):
    """Repair KL budgets by mixing with a plan whose marginals are a and b.

    A supplied balanced OT plan avoids the extra transport cost of the default
    independent coupling when repairing a nearly feasible cone solution.
    """
    nominal = np.outer(a, b) if nominal is None else np.asarray(nominal, float)
    if (nominal.shape != (len(a), len(b)) or not np.isfinite(nominal).all()
            or np.min(nominal) < 0
            or np.max(abs(nominal.sum(1)-a)) > 1e-11
            or np.max(abs(nominal.sum(0)-b)) > 1e-11):
        raise ValueError('Nominal plan must have marginals a and b')
    if pi is None or not np.isfinite(pi).all() or np.maximum(pi, 0).sum() <= 0:
        pi = nominal.copy()
    else:
        pi = np.maximum(pi, 0)
        pi = pi / pi.sum()
        # Fixed sides at zero budget are equalities, avoiding a degenerate cone.
        if any(r == 0 for r in rhos):
            ap = a if rhos[0] == 0 else pi.sum(1)
            bp = b if rhos[1] == 0 else pi.sum(0)
            pi = round_plan(pi, ap, bp)
    alpha = 1.
    for ref, marginal, rho in ((a, pi.sum(1), rhos[0]),
                               (b, pi.sum(0), rhos[1])):
        if rho > 0 and kl(ref, marginal) > rho:
            def budget_residual(t):
                return kl(ref, (1-t)*ref+t*marginal)-rho

            root = brentq(budget_residual, 0., 1., xtol=5e-15)
            alpha = min(alpha, max(0., root-1e-13))
    if alpha < 1.:
        pi = (1-alpha)*nominal+alpha*pi
    dp, dq = kl(a, pi.sum(1)), kl(b, pi.sum(0))
    if (
        not np.isfinite(pi).all()
        or np.min(pi) < 0
        or abs(pi.sum() - 1) > 1e-11
        or dp > rhos[0] + 1e-11
        or dq > rhos[1] + 1e-11
    ):
        raise RuntimeError('Primal feasibility verification failed')
    return pi, dp, dq


def cone_bounds(model, C, a, b, rhos, pad, *, nominal=None, equality_scales=None):
    """Check a log-formulation model's dual lower and feasible primal upper bound.

    If the first two equalities were scaled for conditioning, convert their
    duals back with equality_scales. The actual CVXPY constraints stay intact.

    Lagrangian lower bound for marginal duals alpha, beta < 0 and KL
    multipliers lambda >= 0, with eta = max_ij(-C_ij - alpha_i - beta_j):
      L = -eta + sum over KL sides of lambda*(1 + ref.log(-potential/lambda) - rho),
    while a fixed side (rho = 0) contributes -ref.potential. Any such duals
    give a valid bound, so solver inaccuracy only loosens L.
    """
    problem = model["problem"]
    con = problem.constraints
    source_dual = con[0].dual_value
    target_dual = con[1].dual_value
    if equality_scales is not None:
        source_dual = equality_scales[0]*source_dual
        target_dual = equality_scales[1]*target_dual
    alpha = np.asarray(source_dual, dtype=float).reshape(a.shape)
    beta = np.asarray(target_dual, dtype=float).reshape(b.shape)
    multipliers = [max(0., float(con[3 + i].dual_value)) for i in range(2)]
    if not np.isfinite(np.r_[alpha, beta, multipliers]).all():
        raise RuntimeError('Missing finite dual')
    # Keep KL-side potentials strictly negative so that the logarithm is defined.
    pots = []
    for potential, r in zip((alpha, beta), rhos):
        pots.append(potential if r == 0 else np.minimum(potential, -1e-15))
    alpha, beta = pots
    eta = float(np.max(-C - alpha[:, None] - beta[None, :]))
    L = -eta
    for ref, potential, lam, r in zip((a, b), pots, multipliers, rhos):
        if r == 0:
            L -= float(ref @ potential)
        elif lam > 0:
            L += lam * (1. + float(ref @ np.log(-potential / lam)) - r)
    L = max(float(C.min()) - pad, float(L) - pad)
    pi, kp, kq = feasible_plan(model["plan"].value, a, b, rhos, nominal=nominal)
    U = float(np.sum(C * pi)) + pad
    if not np.isfinite([L, U]).all() or L > U:
        raise RuntimeError('Invalid cone primal/dual interval')
    return dict(
        L=L,
        U=U,
        plan=pi,
        gap=U - L,
        kl_g=kp,
        kl_x=kq,
        solver_status=str(problem.status),
    )
