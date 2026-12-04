"""Two-sided reverse-KL penalties and instance-specific budget calibration.

Adapted from the original paper experiment. Calibration sees only penalty
responses; constrained reference solutions and multipliers are never inputs.
"""
import json
import warnings
from time import perf_counter

import cvxpy as cp
import numpy as np
from scipy.optimize import least_squares, minimize, minimize_scalar

from .kl_constrained_ot import (build_kl_model, CHECK, EXACT_OPTIONS, EXACT_RETRIES,
                                PAD, reverse_kl, validate)

TAUS = (1e-3, 1e-2, 1e-1, 1., 10.)
TARGETS = ((1e-4, 1e-4), (1e-3, 1e-3), (1e-2, 1e-2), (1e-1, 1e-1),
           (1e-3, 1e-2), (1e-2, 1e-3), (1e-2, 1e-1), (1e-1, 1e-2))
CAL_RTOL, CAL_ATOL = 1e-4, 2e-9
ZERO_TAU = 1e-10


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def build_penalty_model(cost, a, b, journal=None, context=None):
    """Build a reusable two-sided penalty problem and its ordinary state dict.

    Both nominal marginals must be positive for this log formulation. Every
    solve attempt is recorded in model["records"] and optionally in the journal.
    """
    C, source, target = validate(cost, a, b)
    model = {
        "cost": C, "source": source, "target": target,
        "journal": journal, "context": dict(context or {}),
        "calls": 0, "records": [],
    }
    start = perf_counter()
    base = build_kl_model(cost, a, b, normalize_cost=False, formulation="log")
    constraints = base["problem"].constraints
    penalties = cp.Parameter(2, nonneg=True)
    source_kl = constraints[3].args[0]
    target_kl = constraints[4].args[0]
    objective = base["problem"].objective.expr + penalties[0]*source_kl + penalties[1]*target_kl
    problem = cp.Problem(cp.Minimize(objective), constraints[:3])
    model["base"] = base
    model["penalties"] = penalties
    model["problem"] = problem
    model["setup_runtime"] = perf_counter()-start
    return model


def missing_json_number(value):
    """Keep a failed solver's nonfinite diagnostics as JSON null."""
    return None


def solve_penalty(model, taus, option_offset=0):
    """Solve at the two supplied penalties, keeping retries and certificates."""
    taus = np.asarray(taus, float)
    if taus.shape != (2,) or not np.isfinite(taus).all() or min(taus) < 0:
        raise ValueError("Both penalties must be finite and nonnegative")
    model["penalties"].value = taus
    errors = []
    # Same CLARABEL settings and retry options as the constrained references.
    choices = list(EXACT_RETRIES)
    choices = choices[option_offset:]+choices[:option_offset]
    for options in choices:
        model["calls"] += 1
        start = perf_counter()
        row = dict(model["context"], solve_index=model["calls"],
                   tau_source=float(taus[0]), tau_target=float(taus[1]),
                   retry_index=len(errors), solver_options=options,
                   accepted=False, failure="")
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Solution may be inaccurate.*")
                model["problem"].solve(**EXACT_OPTIONS, **options)
            row["solver_status"] = model["problem"].status
            if model["problem"].status not in ("optimal", "optimal_inaccurate"):
                raise RuntimeError(model["problem"].status)
            raw = np.asarray(model["base"]["plan"].value, float)
            mass_error = abs(float(raw.sum())-1.)
            if not np.isfinite(raw).all() or mass_error > CHECK or raw.min() < -CHECK:
                raise RuntimeError("Invalid primal mass/entries")
            plan = np.maximum(raw, 0.)
            plan /= plan.sum()
            p, q = plan.sum(1), plan.sum(0)
            div = np.array([reverse_kl(model["source"], p), reverse_kl(model["target"], q)])
            transport = float(np.sum(model["cost"]*plan))
            objective = transport + float(taus[taus > 0] @ div[taus > 0])
            # Same feasible-dual repair as cone_bounds; with penalties tau the
            # lower bound is -eta + sum_tau tau*(1 + ref.log(-potential/tau)).
            alpha = np.minimum(np.asarray(model["problem"].constraints[0].dual_value), -1e-14)
            beta = np.minimum(np.asarray(model["problem"].constraints[1].dual_value), -1e-14)
            eta = float(np.max(-model["cost"]-alpha[:, None]-beta[None, :]))
            lower = -eta-PAD
            for tau, ref, potential in zip(taus, (model["source"], model["target"]), (alpha, beta)):
                if tau > 0:
                    lower += tau*(1. + float(ref @ np.log(-potential/tau)))
            gap = objective + PAD-lower
            row.update(source_kl=float(div[0]), target_kl=float(div[1]),
                       transport_cost=transport, penalized_objective=objective,
                       penalty_lower=lower, penalty_upper=objective+PAD, penalty_gap=gap,
                       mass_residual=mass_error, source_marginal=p.tolist(), target_marginal=q.tolist(),
                       solver_iterations=model["problem"].solver_stats.num_iters,
                       solver_runtime=model["problem"].solver_stats.solve_time)
            if not np.isfinite(div).all() or not 0 <= gap <= CHECK:
                raise RuntimeError(f"Penalty gap/finite check: gap={gap:g}")
            row["accepted"] = True
            model["last_plan"] = plan
        except (cp.error.SolverError, RuntimeError, ValueError, TypeError) as exc:
            row["failure"] = str(exc)
            errors.append(str(exc))
        row["runtime"] = perf_counter()-start
        # A failed solve can contain inf/NaN diagnostics; preserve the failure
        # record as valid JSON (null), rather than losing it during logging.
        row = json.loads(json.dumps(row), parse_constant=missing_json_number)
        if model["journal"] is not None:
            model["journal"].write(json.dumps(row, allow_nan=False) + "\n")
            model["journal"].flush()
        model["records"].append(row)
        if row["accepted"]:
            return row
    raise RuntimeError("Penalty solve failed: " + "; ".join(errors))


def diagnostics(row, rhos):
    """Separate budget matching from the KKT check for an inactive side."""
    rhos = np.asarray(rhos)
    div = np.array([row["source_kl"], row["target_kl"]])
    taus = np.array([row["tau_source"], row["tau_target"]])
    error = div-rhos
    tolerance = CAL_ATOL+CAL_RTOL*rhos
    inactive = (taus <= ZERO_TAU) & (error < -tolerance)
    kkt_error = np.where(taus <= ZERO_TAU, np.maximum(error, 0.), abs(error))
    return dict(source_calibration_error=float(error[0]), target_calibration_error=float(error[1]),
                source_relative_error=float(error[0]/rhos[0]),
                target_relative_error=float(error[1]/rhos[1]),
                max_relative_error=float(np.max(abs(error)/rhos)),
                kkt_relative_error=float(np.max(kkt_error/rhos)),
                source_inactive=bool(inactive[0]), target_inactive=bool(inactive[1]),
                calibration_ok=bool(np.all(kkt_error <= tolerance)),
                budget_feasible_with_tolerance=bool(np.all(error <= tolerance)))


def best_budget_match(candidates, rhos):
    """Choose the first evaluated row with the smallest KKT budget error."""
    best = candidates[0]
    best_error = diagnostics(best, rhos)["kkt_relative_error"]
    for row in candidates[1:]:
        error = diagnostics(row, rhos)["kkt_relative_error"]
        if error < best_error:
            best = row
            best_error = error
    return best


def best_shared_match(candidates):
    """Choose the first evaluated row with the smallest shared search loss."""
    best = candidates[0]
    for row in candidates[1:]:
        if row["shared_search_loss"] < best["shared_search_loss"]:
            best = row
    return best


def calibrate_separate(model, rhos):
    """Maximize the Lagrangian dual through penalty-only responses.

    Its gradient is realized KL minus the prescribed budget. If necessary,
    refine the active-coordinate KL roots without consulting a hard solve.
    """
    start = perf_counter()
    rhos = np.asarray(rhos, float)
    if rhos.shape != (2,) or not np.isfinite(rhos).all() or np.any(rhos <= 0):
        raise ValueError("Calibration requires two finite positive budgets")
    candidates = []

    # Raising from the objective/residual returns the accepted row immediately.
    # These functions are not SciPy callbacks; StopIteration propagates outward.
    def evaluate(taus):
        row = solve_penalty(model, taus)
        candidates.append(row)
        if diagnostics(row, rhos)["calibration_ok"]:
            raise StopIteration(row)
        return row

    method = "penalty_dual_lbfgsb"
    try:
        first = evaluate([1., 1.])
        # Scale inferred only from this penalty solve; no constrained reference.
        scale_tau = np.sqrt(np.array([first["source_kl"], first["target_kl"]])/rhos)
        scale_tau = np.clip(scale_tau, 1e-5, 1e3)
        scale_value = float(scale_tau @ rhos)

        def objective(z):
            tau = np.maximum(z, 0.)*scale_tau
            row = evaluate(tau)
            div = np.array([row["source_kl"], row["target_kl"]])
            value = (tau @ rhos-row["penalized_objective"])/scale_value
            gradient = scale_tau*(rhos-div)/scale_value
            return value, gradient

        minimize(objective, np.ones(2), jac=True, method="L-BFGS-B",
                 bounds=[(0., None)]*2,
                 options=dict(maxiter=100, maxls=30, ftol=1e-13, gtol=1e-6))
        best = best_budget_match(candidates, rhos)
        # Refine positive active coordinates. Fixed finite-difference step avoids
        # trying to differentiate cone-solver noise at machine epsilon.
        active = np.array([best["tau_source"], best["tau_target"]]) > ZERO_TAU
        if active.any():
            method += "+log_kl_root"
            initial = np.array([best["tau_source"], best["tau_target"]])
            def residual(x):
                tau = np.zeros(2)
                tau[active] = np.exp(x)
                row = evaluate(tau)
                return np.log(np.maximum([row["source_kl"], row["target_kl"]], 1e-16)/rhos)[active]
            def jacobian(x):
                base = residual(x)
                columns = []
                for j in range(len(x)):
                    shifted = x+np.eye(len(x))[j]*.025
                    column = (residual(shifted)-base)/.025
                    columns.append(column)
                return np.column_stack(columns)
            least_squares(residual, np.log(np.maximum(initial[active], 1e-9)), jac=jacobian,
                          bounds=(np.log(1e-12), np.log(1e6)), max_nfev=60,
                          ftol=1e-10, xtol=1e-7, gtol=1e-7)
        chosen = best_budget_match(candidates, rhos)
        method += "+damped_kl_refinement"
        chosen = refine_kl(model, chosen, rhos)
    except StopIteration as match:
        chosen = match.value
    return calibration_result(model, chosen, rhos, start, method)


def refine_kl(model, initial, rhos):
    """Refine a located root with damped multiplicative penalty updates."""
    candidates, row = [initial], initial
    rhos = np.asarray(rhos)
    for iteration in range(32):
        if diagnostics(row, rhos)["calibration_ok"]:
            return row
        tau = np.array([row["tau_source"], row["tau_target"]])
        div = np.array([row["source_kl"], row["target_kl"]])
        # The local KL response is roughly inverse-quadratic at small budgets;
        # cap the step because cross-side coupling need not be negligible.
        tau *= np.exp(np.clip(.5*np.log(np.maximum(div, 1e-16)/rhos), -.05, .05))
        # Rotate only the existing retry options; tolerances remain unchanged.
        row = solve_penalty(model, tau, option_offset=iteration % 3)
        candidates.append(row)
    return best_budget_match(candidates, rhos)


def continue_calibration(model, previous, rhos):
    """Continue an unmatched search while retaining every call and runtime."""
    start = perf_counter()
    chosen = refine_kl(model, previous, rhos)
    result = calibration_result(model, chosen, rhos, start,
                                previous["calibration_method"]+"+damped_kl_refinement")
    result["calibration_runtime"] += previous["calibration_runtime"]
    result["calibration_setup_runtime"] += previous["calibration_setup_runtime"]
    return result


def calibrate_shared(model, rhos):
    """Search a shared penalty for the smallest summed relative KL error.

    Bracket adaptively, minimize in log(tau), and retain the best evaluated
    response. Failure to match is reported rather than called impossible.
    """
    start = perf_counter()
    rhos = np.asarray(rhos, float)
    if rhos.shape != (2,) or not np.isfinite(rhos).all() or np.any(rhos <= 0):
        raise ValueError("Calibration requires two finite positive budgets")
    candidates = []
    def objective(x):
        row = solve_penalty(model, [np.exp(x)]*2)
        error = np.array([row["source_kl"], row["target_kl"]])/rhos-1.
        row["shared_search_loss"] = float(error @ error)
        candidates.append(row)
        return row["shared_search_loss"]
    objective(0.)
    # Both divergences above/below targets delimit the useful search region.
    lo = hi = 0.
    while min(candidates[-1]["source_kl"]/rhos[0], candidates[-1]["target_kl"]/rhos[1]) < 1 and lo > -24:
        lo -= np.log(2.)
        objective(lo)
    objective(0.)
    while max(candidates[-1]["source_kl"]/rhos[0], candidates[-1]["target_kl"]/rhos[1]) > 1 and hi < 24:
        hi += np.log(2.)
        objective(hi)
    # Include one extra octave; this is a search interval, not a reachability test.
    minimize_scalar(objective, bounds=(lo-np.log(2.), hi+np.log(2.)), method="bounded",
                    options=dict(xatol=2e-5, maxiter=100))
    chosen = best_shared_match(candidates)
    return calibration_result(model, chosen, rhos, start, "shared_logtau_scalar_search")


def calibration_result(model, chosen, rhos, start, method):
    """Keep the chosen solve and attach calibration accuracy and timing."""
    result = {}
    for key, value in chosen.items():
        if key not in ("source_marginal", "target_marginal", "solver_options"):
            result[key] = value
    result["rho_source"] = float(rhos[0])
    result["rho_target"] = float(rhos[1])
    result["calibration_method"] = method
    result["num_penalty_solves"] = model["calls"]
    result["selected_solve_index"] = chosen["solve_index"]
    total_solve_runtime = 0
    for row in model["records"]:
        total_solve_runtime += row["runtime"]
    result["penalty_solve_runtime"] = total_solve_runtime
    result["calibration_setup_runtime"] = model["setup_runtime"]
    result["calibration_runtime"] = perf_counter()-start+model["setup_runtime"]
    result.update(diagnostics(chosen, rhos))
    return result
