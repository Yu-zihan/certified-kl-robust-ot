"""Fixed-source compatibility decisions using KL, Basic+, LV, and refinement.

The online pipeline receives only the supplied cost, nominal marginals, KL
budget, and threshold. It does not access clean labels or cached Exact results.
The optional reference dependencies are required for Exact refinement.
"""
from time import perf_counter

import numpy as np

from .lv_certificates import lv_certificate
from .kl_constrained_ot import (build_one_sided_reference,
                                solve_one_sided_reference, reverse_kl, PAD)
from .screening_bounds import kl_precheck, basic_bounds, tv_bounds, decide


METHODS = {
    "full": (),
    "kl": ("kl",),
    "basic": ("basic",),
    "lv": ("lv",),
    "kl_lv": ("kl", "lv"),
    "kl_basic": ("kl", "basic"),
    "kl_basic_lv": ("kl", "basic", "lv"),
}


def pipeline(method, C, a, b, rho, h, *, inner="sharp"):
    """Apply the selected screens, then independently refine unresolved cases.

    Basic+ combines the balanced-OT/Pinsker and TV lower bounds. Each stage
    runs only when earlier stages are inconclusive. Stage timers include the
    same bound construction and checks as the original CIFAR-10N pipeline;
    the total timer also includes independent Exact model construction.
    """
    start = perf_counter()
    result = {
        "method": method, "L": 0., "U": float(C.max()) + PAD,
        "terminal_stage": "exact", "certified": False,
        "screen_decision": "unresolved", "exact_needed": 0,
        "solver_calls": 0, "retries": 0, "exact_status": "not_called",
    }
    for stage in ("kl", "basic", "lv", "exact"):
        result[stage + "_seconds"] = 0.
        result[stage + "_reached"] = False
    result["inner_kl"] = np.nan
    result["outer_trusted_mass"] = np.nan
    result["inner_trusted_mass"] = np.nan

    # 1. Try the selected screens in order; stop as soon as a decision is proved.
    for stage in METHODS[method]:
        before = perf_counter()
        result[stage + "_reached"] = True
        if stage == "kl":
            bounds = kl_precheck(C, a, b, rho, h)
        elif stage == "basic":
            bounds = basic_bounds(C, a, b, rho)
            # Basic+ strengthens the existing balanced/Pinsker lower endpoint
            # with the existing TV endpoint; its feasible upper stays intact.
            bounds["L"] = max(bounds["L"], tv_bounds(C, a, b, rho)["L"])
        else:
            bounds = lv_certificate(C, a, b, rho_target=rho, inner=inner)
            result["inner_kl"] = reverse_kl(b, bounds["inner"]["plan"].sum(0))
            result["outer_trusted_mass"] = float(bounds["outer"]["target_ball"]["lower"].sum())
            result["inner_trusted_mass"] = float(bounds["inner"]["target_ball"]["lower"].sum())
        # Intersect the new interval with all earlier screening intervals.
        result["L"] = max(result["L"], bounds["L"])
        result["U"] = min(result["U"], bounds["U"])
        decision = decide(result["L"], result["U"], h)
        result[stage + "_seconds"] = perf_counter() - before
        if decision != "unresolved":
            result["certified"] = True
            result["terminal_stage"] = stage
            result["screen_decision"] = decision
            break
    result["width"] = result["U"] - result["L"]
    result["decision"] = result["screen_decision"]
    for key in ("V", "exact_lo", "exact_hi", "exact_gap", "exact_kl", "row_residual", "lambda_star"):
        result[key] = np.nan
    # 2. If the screens are inconclusive, solve the original KL constraints.
    if not result["certified"]:
        before = perf_counter()
        result["exact_reached"] = True
        model = build_one_sided_reference(C, a, b, allow_zero_target=True)
        reference = solve_one_sided_reference(model, rho)
        result.update(reference)
        result["exact_needed"] = 1
        result["solver_calls"] = model["calls"]
        result["retries"] = model["retries"]
        result["exact_status"] = "optimal_checked"
        result["decision"] = decide(reference["exact_lo"], reference["exact_hi"], h)
        if method == "full":
            result["L"] = reference["exact_lo"]
            result["U"] = reference["exact_hi"]
            result["width"] = reference["exact_gap"]
        result["exact_seconds"] = perf_counter() - before
    result["runtime"] = perf_counter() - start
    return result
