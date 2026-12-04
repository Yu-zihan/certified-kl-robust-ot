"""Run the supplemental support-size comparison of balanced and KL-constrained OT.

Read main() for options, run() for the schedule, and timed_solve() for one call.
The default action only checks the saved support-size records.
"""
import argparse
import gc
import hashlib
import json
import platform
import shutil
import warnings
from pathlib import Path
from time import perf_counter

import clarabel
import cvxpy as cp
import numpy as np
import ot
import pandas as pd
import scipy
from threadpoolctl import threadpool_limits, threadpool_info

from experiments.common import (DATA, ROOT, check_intro, fresh_directory,
                                make_instance, output_directory, source_hashes)
from src.kl_constrained_ot import CHECK, PAD, reverse_kl, build_kl_model, cone_bounds
from src.balanced_ot import round_plan

SAVED = DATA / "intro" / "scaling"
METHODS = ("ot_network_simplex", "ot_clarabel", "rot_clarabel")
TOL = 2e-10


def instance(family, k, seed, sample_count=1280):
    x, y, C, a, b = make_instance(family, k, seed, 64., sample_count)
    C = np.ascontiguousarray(C)
    return dict(x=x, y=y, cost=C, a=a, b=b,
                cost_sha256=hashlib.sha256(C.tobytes()).hexdigest())


def _lp_check(C, a, b, plan, log):
    """Interval for a network-simplex solve: shifted dual lower, rounded-plan upper."""
    if log.get("warning"):
        raise RuntimeError(log["warning"])
    f, g = np.asarray(log["u"]), np.asarray(log["v"])
    f = f-max(0., float(np.max(f[:, None]+g[None, :]-C)))
    lower = float(a@f+b@g)-PAD
    feasible = round_plan(plan, a, b)
    upper = float(np.sum(C*feasible))+PAD
    return dict(lower=lower, upper=upper, gap=upper-lower,
                source_kl=reverse_kl(a, feasible.sum(1)), target_kl=reverse_kl(b, feasible.sum(0)))


def timed_solve(method, data, rho=.01, time_limit=60., retry_options=None, max_iter=700,
                scale_marginal_equalities=False):
    """Time model setup, compilation, retries and independent numerical checks.

    Record setup, solve and validation clocks separately. All methods use
    one solver thread, no warm start, and no entropy term.
    """
    C, a, b = data["cost"], data["a"], data["b"]
    gc.collect()                         # Collection itself is outside timing.
    was_enabled = gc.isenabled()
    gc.disable()
    start = perf_counter()
    row = dict(method=method, rho_source=rho if method == "rot_clarabel" else 0.,
               rho_target=rho if method == "rot_clarabel" else 0.,
               certified=False, status="failed", failure="", attempts=0,
               setup_runtime=0., solve_wall_runtime=0., solver_runtime=0.,
               compilation_runtime=0., validation_runtime=0.)
    attempts = []
    try:
        if method == "ot_network_simplex":
            ts = perf_counter()
            plan, log = ot.emd(a, b, C, numItermax=1_000_000, numThreads=1, log=True)
            row["solve_wall_runtime"] = perf_counter()-ts
            # POT does not expose an internal solve clock; leave it unavailable.
            row["solver_runtime"] = None
            row["attempts"] = 1
            tv = perf_counter()
            ref = _lp_check(C, a, b, plan, log)
            row["validation_runtime"] = perf_counter()-tv
            raw_status = "optimal" if not log.get("warning") else str(log["warning"])
            attempts.append(dict(attempt=1, raw_status=raw_status,
                                 solve_wall_runtime=row["solve_wall_runtime"], gap=ref["gap"]))
        else:
            fixed = method == "ot_clarabel"
            model = build_kl_model(C, a, b, normalize_cost=False, formulation="log",
                              fixed_marginals=(fixed, fixed))
            model["source_radius"].value = model["target_radius"].value = rho
            scales = (1 / float(a.max()), 1 / float(b.max())) if scale_marginal_equalities else (1., 1.)
            if scale_marginal_equalities:
                # Equivalent equalities only: neither costs nor budgets change.
                cons = model["problem"].constraints
                scaled = [scale*(con.args[0]-con.args[1]) == 0 for scale, con in zip(scales, cons[:2])]
                model["problem"] = cp.Problem(model["problem"].objective, scaled+cons[2:])
            rhos = (0., 0.) if fixed else (rho, rho)
            row["setup_runtime"] = perf_counter()-start
            ref = None
            options_list = retry_options if retry_options is not None else (
                {}, {"max_step_fraction": .9}, {"equilibrate_enable": False})
            for index, options in enumerate(options_list, 1):
                remaining = time_limit-(perf_counter()-start)
                if remaining <= 0:
                    raise TimeoutError("per-call wall-time allowance exhausted")
                row["attempts"] = index
                attempt = dict(attempt=index, options=options)
                ts = perf_counter()
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        model["problem"].solve(solver="CLARABEL", warm_start=False, max_iter=max_iter,
                                         max_threads=1, time_limit=remaining,
                                         tol_gap_abs=TOL, tol_gap_rel=TOL, tol_feas=TOL, **options)
                    attempt["warnings"] = sorted(set(str(w.message) for w in caught))
                    attempt["raw_status"] = model["problem"].status
                    attempt["iterations"] = model["problem"].solver_stats.num_iters
                    attempt["solve_wall_runtime"] = perf_counter()-ts
                    row["solve_wall_runtime"] += attempt["solve_wall_runtime"]
                    row["solver_runtime"] += model["problem"].solver_stats.solve_time or 0.
                    row["compilation_runtime"] += model["problem"].compilation_time or 0.
                    tv = perf_counter()
                    if model["problem"].status not in ("optimal", "optimal_inaccurate", "user_limit"):
                        raise RuntimeError(f"CLARABEL returned {model['problem'].status}")
                    raw = np.asarray(model["plan"].value)
                    mass_error = abs(float(raw.sum())-1.)
                    attempt.update(raw_mass=float(raw.sum()), raw_mass_residual=mass_error,
                                   raw_min=float(raw.min()), raw_max=float(raw.max()),
                                   raw_finite=bool(np.isfinite(raw).all()))
                    if not np.isfinite(raw).all() or raw.sum() <= 0:
                        raise RuntimeError("nonfinite or zero-mass raw plan")
                    raw_kls = [reverse_kl(a, raw.sum(1)), reverse_kl(b, raw.sum(0))]
                    if fixed:
                        residual = max(np.max(abs(raw.sum(1)-a)), np.max(abs(raw.sum(0)-b)))
                    else:
                        residual = max(np.asarray(raw_kls)-rho)
                    attempt.update(raw_source_kl=raw_kls[0], raw_target_kl=raw_kls[1],
                                   raw_constraint_residual=float(residual),
                                   raw_primal_within_tolerance=bool(mass_error <= CHECK and
                                                                   raw.min() >= -CHECK and residual <= CHECK))
                    # Acceptance uses the same final feasible primal/dual gap
                    # for every method. Raw residuals remain visible diagnostics.
                    # Convert scaled equality duals back to the original units.
                    equality_scales = None
                    if scale_marginal_equalities:
                        equality_scales = scales
                    ref0 = cone_bounds(model, C, a, b, rhos, PAD,
                                       equality_scales=equality_scales)
                    ref0 = dict(lower=ref0["L"], upper=ref0["U"], gap=ref0["gap"],
                                source_kl=ref0["kl_g"], target_kl=ref0["kl_x"])
                    attempt["gap"] = ref0["gap"]
                    if not 0 <= ref0["gap"] <= CHECK:
                        raise RuntimeError(f"uncertified gap {ref0['gap']:g}")
                    ref = ref0
                    raw_status = model["problem"].status
                    row["raw_primal_within_tolerance"] = attempt["raw_primal_within_tolerance"]
                except (cp.error.SolverError, RuntimeError, ValueError, TypeError) as exc:
                    if "solve_wall_runtime" not in attempt:
                        attempt["solve_wall_runtime"] = perf_counter()-ts
                        row["solve_wall_runtime"] += attempt["solve_wall_runtime"]
                        tv = perf_counter()
                    attempt["failure"] = str(exc)
                row["validation_runtime"] += perf_counter()-tv
                attempts.append(attempt)
                if ref is not None:
                    break
            if ref is None:
                raise RuntimeError("; ".join(a.get("failure", "unknown") for a in attempts))
        if not 0 <= ref["gap"] <= CHECK:
            raise RuntimeError(f"invalid objective interval: {ref['gap']:g}")
        row.update(ref, value=(ref["lower"]+ref["upper"])/2,
                   status=raw_status, certified=True)
    except (cp.error.SolverError, RuntimeError, ValueError, TypeError, TimeoutError) as exc:
        row["failure"] = str(exc)
    finally:
        row["runtime"] = perf_counter()-start
        if was_enabled:
            gc.enable()
    row["runtime_before_validation"] = row["setup_runtime"]+row["solve_wall_runtime"]
    row["attempts"] = len(attempts)
    row["attempt_log"] = attempts
    return row


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def missing_json_number(value):
    return None


def safe_json(data):
    return json.loads(json.dumps(data), parse_constant=missing_json_number)


def summarize(rows, out):
    raw = pd.DataFrame([{k: v for k, v in row.items() if k != "attempt_log"} for row in rows])
    raw.to_csv(out / "raw.csv", index=False, float_format="%.17g")
    # Collapse repeated cold runs BEFORE aggregating independent seeds.
    per_seed = []
    for key, g in raw.groupby(["family", "K", "seed", "method"], sort=False):
        good = g[g.certified]
        complete = len(good) == len(g)
        row = dict(zip(["family", "K", "seed", "method"], key))
        row.update(complete=complete, n_attempted=len(g), n_certified=len(good),
                   runtime=float(good.runtime.median()) if len(good) else None,
                   runtime_before_validation=float(good.runtime_before_validation.median()) if len(good) else None,
                   solver_runtime=float(good.solver_runtime.median()) if good.solver_runtime.notna().any() else None,
                   validation_runtime=float(good.validation_runtime.median()) if len(good) else None,
                   maximum_gap=float(good.gap.max()) if len(good) else None,
                   termination_runtime_median=float(g.runtime.median()))
        per_seed.append(row)
    per_seed = pd.DataFrame(per_seed)
    per_seed.to_csv(out / "per_seed.csv", index=False, float_format="%.17g")
    summary = []
    for key, g in per_seed.groupby(["family", "K", "method"], sort=False):
        good = g[g.complete]
        row = dict(zip(["family", "K", "method"], key))
        row.update(n_seeds=len(g), n_complete_seeds=len(good),
                   all_certified=bool(g.complete.all()), transport_variables=int(key[1])**2)
        for metric in ("runtime", "runtime_before_validation", "solver_runtime", "validation_runtime"):
            for tag, q in (("q25", .25), ("median", .5), ("q75", .75)):
                values = good[metric].dropna()
                row[f"{metric}_{tag}"] = float(values.quantile(q)) if len(values) else None
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.17g")
    complete = per_seed[per_seed.complete].pivot(index=["family", "K", "seed"], columns="method", values="runtime")
    paired = complete.reset_index()
    if "rot_clarabel" in paired:
        for method in ("ot_network_simplex", "ot_clarabel"):
            if method in paired:
                paired["rot_over_"+method] = paired.rot_clarabel/paired[method]
    paired.to_csv(out / "paired_ratios.csv", index=False, float_format="%.17g")
    return raw, summary


def recover(args):
    """Recover unverified solves and include every failed attempt in total time."""
    out = output_directory(args.out)
    config = json.loads((out / "config.json").read_text())
    rows = [json.loads(line) for line in (out / "raw.jsonl").read_text().splitlines()]
    if all(row["certified"] for row in rows):
        print("All scheduled solves already verified; no recovery needed.")
        return
    options = json.loads(args.recovery_options)
    options_list = options if isinstance(options, list) else [options]
    protocol = dict(options=options, max_iter=args.recovery_max_iter,
                    requested_allowance=args.recovery_allowance,
                    scale_marginal_equalities=args.scale_marginal_equalities,
                    checked_gap_tolerance=CHECK, solver_tolerance=TOL,
                    policy="Run only after initial retries fail; add all initial and recovery elapsed times")
    archive = out / "before_recovery"
    archive.mkdir(exist_ok=True)
    for name in ("raw.jsonl", "raw.csv", "config.json", "environment.json", "summary.csv",
                 "per_seed.csv", "paired_ratios.csv", "validation.json", "uncertified.csv"):
        if (out / name).exists() and not (archive / name).exists():
            shutil.copy2(out / name, archive / name)
    # Always merge from the original invocation, including after interruption.
    rows = [json.loads(line) for line in (archive / "raw.jsonl").read_text().splitlines()]
    protocols = config.get("recovery_protocols", [config["recovery"]] if "recovery" in config else [])
    if protocol not in protocols:
        protocols.append(protocol)
    config.setdefault("recovery", protocol)
    config["recovery_protocols"] = protocols
    save_json(out / "config.json", config)
    keys = ("family", "K", "seed", "repeat", "method")
    def record_key(row):
        return tuple(row[name] for name in keys)
    journal_path = out / "recovery.jsonl"
    recovered = {}
    if journal_path.exists():
        for row in map(json.loads, journal_path.read_text().splitlines()):
            recovered.setdefault(record_key(row), []).append(row)
    start = perf_counter()
    with threadpool_limits(limits=1), journal_path.open("a") as journal:
        warm = instance("shifted_gaussian", 20, 999, config["sample_count"])
        warmup = timed_solve("rot_clarabel", warm, config["rho"], args.recovery_allowance,
                            retry_options=options_list, max_iter=args.recovery_max_iter,
                            scale_marginal_equalities=args.scale_marginal_equalities)
        save_json(out / "recovery_warmup.json", safe_json(warmup))
        for old in rows:
            if old["certified"] or (record_key(old) in recovered and recovered[record_key(old)][-1]["certified"]):
                continue
            saved = np.load(out / "instances" / f"{old['family']}_K{old['K']}_seed{old['seed']}.npz")
            data = {name: saved[name] for name in ("cost", "a", "b")}
            assert hashlib.sha256(data["cost"].tobytes()).hexdigest() == old["cost_sha256"]
            print(f"Recovery {old['family']} K={old['K']} seed={old['seed']}: starting", flush=True)
            new = timed_solve(old["method"], data, config["rho"], args.recovery_allowance,
                              retry_options=options_list, max_iter=args.recovery_max_iter,
                              scale_marginal_equalities=args.scale_marginal_equalities)
            new.update({name: old[name] for name in keys})
            new["recovery_protocol"] = protocol
            new = safe_json(new)
            journal.write(json.dumps(new, allow_nan=False)+"\n")
            journal.flush()
            recovered.setdefault(record_key(old), []).append(new)
            print(f"Recovery {old['family']} K={old['K']} seed={old['seed']}: "
                  f"verified={new['certified']}, gap={new.get('gap')}, "
                  f"additional={new['runtime']:.2f}s", flush=True)
    total_fields = ("runtime", "runtime_before_validation", "setup_runtime", "solve_wall_runtime",
                    "solver_runtime", "compilation_runtime", "validation_runtime")
    final = []
    for old in rows:
        if old["certified"] or record_key(old) not in recovered:
            final.append(old)
            continue
        retries = recovered[record_key(old)]
        new = retries[-1]
        row = {**old, **new}
        for name in total_fields:
            values = [part[name] for part in [old]+retries]
            row[name] = sum(values) if all(value is not None for value in values) else None
        row.update(initial_runtime=old["runtime"], recovery_runtime=sum(r["runtime"] for r in retries),
                   initial_failure=old["failure"], recovered=bool(new["certified"]))
        stages = [("initial", old)]+[(f"recovery_{i}", retry) for i, retry in enumerate(retries, 1)]
        row["attempt_log"] = [{**attempt, "stage": stage,
                               "scale_marginal_equalities": source.get("recovery_protocol", {}).get("scale_marginal_equalities", False)}
                              for stage, source in stages for attempt in source["attempt_log"]]
        for index, attempt in enumerate(row["attempt_log"], 1):
            attempt["attempt"] = index
        row["attempts"] = len(row["attempt_log"])
        final.append(row)
    temporary = out / "raw.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row, allow_nan=False)+"\n" for row in final))
    temporary.replace(out / "raw.jsonl")
    summarize(final, out)
    save_json(out / "recovery_run.json", dict(elapsed=perf_counter()-start,
              attempted=sum(len(retries) for retries in recovered.values()),
              recovered=sum(retries[-1]["certified"] for retries in recovered.values()),
              all_scheduled_solves_verified=all(row["certified"] for row in final)))


def run(args):
    if args.recover:
        recover(args)
        return
    # 1. Prepare a fresh output and record the unchanged experiment design.
    out = output_directory(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty --out directory for a fresh computation")
    out.mkdir(parents=True, exist_ok=True)
    (out / "instances").mkdir(exist_ok=True)
    hashes = source_hashes()
    config = dict(families=args.families, sizes=args.sizes, seeds=args.seeds, rho=args.rho,
                  sample_count=1280, cost_divisor=64., methods=METHODS,
                  repetition_rule="3 fresh solves per instance/method for K<=160; 1 otherwise",
                  solver_tolerance=TOL, checked_gap_tolerance=CHECK, solver_max_iter=700,
                  requested_allowance=args.allowance,
                  allowance_policy="soft allowance, may overrun one solver iteration; actual elapsed retained",
                  unit_mass=True, orientation="KL(reference || adjusted)", transport_entropy=0.,
                  threads=1, warm_start=False, timing="model setup + first compilation + solve/retries + verification",
                  scale_marginal_equalities=args.scale_marginal_equalities,
                  equality_scale_rule="1/max(nominal marginal); no change to cost or budgets",
                  excluded="imports, one untimed warm-up, data generation, I/O, GC between runs, plotting",
                  reused_source_hashes=hashes)
    config = json.loads(json.dumps(config))
    save_json(out / "config.json", config)
    rows = []
    done = {(r["family"], r["K"], r["seed"], r["repeat"], r["method"]) for r in rows}
    start = perf_counter()
    with threadpool_limits(limits=1):
        save_json(out / "environment.json", dict(platform=platform.platform(), machine=platform.machine(),
                   python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                   cvxpy=cp.__version__, clarabel=clarabel.__version__, POT=ot.__version__,
                   threadpools=threadpool_info()))
        # 2. Discard one independent warmup before timing the fixed schedule.
        warmup = instance("shifted_gaussian", 20, 999, config["sample_count"])
        warm_rows = [timed_solve(method, warmup, args.rho, args.allowance,
                                  scale_marginal_equalities=args.scale_marginal_equalities) for method in METHODS]
        save_json(out / "warmup.json", safe_json(warm_rows))
        with (out / "raw.jsonl").open("a") as journal:
            # Interleave families at each K; Latin-cycle method order across seeds/repeats.
            for k in args.sizes:
                for family_id, family in enumerate(args.families):
                    for seed in args.seeds:
                        data = instance(family, k, seed, config["sample_count"])
                        name = f"{family}_K{k}_seed{seed}"
                        np.savez_compressed(out / "instances" / f"{name}.npz",
                                            **{key: data[key] for key in ("x", "y", "cost", "a", "b")})
                        repeats = 3 if k <= 160 else 1
                        for repeat in range(repeats):
                            order = np.roll(np.array(METHODS), (family_id+seed+repeat) % 3)
                            for position, method in enumerate(order):
                                key = (family, k, seed, repeat, str(method))
                                if key in done:
                                    continue
                                result = timed_solve(str(method), data, args.rho, args.allowance,
                                                     scale_marginal_equalities=args.scale_marginal_equalities)
                                result.update(family=family, K=k, seed=seed, repeat=repeat,
                                              method_order=position, cost_sha256=data["cost_sha256"],
                                              cost_divisor=64., transport_variables=k*k)
                                result = safe_json(result)
                                journal.write(json.dumps(result, allow_nan=False)+"\n")
                                journal.flush()
                                rows.append(result)
                                done.add(key)
                    raw, summary = summarize(rows, out)
                    selected = raw[(raw.family == family) & (raw.K == k)]
                    print(f"K={k} {family}: certified={selected.groupby('method').certified.sum().to_dict()}; "
                          f"elapsed={perf_counter()-start:.1f}s", flush=True)
    # 3. Save acceptance information; retry failures under the original policy.
    current = source_hashes()
    assert all(current[name] == hashes[name] for name in current)
    save_json(out / "run.json", dict(rows=len(rows), elapsed=perf_counter()-start,
                                      reused_solver_sources_unchanged=True))
    if not all(row["certified"] for row in rows):
        # One deterministic fallback policy for every instance, with cumulative
        # timing. No selection by family, size, seed, or the desired OT value.
        args.scale_marginal_equalities = False
        args.recovery_options = '[{}, {"max_step_fraction":0.9}, {"equilibrate_enable":false}]'
        args.recovery_max_iter, args.recovery_allowance = 700, 30.
        recover(args)
        args.recovery_options = '{"min_switch_step_length":0.01,"min_terminate_step_length":1e-8}'
        args.recovery_max_iter, args.recovery_allowance = 1200, 600.
        recover(args)
        finished = [json.loads(line) for line in (out / "raw.jsonl").read_text().splitlines()]
        if not all(row["certified"] for row in finished):
            raise RuntimeError("Some solves remain unverified; inspect recovery.jsonl before plotting")


def check(source=SAVED):
    return check_intro("scaling", source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("check", "run", "plots"), default="check")
    parser.add_argument("--data", type=Path, default=SAVED)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 40, 80, 160, 320, 640])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--families", nargs="+", default=["shifted_gaussian", "gaussian_mixture"])
    parser.add_argument("--rho", type=float, default=.01)
    parser.add_argument("--allowance", type=float, default=30.)
    parser.add_argument("--limit", type=int, help="Partial run: first size and up to five selected seeds")
    parser.add_argument("--recover", action="store_true", help="Retry failed solves and retain all elapsed times")
    parser.add_argument("--recovery-allowance", type=float, default=600.)
    parser.add_argument("--recovery-max-iter", type=int, default=1200)
    parser.add_argument("--recovery-options", default='{"min_switch_step_length":0.01,"min_terminate_step_length":1e-8}')
    parser.add_argument("--scale-marginal-equalities", action="store_true", default=True,
                        help="Equivalent equality preconditioning (default)")
    parser.add_argument("--unscaled-equalities", action="store_false", dest="scale_marginal_equalities")
    args = parser.parse_args()
    if args.limit is not None and (args.limit <= 0 or args.action != "run"):
        parser.error("--limit must be positive and is only valid with run")
    if args.action == "check":
        if args.out is not None or args.recover:
            parser.error("check is read-only; it accepts no --out or --recover")
        print(json.dumps(check(args.data), indent=2))
    elif args.action == "plots":
        from experiments.solver_scaling.plot import plot
        plot(args.data, fresh_directory(args.out, args.data))
    else:
        if args.out is None:
            parser.error("run requires --out")
        if args.data.resolve() != SAVED.resolve():
            parser.error("run uses the seeded design; --data is only for check or plots")
        if args.limit is not None:
            args.sizes = args.sizes[:1]
            args.seeds = args.seeds[:min(args.limit, 5)]
        run(args)


if __name__ == "__main__":
    main()
