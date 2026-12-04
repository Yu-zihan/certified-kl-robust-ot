"""Compare fixed penalties and calibrated reverse-KL penalties.

The default action checks saved records. run() schedules the original designs,
while run_instance() calls the existing penalty and constrained OT modules.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.common import (DATA, check_intro, fresh_directory, make_instance,
                                output_directory, source_hashes)
from src.penalty_calibration import (TAUS, TARGETS, CAL_RTOL, CAL_ATOL,
    build_penalty_model, solve_penalty, calibrate_separate, calibrate_shared, write_json)
from src.kl_constrained_ot import (build_two_sided_reference,
                                   solve_two_sided_reference)

SAVED = DATA / "intro" / "penalty"


def scalar_record(row):
    return {k: v for k, v in row.items()
            if k not in ("source_marginal", "target_marginal", "solver_options")}


def run_instance(out, family, k, seed, cost_divisor, sample_count):
    key = f"{family}_K{k}_seed{seed}"
    checkpoint = out / "checkpoints" / f"{key}.json"
    x, y, cost, a, b = make_instance(family, k, seed, cost_divisor, sample_count)
    np.savez_compressed(out / "instances" / f"{key}.npz", x=x, y=y, cost=cost, a=a, b=b)
    base = dict(instance=key, family=family, K=k, seed=seed, cost_divisor=cost_divisor,
                cost_sha256=hashlib.sha256(cost.tobytes()).hexdigest())
    selection = out / "selections" / f"{key}.json"
    results = dict(fixed=[], separate=[], shared=[])
    # Append preserves even attempts from a previously interrupted instance.
    run_id = uuid4().hex[:12]
    with (out / "penalty_solves" / f"{key}.jsonl").open("a") as journal:
        context = dict(base, experiment="A", calibration_id=f"{run_id}_A")
        penalty_model = build_penalty_model(cost, a, b, journal, context)
        for tau in TAUS:
            before = penalty_model["calls"]
            start = perf_counter()
            row = scalar_record(solve_penalty(penalty_model, [tau, tau]))
            row.update(tau=tau, num_penalty_solves=penalty_model["calls"]-before,
                       total_runtime=perf_counter()-start + (penalty_model["setup_runtime"] if before == 0 else 0.))
            results["fixed"].append(row)
        for index, rhos in enumerate(TARGETS):
            context = dict(base, experiment="B", rho_source=rhos[0], rho_target=rhos[1],
                           calibration_id=f"{run_id}_B{index}")
            penalty_model = build_penalty_model(cost, a, b, journal, context)
            results["separate"].append(calibrate_separate(penalty_model, rhos))
        # Small ablation: 2 families x K=20 x 5 seeds x 2 targets = 20 pairs.
        if k == 20 and seed in range(5):
            for index, rhos in enumerate(((.01, .01), (.01, .1))):
                context = dict(base, experiment="C", rho_source=rhos[0], rho_target=rhos[1],
                               calibration_id=f"{run_id}_C{index}")
                penalty_model = build_penalty_model(cost, a, b, journal, context)
                results["shared"].append(calibrate_shared(penalty_model, rhos))
    # Selected penalties are persisted BEFORE constructing any hard model.
    write_json(selection, results)

    setup_start = perf_counter()
    reference = build_two_sided_reference(cost, a, b)
    setup_time = perf_counter()-setup_start
    for row in results["separate"]:
        rhos = np.array([row["rho_source"], row["rho_target"]])
        exact = solve_two_sided_reference(reference, *rhos)
        # Deliberately omit constrained duals: they never enter calibration.
        exact.pop("lambda_source", None)
        exact.pop("lambda_target", None)
        row.update(exact, balanced_ot=reference["balanced_cost"], exact_setup_runtime=setup_time)
        if exact["exact_certified"]:
            row["transport_objective_difference"] = row["transport_cost"]-exact["exact_value"]
            tau = np.array([row["tau_source"], row["tau_target"]])
            row["penalty_lagrangian_lower"] = row["penalty_lower"]-float(tau @ rhos)
    write_json(checkpoint, results)
    return results


def save_tables(out, records):
    """Aggregate completed instances and keep every solve in its JSONL journal."""
    names = dict(fixed="fixed_penalty_raw.csv", separate="calibration_raw.csv", shared="shared_raw.csv")
    frames = {}
    for kind, filename in names.items():
        frames[kind] = pd.DataFrame([r for result in records for r in result[kind]])
        frames[kind].to_csv(out / filename, index=False, float_format="%.17g")
    b = frames["separate"]
    summary = b.groupby(["rho_source", "rho_target"], sort=False).agg(
        n=("instance", "size"), median_tau_source=("tau_source", "median"),
        median_tau_target=("tau_target", "median"),
        median_calibration_error=("max_relative_error", "median"),
        maximum_calibration_error=("max_relative_error", "max"),
        median_num_solves=("num_penalty_solves", "median"),
        median_runtime=("calibration_runtime", "median"),
        total_runtime=("calibration_runtime", "sum"),
        calibration_successes=("calibration_ok", "sum"),
        source_inactive=("source_inactive", "sum"), target_inactive=("target_inactive", "sum"),
        exact_certified=("exact_certified", "sum"),
        median_objective_difference=("transport_objective_difference", "median"))
    summary.to_csv(out / "summary.csv", float_format="%.17g")
    if not frames["shared"].empty:
        keys = ["instance", "family", "K", "seed", "rho_source", "rho_target", "cost_sha256"]
        columns = keys + ["tau_source", "tau_target", "source_kl", "target_kl", "max_relative_error",
                          "calibration_ok", "num_penalty_solves", "calibration_runtime"]
        paired = frames["shared"][columns].merge(b[columns], on=keys, validate="one_to_one",
                                                suffixes=("_shared", "_separate"))
        paired.to_csv(out / "ablation_raw.csv", index=False, float_format="%.17g")
        paired.groupby(["rho_source", "rho_target"]).agg(
            n=("instance", "size"),
            shared_median_error=("max_relative_error_shared", "median"),
            separate_median_error=("max_relative_error_separate", "median"),
            shared_median_solves=("num_penalty_solves_shared", "median"),
            separate_median_solves=("num_penalty_solves_separate", "median"),
            shared_median_runtime=("calibration_runtime_shared", "median"),
            separate_median_runtime=("calibration_runtime_separate", "median")
        ).to_csv(out / "ablation_summary.csv", float_format="%.17g")
    return frames


def run(args):
    # 1. Prepare a fresh output and record the seeded support design.
    out = output_directory(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty --out directory for a fresh computation")
    out.mkdir(parents=True, exist_ok=True)
    for directory in ("instances", "penalty_solves", "selections", "checkpoints"):
        (out / directory).mkdir(exist_ok=True)
    hashes = source_hashes()
    config = dict(version=1, families=args.families, sizes=args.sizes, seeds=args.seeds,
                  cost_divisor=64., sample_count=max(40, max(args.sizes)), taus=TAUS,
                  target_budgets=TARGETS, calibration_rtol=CAL_RTOL, calibration_atol=CAL_ATOL,
                  solver="CLARABEL", solver_tolerance=2e-10, solver_max_iter=700,
                  orientation="KL(reference || adjusted)", unit_mass=True, transport_entropy=0.,
                  calibration_reference_access=False, reused_source_hashes=hashes)
    config = json.loads(json.dumps(config))
    write_json(out / "config.json", config)
    start, records = perf_counter(), []
    # 2. Solve each design with the existing calibration and OT modules.
    with threadpool_limits(limits=1):
        for family in args.families:
            for k in args.sizes:
                for seed in args.seeds:
                    result = run_instance(out, family, k, seed, 64., config["sample_count"])
                    records.append(result)
                frames = save_tables(out, records)
                failed = int((~frames["separate"].calibration_ok).sum())
                print(f"{family} K={k}: {len(records)} instances; calibration failures={failed}; "
                      f"elapsed={perf_counter()-start:.1f}s", flush=True)
    # 3. Confirm source provenance and save completion information.
    if source_hashes() != hashes:
        raise RuntimeError("Shared solver or input generator changed during computation")
    write_json(out / "run.json", dict(instances=len(records),
        elapsed_runtime=perf_counter()-start, reused_sources_unchanged=True))


def check(source=SAVED):
    return check_intro("penalty", source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("check", "run", "plots"), default="check")
    parser.add_argument("--data", type=Path, default=SAVED)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--families", nargs="+", default=["shifted_gaussian", "gaussian_mixture"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[5, 10, 20, 40])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    parser.add_argument("--limit", type=int, help="Partial run: first size and up to five selected seeds")
    args = parser.parse_args()
    if args.limit is not None and (args.limit <= 0 or args.action != "run"):
        parser.error("--limit must be positive and is only valid with run")
    if args.action == "check":
        if args.out is not None:
            parser.error("check is read-only and accepts no --out")
        print(json.dumps(check(args.data), indent=2))
    elif args.action == "plots":
        from experiments.penalty_calibration.plot import plot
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
