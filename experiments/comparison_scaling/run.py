"""Time one fixed reference against N independent targets of the same size.

Each target is actually solved by all three methods. Points for smaller N use
prefixes of the same measured query sequence, never an extrapolated runtime.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits, threadpool_info

from experiments.common import (DATA, check_archive, fresh_directory, make_cost,
                                make_instance, source_hashes, write_json)
from experiments.solver_scaling.run import (METHODS, CHECK, TOL, instance,
                                           timed_solve, safe_json)

FAMILIES = ("shifted_gaussian", "gaussian_mixture")
SAVED = DATA / "intro" / "comparison_scaling"
RHO = .01
COST_DIVISOR = 64.
# These are the original scaling study's uniform initial/recovery policies.
STAGES = (
    ("initial", 30., 700, True, None),
    ("unscaled_retry", 30., 700, False,
     [{}, {"max_step_fraction": .9}, {"equilibrate_enable": False}]),
    ("extended_retry", 600., 1200, False,
     [{"min_switch_step_length": .01, "min_terminate_step_length": 1e-8}]),
)


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def solve_query(method, data):
    """Keep every failed attempt and add its elapsed time to the accepted call."""
    stages = []
    for name, allowance, max_iter, scaled, options in STAGES:
        row = timed_solve(method, data, rho=RHO, time_limit=allowance,
                          max_iter=max_iter, retry_options=options,
                          scale_marginal_equalities=scaled)
        row["stage"] = name
        stages.append(row)
        if row["certified"]:
            break
    result = stages[-1].copy()
    result.pop("attempt_log", None)
    result["stages"] = stages
    result["attempts"] = sum(row["attempts"] for row in stages)
    for name in ("runtime", "runtime_before_validation", "setup_runtime",
                 "solve_wall_runtime", "solver_runtime", "compilation_runtime", "validation_runtime"):
        values = [row[name] for row in stages]
        result[name] = sum(values) if all(value is not None for value in values) else None
    result["recovered"] = len(stages) > 1 and result["certified"]
    return safe_json(result)


def save_raw(rows, out):
    records = []
    for row in rows:
        record = row.copy()
        record.pop("stages", None)
        records.append(record)
    pd.DataFrame(records).to_csv(out / "raw.csv", index=False, float_format="%.17g")


def summarize(per_seed, args):
    """Summarize measured prefix sums only after every scheduled call succeeds."""
    table = pd.DataFrame(per_seed)
    rows = []
    for family in FAMILIES:
        for count in args.counts:
            for method in METHODS:
                group = table[(table.family == family) & (table.N == count)
                              & (table.method == method)]
                if (len(group) != len(args.seeds)
                        or set(group.seed) != set(args.seeds)
                        or not group.n_calls.eq(count).all()
                        or not group.all_certified.all()):
                    raise RuntimeError("Incomplete measured prefixes; no success summary")
                runtimes = group.runtime
                rows.append(dict(family=family, N=count, method=method,
                                 runtime_median=float(runtimes.median()),
                                 runtime_q25=float(runtimes.quantile(.25)),
                                 runtime_q75=float(runtimes.quantile(.75)),
                                 n_seeds=len(group), all_certified=True,
                                 completed_calls=count*len(args.seeds)))
    return table, pd.DataFrame(rows)


def check(source):
    """Verify the timing archive and recompute plotted summaries from saved calls."""
    source = Path(source)
    report = check_archive(source)
    config = json.loads((source / "config.json").read_text())
    completion = json.loads((source / "completion.json").read_text())
    design = argparse.Namespace(counts=config["counts"], seeds=config["seeds"])
    keys = ["family", "seed", "query", "method"]
    raw = pd.read_csv(source / "raw.csv", float_precision="round_trip").sort_values(keys)
    expected = pd.MultiIndex.from_product(
        [config["families"], design.seeds, range(1, max(design.counts) + 1), METHODS],
        names=keys)
    if (not completion["complete"] or not completion["all_certified"]
            or completion["completed_calls"] != len(expected)
            or completion["planned_calls"] != len(expected)
            or not pd.MultiIndex.from_frame(raw[keys]).equals(expected.sort_values())
            or not raw.points.eq(config["points"]).all() or not raw.certified.eq(True).all()
            or not raw.gap.between(0, config["checked_gap_tolerance"]).all()
            or not np.isfinite(raw[["runtime", "call_wall_runtime"]]).all().all()
            or (raw[["runtime", "call_wall_runtime"]] < 0).any().any()):
        raise ValueError("The saved comparison does not contain every accepted timing call")
    if (source / "archive_manifest.json").is_file() and len(expected) != 3000:
        raise ValueError("The Figure 1 archive requires 3,000 accepted calls")

    totals = raw.groupby(["family", "seed", "method"])[["runtime", "call_wall_runtime"]].cumsum()
    prefixes = raw[keys].join(totals)
    prefixes = prefixes[prefixes["query"].isin(design.counts)].rename(columns={"query": "N"})
    prefixes = prefixes.assign(n_calls=prefixes.N, all_certified=True)
    per_seed, summary = summarize(prefixes, design)
    for name, rows, order in (
        ("per_seed.csv", per_seed, ["family", "seed", "N", "method"]),
        ("summary.csv", summary, ["family", "N", "method"]),
    ):
        saved = pd.read_csv(source / name, float_precision="round_trip")
        pd.testing.assert_frame_equal(
            rows[saved.columns].sort_values(order).reset_index(drop=True),
            saved.sort_values(order).reset_index(drop=True),
            check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
    return dict(report, comparison_calls=len(expected), figure_rows=len(summary), passed=True)


def run(args):
    out = fresh_directory(args.out, DATA)
    inputs = out / "inputs"
    inputs.mkdir()
    sample_count = max(1280, args.points)
    hashes = source_hashes()
    config = dict(points=args.points, counts=args.counts, seeds=args.seeds,
                  families=list(FAMILIES), methods=list(METHODS), rho=RHO,
                  cost_divisor=COST_DIVISOR, sample_count=sample_count,
                  comparison="One fixed reference per family/seed versus independent targets",
                  target_seed_rule="uint64 SeedSequence([20261029, family_id, seed, query_1based])",
                  prefix_rule="Solve through max(counts) once; sum actual first N call runtimes",
                  method_order="Left rotation by (seed + zero_based_query) modulo 3",
                  timing="Sum original timed_solve runtime: model construction, compilation, solve/retries, certification",
                  excluded="Input generation, I/O, gc.collect and Python call-wrapper overhead",
                  diagnostic="call_wall_runtime additionally includes GC and wrapper/fallback overhead",
                  threads=1, warm_start=False, transport_entropy=0.,
                  solver_tolerance=TOL, checked_gap_tolerance=CHECK,
                  retry_stages=STAGES, source_sha256=hashes,
                  warmup="One independent K=20, seed=999 call per method; excluded")
    write_json(out / "config.json", config)
    packages = {}
    for name in ("numpy", "scipy", "POT", "cvxpy", "clarabel", "pandas", "threadpoolctl"):
        packages[name] = version(name)
    write_json(out / "environment.json", dict(python=platform.python_version(),
               platform=platform.platform(), packages=packages))
    rows, per_seed = [], []
    try:
        with threadpool_limits(limits=1), (out / "raw.jsonl").open("w") as journal:
            write_json(out / "threadpools.json", threadpool_info())
            # 1. Warm up on an independent instance, outside all reported totals.
            warm = instance("shifted_gaussian", 20, 999, sample_count)
            warmups = []
            for method in METHODS:
                row = solve_query(method, warm)
                warmups.append(row)
                write_json(out / "warmup.json", warmups)
                if not row["certified"]:
                    raise RuntimeError("Independent warmup failed its certificate checks")
            # 2. Reuse reference x, but draw each query target from its own stream.
            for family_id, family in enumerate(FAMILIES):
                for seed in args.seeds:
                    reference = instance(family, args.points, seed, sample_count)
                    x, a = reference["x"], reference["a"]
                    prefix = f"{family}_seed{seed}"
                    np.savez_compressed(inputs / f"{prefix}_reference.npz", x=x, a=a)
                    reference_hash = array_hash(x)
                    totals = dict.fromkeys(METHODS, 0.)
                    wall_totals = dict.fromkeys(METHODS, 0.)
                    query_seeds = set()
                    for query in range(1, max(args.counts)+1):
                        stream = np.random.SeedSequence([20261029, family_id, seed, query])
                        target_seed = int(stream.generate_state(1, dtype=np.uint64)[0])
                        if target_seed in query_seeds:
                            raise RuntimeError("Repeated independent target seed")
                        query_seeds.add(target_seed)
                        _, y, _, _, b = make_instance(family, args.points, target_seed,
                                                     COST_DIVISOR, sample_count)
                        cost = np.ascontiguousarray(make_cost(x, y, scale=COST_DIVISOR))
                        data = dict(cost=cost, a=a, b=b)
                        np.savez_compressed(inputs / f"{prefix}_target{query:04d}.npz",
                                            y=y, b=b)
                        offset = (seed+query-1) % len(METHODS)
                        order = METHODS[offset:]+METHODS[:offset]
                        for position, method in enumerate(order):
                            started = perf_counter()
                            result = solve_query(method, data)
                            result["call_wall_runtime"] = perf_counter()-started
                            result.update(family=family, seed=seed, query=query,
                                          points=args.points, method_order=position,
                                          target_seed=target_seed,
                                          reference_sha256=reference_hash,
                                          target_sha256=array_hash(y), cost_sha256=array_hash(cost))
                            rows.append(result)
                            journal.write(json.dumps(result, allow_nan=False)+"\n")
                            journal.flush()
                            if (not result["certified"] or result.get("gap") is None
                                    or not 0 <= result["gap"] <= CHECK
                                    or not np.isfinite(result["runtime"]) or result["runtime"] < 0):
                                raise RuntimeError(f"Unverified call: {family}, seed={seed}, query={query}, method={method}")
                            totals[method] += result["runtime"]
                            wall_totals[method] += result["call_wall_runtime"]
                        # Each N point is a sum of actual calls on the same prefix.
                        if query in args.counts:
                            for method in METHODS:
                                per_seed.append(dict(family=family, seed=seed, N=query,
                                    method=method, runtime=totals[method],
                                    call_wall_runtime=wall_totals[method],
                                    n_calls=query, all_certified=True))
                    save_raw(rows, out)
                    print(f"Completed {family}, seed={seed}: {max(args.counts)} targets", flush=True)
        # 3. Publish a successful summary only for a fully completed workload.
        if source_hashes() != hashes:
            raise RuntimeError("Experiment source changed during computation")
        table, summary = summarize(per_seed, args)
        table.to_csv(out / "per_seed.csv", index=False, float_format="%.17g")
        summary.to_csv(out / "summary.csv", index=False, float_format="%.17g")
        write_json(out / "completion.json", dict(complete=True, all_certified=True,
                   completed_calls=len(rows), planned_calls=len(FAMILIES)*len(args.seeds)*max(args.counts)*len(METHODS)))
    except BaseException as error:
        save_raw(rows, out)
        completed = sum(row["certified"] for row in rows)
        write_json(out / "completion.json", dict(complete=False, completed_calls=completed,
                   attempted_calls=len(rows), error=repr(error)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("check", "run"))
    parser.add_argument("--data", type=Path, help="Archive to check; defaults to Figure 1")
    parser.add_argument("--points", type=int, default=160, help="Points in every reference and target")
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 5, 10, 20, 50, 100])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--out", type=Path, help="New empty directory outside experiments/data")
    parser.add_argument("--limit", type=int, help="Cap the number of plotted prefixes and seeds for a partial run")
    args = parser.parse_args()
    action = args.action or ("run" if args.out is not None else "check")
    if action == "check":
        if args.out is not None or args.limit is not None:
            parser.error("check is read-only and accepts no --out or --limit")
        print(json.dumps(check(args.data or SAVED), indent=2))
        return
    if args.out is None or args.data is not None:
        parser.error("run uses the seeded design and requires --out, without --data")
    if args.points < 1:
        parser.error("--points must be positive")
    if any(n < 1 for n in args.counts) or args.counts != sorted(set(args.counts)):
        parser.error("--counts must be positive and strictly increasing")
    if any(seed < 0 for seed in args.seeds) or len(args.seeds) != len(set(args.seeds)):
        parser.error("--seeds must be distinct nonnegative integers")
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        args.counts = args.counts[:args.limit]
        args.seeds = args.seeds[:args.limit]
    run(args)


if __name__ == "__main__":
    main()
