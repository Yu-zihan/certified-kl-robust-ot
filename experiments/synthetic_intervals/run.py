"""Paper's 4,000/9,000-condition synthetic studies and three paired timings.

Imported primary block-0 quality and three-block timings retain their original
provenance. validity/ contains a later independent check on identical inputs;
its concurrent worker times are not used as a speed comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import (ARCHIVES, ROOT, check_archive, fresh_directory,
                                      run_manifest, worker_environment, write_json, require_worker_directory)

METHODS = ("exact", "lp", "sinkhorn")
SUITES = ("size_scan", "weight_geometry")
TOL = 2e-7


def sha256_array(value):
    """Match the archive's hash convention on stored float64 C-order arrays."""
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def condition_hash(condition):
    """Hash the cost, marginals and radii of one mathematical input."""
    digest = hashlib.sha256()
    radii = np.asarray([condition["rho_source"], condition["rho_target"]], dtype=np.float64)
    for value in (condition["cost"], condition["a"], condition["b"], radii):
        array = np.ascontiguousarray(value)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def condition_record(condition):
    """Save design and input provenance, without historical solver outcomes."""
    return {
        "suite": condition["suite"], "original_row": condition["original_row"],
        "family": condition["family"], "K": condition["k"],
        "seed": condition["seed"], "alpha": condition["alpha"],
        "mode": condition["mode"], "rho": condition["rho"],
        "rho_source": condition["rho_source"], "rho_target": condition["rho_target"],
        "npz_key": condition["npz_key"], "input_sha256": condition_hash(condition),
        "x_sha256": sha256_array(condition["x"]),
        "y_sha256": sha256_array(condition["y"]),
        "cost_sha256": sha256_array(condition["cost"]),
        "a_sha256": sha256_array(condition["a"]),
        "b_sha256": sha256_array(condition["b"]),
        "cost_divisor": condition["cost_divisor"],
    }


def load_conditions(suite, source=None):
    """Yield original CSV order, fetching every numerical input from NPZ.

    pandas round_trip is essential: decimal CSV radii must round back to the
    saved binary floats, rather than parser-dependent approximations.
    """
    source = ARCHIVES / "synthetic" if source is None else Path(source)
    directory = source / "inputs" / suite
    if suite == "size_scan":
        columns = ["family", "K", "seed", "rho", "mode", "rho_source", "rho_target",
                   "cost_divisor", "cost_sha256"]
    else:
        columns = ["geometry", "alpha", "K", "seed", "rho", "setting",
                   "rho_source", "rho_target", "cost_divisor",
                   "cost_sha256", "a_sha256", "b_sha256"]
    design = pd.read_csv(directory / "raw.csv", usecols=columns,
                         float_precision="round_trip")
    with np.load(directory / "instances.npz", allow_pickle=False) as arrays:
        cache = {}
        for i, row in design.iterrows():
            if suite == "size_scan":
                family, alpha, mode = str(row.family), 0, str(row["mode"])
                key = f"{family}_K{int(row.K)}_seed{int(row.seed)}"
                weight_key = key
            else:
                family, alpha = str(row.geometry), int(row.alpha)
                mode = "one_sided" if row.setting == "single_sided" else str(row.setting)
                key = f"{family}_seed{int(row.seed)}"
                weight_key = f"{key}_alpha{alpha}"
            # Point clouds are shared across weights; size_scan uses key == weight_key.
            if key not in cache:
                cache[key] = {}
                for name in ("x", "y", "cost", "cost_divisor"):
                    cache[key][name] = arrays[f"{key}_{name}"].copy()
            if weight_key not in cache or "a" not in cache[weight_key]:
                if weight_key not in cache:
                    cache[weight_key] = {}
                for name in ("a", "b"):
                    cache[weight_key][name] = arrays[f"{weight_key}_{name}"].copy()
            cloud, weights = cache[key], cache[weight_key]
            condition = {
                "suite": suite, "original_row": int(i), "family": family,
                "k": int(row.K), "seed": int(row.seed), "alpha": alpha, "mode": mode,
                "rho": float(row.rho), "rho_source": float(row.rho_source),
                "rho_target": float(row.rho_target), "npz_key": key,
                "x": cloud["x"], "y": cloud["y"], "cost": cloud["cost"],
                "a": weights["a"], "b": weights["b"],
                "cost_divisor": float(cloud["cost_divisor"]),
            }
            assert sha256_array(condition['cost']) == row.cost_sha256
            assert condition['cost_divisor'] == float(row.cost_divisor)
            if suite == "weight_geometry":
                assert sha256_array(condition['a']) == row.a_sha256
                assert sha256_array(condition['b']) == row.b_sha256
            yield condition


def read(path):
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def check(source):
    origin = check_archive(source)
    source = Path(source)
    historical = (source / "archive_manifest.json").is_file()
    if not historical and not (source / "run_manifest.json").is_file():
        raise ValueError("Require an imported archive manifest or a fresh run manifest")
    data = read(Path(source) / "conditions.csv.gz")
    keys = ["suite", "case_id"]
    if data.duplicated(keys).any():
        raise ValueError("Duplicate mathematical design record")
    expected = {}
    for suite in SUITES:
        for condition in load_conditions(suite, source):
            expected[suite, f"{suite}_{condition['original_row']:05d}"] = condition_hash(condition)
    for item in data.to_dict("records"):
        if expected.get((item["suite"], item["case_id"])) != item["input_sha256"]:
            raise ValueError("A saved result does not match its frozen mathematical input")
    if historical:
        if data.groupby("suite").size().to_dict() != dict(size_scan=4000, weight_geometry=9000):
            raise ValueError("The paper archive requires all 4,000 and 9,000 design records")
        if data.groupby("suite").exact_accepted.sum().to_dict() != dict(size_scan=4000, weight_geometry=8989):
            raise ValueError("Changed historical reference acceptance counts")
    report = []
    for suite, group in data.groupby("suite"):
        accepted = group.exact_accepted
        for prefix in ("lp", "sh"):
            mask = accepted & group[prefix + "_accepted"]
            violation = np.maximum.reduce([
                group[prefix+"_lower"].to_numpy() - group.exact_lower.to_numpy(),
                group.exact_upper.to_numpy() - group[prefix+"_upper"].to_numpy(),
                group[prefix+"_lower"].to_numpy() - group[prefix+"_upper"].to_numpy(),
                np.zeros(len(group))])
            maximum = float(violation[mask].max()) if mask.any() else 0.
            if maximum > TOL:
                raise ValueError("LV bounds do not enclose the checked reference bracket")
            report.append(dict(suite=suite, backend=prefix, cases=len(group),
                               accepted_references=int(accepted.sum()),
                               unresolved_references=int((~accepted).sum()),
                               checked=int(mask.sum()), max_bracket_violation=maximum))
    timing_report = []
    if historical:
        timing = read(source / "timing/analysis/runtime_suite_blocks.csv")
        if len(timing) != 18 or timing.duplicated(["suite", "method", "block"]).any():
            raise ValueError("All three paired timing blocks must be retained")
        for item in timing.to_dict("records"):
            path = source / "timing/raw" / f"{item['suite']}_block_{int(item['block']):02d}_{item['method']}.metadata.json"
            recorded = json.loads(path.read_text())
            if not np.isclose(item["runtime_seconds"], recorded["runtime_seconds"], atol=1e-6, rtol=0):
                raise ValueError("Timing summary does not match original worker metadata")
        target = {("size_scan", "exact"):35.174, ("size_scan", "lp"):2.648,
                  ("size_scan", "sinkhorn"):1395.165, ("weight_geometry", "exact"):241.548,
                  ("weight_geometry", "lp"):13.364, ("weight_geometry", "sinkhorn"):2845.854}
        for (suite, method), group in timing.groupby(["suite", "method"]):
            value = float(group.runtime_seconds.mean())
            if len(group) != 3 or not np.isclose(value, target[suite, method], atol=.00051, rtol=0):
                raise ValueError("Historical timing total differs from the reported paper value")
            timing_report.append(dict(suite=suite, method=method, blocks=3, seconds_mean=value))
    print(json.dumps({**origin, "checks": report, "timing": timing_report,
                      "timing_policy": ("Three original paired blocks; later validity worker timings excluded"
                                        if historical else "Fresh worker times; see run_manifest.json")}, indent=2))
    return report


def groups_for(source, suite, block, limit):
    """Yield conditions sharing one cost and marginals, in a seeded random order.

    The radii within a group reuse one Exact model. limit=0 keeps all conditions.
    """
    grouped = {}
    for condition in load_conditions(suite, source):
        key = (condition['family'], condition['k'], condition['seed'], condition['alpha'], condition['mode'])
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(condition)
    rng = np.random.default_rng(np.random.SeedSequence([20261018, 133, block, SUITES.index(suite)]))
    keys = list(grouped)
    keys = [keys[i] for i in rng.permutation(len(keys))]
    remaining = limit
    if remaining == 0:
        for conditions in grouped.values():
            remaining += len(conditions)
    for key in keys:
        values = grouped[key]
        values = [values[i] for i in rng.permutation(len(values))][:remaining]
        if not values:
            break
        yield values
        remaining -= len(values)
        if remaining <= 0:
            break


def worker(source, out, suite, method, block, limit):
    """Compute one method ("exact", "lp" or "sinkhorn") for one suite and block."""
    out = require_worker_directory(out, "synthetic")
    destination = out / "raw" / f"{suite}_block_{block:02d}_{method}.csv.gz"
    if destination.exists():
        raise ValueError("A completed worker output already exists")
    from src.lv_certificates import lv_certificate, _lv_inner_bounds, _lv_outer_bounds
    from src.kl_constrained_ot import (build_one_sided_reference, build_two_sided_reference,
                                       solve_two_sided_reference, solve_one_exact)
    from threadpoolctl import threadpool_limits
    rows = []
    with threadpool_limits(limits=1):
        # Original independent 3x3 warmups are excluded from measured time.
        cost = np.array([[.03, .24, .61], [.31, .07, .29], [.63, .21, .02]])
        a, b = np.array([.25, .4, .35]), np.array([.3, .2, .5])
        if method == "exact":
            solve_one_exact(build_one_sided_reference(cost, a, b), .03)
            solve_two_sided_reference(build_two_sided_reference(cost, a, b), .03, .03)
        else:
            for source_radius in (0., .03):
                lv_certificate(cost, a, b, source_radius, .03, method, 1e-3,
                               inner="sharp", max_iter=5000, stop_thr=1e-10)
        _lv_inner_bounds.cache_clear()
        _lv_outer_bounds.cache_clear()
        for group in groups_for(source, suite, block, limit):
            first = group[0]
            setup = 0.
            model = None
            if method == "exact":
                started = perf_counter()
                if first["mode"] == "one_sided":
                    model = build_one_sided_reference(first["cost"], first["a"], first["b"])
                else:
                    model = build_two_sided_reference(first["cost"], first["a"], first["b"])
                setup = perf_counter() - started
            for condition in group:
                started = perf_counter()
                row = condition_record(condition)
                row["case_id"] = f"{suite}_{condition['original_row']:05d}"
                row["block"] = block
                row["method"] = method
                row["accepted"] = False
                row["failure"] = ""
                try:
                    if method == "exact":
                        if condition["mode"] == "one_sided":
                            result = solve_one_exact(model, condition["rho_target"])
                        else:
                            result = solve_two_sided_reference(
                                model, condition["rho_source"], condition["rho_target"]
                            )
                        row.update(L=result.get("exact_lower", np.nan), U=result.get("exact_upper", np.nan),
                                   accepted=bool(result.get("exact_certified", False)), V0=float(model["balanced_cost"]))
                    else:
                        result = lv_certificate(condition['cost'], condition['a'], condition['b'],
                            condition['rho_source'], condition['rho_target'], method, 1e-3,
                            inner="sharp", max_iter=5000, stop_thr=1e-10)
                        row.update(L=result["L"], U=result["U"], accepted=True,
                                   outer_status=result["outer"]["status"], inner_status=result["inner"]["status"])
                    row["accepted"] = bool(row["accepted"] and np.isfinite([row["L"], row["U"]]).all()
                                           and row["L"] <= row["U"])
                except Exception as error:
                    row.update(L=np.nan, U=np.nan, failure=repr(error), accepted=False)
                row.update(query_runtime=perf_counter()-started, setup_runtime=setup/len(group))
                row["runtime"] = row["query_runtime"] + row["setup_runtime"]
                rows.append(row)
    destination.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False, float_format="%.17g")


def analyze(out):
    frames = [read(path) for path in sorted((out / "raw").glob("*.csv.gz"))]
    data = pd.concat(frames, ignore_index=True)
    runtimes = data.groupby(["suite", "block", "method"]).runtime.sum().reset_index()
    timing = runtimes.groupby(["suite", "method"]).runtime.agg(["mean", "std", "count"]).reset_index()
    values = data[data.block.eq(0)].set_index(["suite", "case_id", "method"])
    exact = values.xs("exact", level="method")
    table = exact[["family", "K", "seed", "alpha", "rho", "mode", "input_sha256"]].copy()
    table["V0"] = exact.V0
    table["exact_accepted"] = exact.accepted
    table["exact_lower"], table["exact_upper"] = exact.L, exact.U
    table["exact_value"] = (exact.L + exact.U)/2
    for prefix, method in (("lp", "lp"), ("sh", "sinkhorn")):
        if method not in values.index.get_level_values("method"):
            continue
        current = values.xs(method, level="method").reindex(table.index)
        table[prefix+"_accepted"] = current.accepted
        table[prefix+"_lower"], table[prefix+"_upper"] = current.L, current.U
    table.reset_index().to_csv(out / "conditions.csv.gz", index=False, float_format="%.17g")
    (out / "analysis").mkdir(exist_ok=True)
    runtimes.to_csv(out / "analysis/runtime_blocks.csv", index=False)
    timing.to_csv(out / "analysis/runtime_summary.csv", index=False)
    options = json.loads((out / "run_manifest.json").read_text())["options"]
    partial = bool(options["limit"] or options["blocks"] != 3
                   or set(options["suites"]) != set(SUITES)
                   or set(options["methods"]) != set(METHODS))
    write_json(out / "completion.json", dict(complete=True, partial_workload=partial,
               records=len(data), unaccepted=int((~data.accepted).sum()), all_failures_retained=True))


def run(source, out, suites, methods, blocks, limit):
    # 1. Copy frozen mathematical inputs and record the current code.
    out = fresh_directory(out, source)
    shutil.copytree(Path(source) / "inputs", out / "inputs")
    write_json(out / "run_manifest.json", run_manifest("synthetic", source,
               dict(suites=suites, methods=methods, blocks=blocks, limit=limit, inner="sharp",
                    outer="recentered", tau=1e-3, max_iter=5000, stop_thr=1e-10,
                    exact_model_reuse="One model per unchanged 25-radius group; construction included")))
    # 2. Run each method in a separate process, rotating method order by block.
    for block in range(blocks):
        order = methods[block % len(methods):] + methods[:block % len(methods)]
        for suite in suites:
            for method in order:
                subprocess.run([sys.executable, "-m", "experiments.synthetic_intervals.run", "--worker", method,
                    "--data", str(out), "--out", str(out), "--suite", suite, "--block", str(block),
                    "--limit", str(limit)], cwd=ROOT, env=worker_environment(), check=True)
    # 3. Summarize only after the required methods finish.
    if set(methods) == set(METHODS):
        analyze(out)
    else:
        write_json(out / "completion.json", dict(complete=True, partial_workload=True,
                   methods=list(methods), cross_method_summary_available=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("check", "run", "plots"), default="check")
    parser.add_argument("--data", type=Path, default=ARCHIVES / "synthetic")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="all",
                        help="Fresh run only: choose one design or both")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS),
                        help="Fresh run only: numerical methods to compute")
    parser.add_argument("--blocks", type=int, default=3, help="Fresh run only: paired timing repetitions")
    parser.add_argument("--limit", type=int, default=0, help="Partial conditions per suite; not a paper workload")
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--block", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.blocks < 1 or args.limit < 0:
        parser.error("blocks must be positive and limit nonnegative")
    if args.worker:
        worker(args.data, args.out, args.suite, args.worker, args.block, args.limit)
        return
    if args.action != "run":
        if args.limit or args.blocks != 3 or args.suite != "all" or tuple(args.methods) != METHODS:
            parser.error("--limit, --blocks, --suite and --methods select fresh runs only")
    if args.action == "check":
        if args.out is not None:
            parser.error("check is read-only and accepts no --out")
        check(args.data)
    elif args.action == "plots":
        from experiments.synthetic_intervals.plot import plot
        plot(args.data, fresh_directory(args.out, args.data))
    else:
        run(args.data, args.out, SUITES if args.suite == "all" else (args.suite,),
            tuple(args.methods), args.blocks, args.limit)


if __name__ == "__main__":
    main()
