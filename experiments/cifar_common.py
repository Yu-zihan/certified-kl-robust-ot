"""Shared frozen-data workers and read-only checks for both CIFAR studies.

The online algorithm is src.compatibility_pipeline.pipeline. This module only chooses
rows, schedules independent workers, saves their outputs and checks results.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.common import (ROOT, check_archive, fresh_directory,
                     run_manifest, worker_environment, write_json, require_worker_directory)

ANNOTATIONS = ("aggre_label", "random_label1", "worse_label")
NAMES = dict(zip(ANNOTATIONS, ("Aggregate", "Random 1", "Worst")))
METHODS = {"controlled": ("full", "screen", "sharp"),
           "human": ("full", "screen", "simple", "sharp")}
ALIASES = {"full": "full", "screen": "kl_basic", "simple": "kl_basic_lv", "sharp": "kl_basic_lv"}
KEYS = ["population_id", "trial", "N", "eta"]
TOL = 2e-7
# Column and file names that differ between the two saved CIFAR archives.
RHO_COLUMN = {"controlled": "rho_kl", "human": "rho"}
CASE_KEY = {"controlled": "batch_index", "human": "case_id"}
LV_BOUNDS_FILE = {"controlled": "standalone/bounds.csv.gz", "human": "lv_bounds_sharp.csv.gz"}
# Exact-reference outputs that must be finite before a result is accepted.
EXACT_FIELDS = ("V", "exact_lo", "exact_hi", "exact_gap", "exact_kl", "row_residual")


def read(path):
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=False,
                       low_memory=False, na_values=[""])


def load_inputs(source, study, limit=0):
    """Return (cases, C, a): frozen batch counts, semantic cost and source weights.

    Each case row holds class counts count_j, size N, KL radius and threshold h.
    limit > 0 keeps an evenly spaced (controlled) or per-annotation (human) subset.
    """
    data = read(Path(source) / "inputs.csv.gz")
    if study == "controlled":
        data = data.sort_values(KEYS).reset_index(drop=True)
        data.insert(0, "batch_index", np.arange(len(data)))
    with np.load(Path(source) / "geometry.npz", allow_pickle=False) as saved:
        C = saved["cost"].copy()
        a = saved["source_weights" if study == "controlled" else "source"].copy()
    k = 5 if study == "controlled" else 10
    counts = data[[f"count_{j}" for j in range(k)]].to_numpy()
    if C.shape != (k, k) or a.shape != (k,) or not np.isfinite(C).all():
        raise ValueError("Invalid frozen semantic geometry")
    if not np.array_equal(counts.sum(1), data.N) or (counts < 0).any():
        raise ValueError("Invalid frozen batch counts")
    if study == "human" and not data.case_id.is_unique:
        raise ValueError("Human case identifiers must be unique")
    if limit:
        if study == "human":
            data = data.groupby("annotation", sort=False).head(limit)
        else:
            data = data.iloc[np.linspace(0, len(data)-1, min(limit, len(data)), dtype=int)]
        data = data.reset_index(drop=True)
    return data, C, a


def filename(study, block, method, annotation=""):
    part = f"{annotation}_" if study == "human" else ""
    return f"block_{block:02d}_{part}{method}.csv.gz"


def clear_roots():
    from src.lv_certificates import _lv_outer_bounds, _lv_inner_bounds
    _lv_outer_bounds.cache_clear()
    _lv_inner_bounds.cache_clear()


def worker(study, out, source, block, method, annotation, limit):
    """Time one method on every case of one block in a fresh process.

    Each case calls src.compatibility_pipeline.pipeline with the observed
    histogram b = counts/N; accepted results are written to out/raw.
    """
    out = require_worker_directory(out, study)
    target = out / "raw" / filename(study, block, method, annotation)
    if target.exists():
        raise ValueError("A completed worker output already exists")
    from src.compatibility_pipeline import pipeline
    from threadpoolctl import threadpool_limits
    data, C, a = load_inputs(source, study, limit)
    if study == "human":
        data = data[data.annotation.eq(annotation)].sort_values("batch_id").reset_index(drop=True)
    k = len(a)
    observed = data[[f"count_{j}" for j in range(k)]].to_numpy(float) / data.N.to_numpy()[:, None]
    rho_col = RHO_COLUMN[study]
    order_seed = [20261019731, block] if study == "controlled" else [20261008, 72, block]
    order = np.random.default_rng(np.random.SeedSequence(order_seed)).permutation(len(data))
    inner = "simple" if method == "simple" else "sharp"
    rows = []
    with threadpool_limits(limits=1):
        if study == "controlled":
            # Original controlled protocol: one independent call for every
            # pipeline, then clear scalar caches before the formal workload.
            b = np.array([.13, .17, .19, .23, .28])
            for warm_method in METHODS[study]:
                pipeline(ALIASES[warm_method], C, a, b, .0123456789, .004321, inner="sharp")
            clear_roots()
        else:
            # Original human protocol: three discarded first/middle/last calls.
            # These prescribed warmups populate the bounded scalar caches.
            for i in sorted({0, len(data)//2, len(data)-1}):
                item = data.iloc[i]
                pipeline(ALIASES[method], C, a, observed[i], float(item[rho_col]), float(item.h), inner=inner)
        for position, index in enumerate(order):
            item = data.iloc[index]
            started = perf_counter()
            try:
                result = pipeline(ALIASES[method], C, a, observed[index], float(item[rho_col]),
                                  float(item.h), inner=inner)
                if not np.isfinite([result["L"], result["U"]]).all() or result["L"] > result["U"]:
                    raise ValueError("Unordered or nonfinite interval")
                if result["exact_reached"]:
                    fields = [result[name] for name in EXACT_FIELDS]
                    if (not np.isfinite(fields).all() or not 0 <= result["exact_gap"] <= TOL
                            or result["exact_kl"] > float(item[rho_col])+1e-11
                            or result["row_residual"] > TOL):
                        raise ValueError("Exact reference failed the numerical acceptance checks")
                if result["lv_reached"] and result["inner_kl"] > float(item[rho_col])+1e-10:
                    raise ValueError("LV inner plan failed its KL check")
            except Exception as error:
                target.parent.mkdir(exist_ok=True)
                pd.DataFrame(rows).to_csv(target.with_name(target.stem+".partial.csv.gz"), index=False)
                write_json(target.with_suffix(".failure.json"), dict(position=position,
                           completed=len(rows), error=repr(error), failed_runtime=perf_counter()-started))
                raise
            result["acceptance_wrapper_runtime"] = perf_counter() - started
            if study == "controlled":
                # Controlled timings include the strict acceptance wrapper;
                # human timings retain their original online-pipeline timer.
                result["core_runtime"] = result["runtime"]
                result["runtime"] = result["acceptance_wrapper_runtime"]
            identifier = {"batch_index": int(item.batch_index)} if study == "controlled" else {"case_id": int(item.case_id), "annotation": annotation}
            rows.append({**identifier, **result, "method": method, "block": block,
                         "position": position, "rho": float(item[rho_col]), "h": float(item.h)})
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(target, index=False, float_format="%.17g")


def standalone(study, out, source, limit):
    """Compute the untimed standalone sharp LP-LV interval [L, U] for every case."""
    from src.lv_certificates import lv_certificate
    from threadpoolctl import threadpool_limits
    data, C, a = load_inputs(source, study, limit)
    k, rows = len(a), []
    rho_col = RHO_COLUMN[study]
    with threadpool_limits(limits=1):
        for item in data.to_dict("records"):
            b = np.array([item[f"count_{j}"] for j in range(k)]) / item["N"]
            result = lv_certificate(C, a, b, rho_target=float(item[rho_col]), inner="sharp")
            key = CASE_KEY[study]
            rows.append({key: item[key], "L": result["L"], "U": result["U"]})
    destination = out / LV_BOUNDS_FILE[study]
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False, float_format="%.17g")


def summarize(study, source):
    """Recompute decisions/counts/timings from raw files; never call a solver."""
    source = Path(source)
    data, _, _ = load_inputs(source, study)
    index_key = CASE_KEY[study]
    cases = data.set_index(index_key)
    frames, runtimes = {}, []
    for path in sorted((source / "raw").glob("*.csv.gz")):
        frame = read(path).set_index(index_key)
        method, block = str(frame.method.iloc[0]), int(frame.block.iloc[0])
        annotation = str(frame.annotation.iloc[0]) if study == "human" else "controlled"
        expected = cases[cases.annotation.eq(annotation)] if study == "human" else cases
        if len(frame) != len(expected) or set(frame.index) != set(expected.index):
            raise ValueError(f"Incomplete worker file: {path.name}")
        if frame.decision.eq("unresolved").any() or (frame.L > frame.U).any():
            raise ValueError(f"Unresolved or unordered worker output: {path.name}")
        if "accepted" in frame and not frame.accepted.all():
            raise ValueError(f"Rejected historical call: {path.name}")
        if not np.isfinite(frame.runtime).all() or frame.runtime.lt(0).any():
            raise ValueError("Nonfinite or negative recorded runtime")
        exact = frame[frame.exact_reached]
        if (not np.isfinite(exact[list(EXACT_FIELDS)]).all().all()
                or not exact.exact_gap.between(0, TOL).all() or exact.row_residual.gt(TOL).any()):
            raise ValueError("Recorded Exact reference failed its numerical checks")
        frames[block, annotation, method] = frame
        runtimes.append(dict(block=block, annotation=annotation, method=method,
                             cases=len(frame), runtime=float(frame.runtime.sum()),
                             exact_calls=int(frame.exact_needed.sum())))
    if not frames:
        raise ValueError("No raw worker files found")
    counts, quality = [], []
    for (block, annotation, method), frame in frames.items():
        reference = frames[block, annotation, "full"].reindex(frame.index)
        if not frame.decision.eq(reference.decision).all():
            raise ValueError("Final decisions disagree with the fresh Full Exact reference")
        if block or method != "sharp":
            continue
        screen = frames[0, annotation, "screen"].reindex(frame.index)
        added = ~screen.certified & frame.certified
        counts.append(dict(annotation=annotation, cases=len(frame),
                           remaining_after_basic=int((~screen.certified).sum()),
                           new_lv=int(added.sum()),
                           new_lv_alarm=int((added & frame.decision.eq("alarm")).sum()),
                           new_lv_compatible=int((added & frame.decision.eq("compatible_explanation")).sum())))
        truth = cases.reindex(frame.index)
        shifted = ~truth.clean_acceptable if study == "controlled" else truth.clean_shifted
        alarms = reference.decision.eq("alarm")
        radius = truth[RHO_COLUMN[study]]
        quality.append(dict(annotation=annotation, cases=len(truth),
                            covered=int((truth.actual_clean_kl <= radius).sum()),
                            alternatives=int(shifted.sum()), detected=int((alarms & shifted).sum()),
                            false_alarms=int((alarms & ~shifted).sum())))
        if study == "human":
            coverage = truth.actual_clean_kl <= radius
            quality[-1]["zero_coverage_settings"] = int(coverage.groupby([truth.population_id, truth.N]).sum().eq(0).sum())
    bounds = read(source / LV_BOUNDS_FILE[study]).set_index(index_key)
    for annotation in (ANNOTATIONS if study == "human" else ("controlled",)):
        exact = frames[0, annotation, "full"]
        bound = bounds.reindex(exact.index)
        if bound[["L", "U"]].isna().any().any():
            raise ValueError("Missing standalone LV interval")
        violation = np.maximum.reduce([bound.L.to_numpy()-exact.exact_lo.to_numpy(),
                                       exact.exact_hi.to_numpy()-bound.U.to_numpy(),
                                       bound.L.to_numpy()-bound.U.to_numpy()])
        if float(violation.max()) > TOL:
            raise ValueError("Standalone LV interval does not contain the checked Exact bracket within tolerance")
    runtime = pd.DataFrame(runtimes)
    summary = runtime.groupby(["annotation", "method"]).runtime.agg(["mean", "std", "count"]).reset_index()
    return {"runtime_blocks": runtime, "runtime_summary": summary,
            "contribution": pd.DataFrame(counts), "quality": pd.DataFrame(quality)}


def run(study, source, out, blocks, limit):
    """Fresh CIFAR computation: worker processes, standalone LV bounds, summaries."""
    # 1. Keep the frozen observations and geometry separate from new outputs.
    out = fresh_directory(out, source)
    for name in ("inputs.csv.gz", "geometry.npz", "radii.csv", "calibration_kl.csv.gz"):
        path = Path(source) / name
        if path.exists():
            shutil.copy2(path, out / name)
    # Controlled input ordering is fixed by the original canonical key order.
    data, _, _ = load_inputs(source, study, limit)
    if study == "controlled":
        data = data.drop(columns="batch_index")
    data.to_csv(out / "inputs.csv.gz", index=False, float_format="%.17g")
    write_json(out / "run_manifest.json", run_manifest(study, source,
               dict(blocks=blocks, limit=limit, methods=METHODS[study], inner="sharp",
                    simple_human_comparator="retained to preserve the historical timing schedule")))
    # 2. Preserve the original annotation and method rotations in child processes.
    for block in range(blocks):
        annotations = ("",) if study == "controlled" else ANNOTATIONS[block % 3:] + ANNOTATIONS[:block % 3]
        for annotation in annotations:
            start = block % 3 if study == "controlled" else (block*3 + ANNOTATIONS.index(annotation)) % 4
            methods = METHODS[study][start:] + METHODS[study][:start]
            for method in methods:
                if study == "controlled":
                    module = "experiments.cifar10_controlled.run"
                else:
                    module = "experiments.cifar10n_human.run"
                command = [sys.executable, "-m", module, "--worker", method,
                           "--data", str(out), "--out", str(out), "--block", str(block)]
                if annotation:
                    command += ["--annotation", annotation]
                subprocess.run(command, cwd=ROOT, env=worker_environment(), check=True)
    # 3. Compute standalone LV bounds, then save decisions and timing summaries.
    standalone(study, out, out, 0)
    for name, table in summarize(study, out).items():
        destination = out / "analysis" / (name + ".csv")
        destination.parent.mkdir(exist_ok=True)
        table.to_csv(destination, index=False, float_format="%.17g")
    write_json(out / "completion.json", {"complete": True,
               "partial_workload": bool(limit or blocks != (3 if study == "controlled" else 5))})



def check(study, source):
    """Read and verify an archive or completed fresh run, without optimization."""
    source = Path(source)
    if not (source / "archive_manifest.json").is_file() and not (source / "run_manifest.json").is_file():
        raise ValueError("Require an imported archive manifest or a fresh run manifest")
    audit = check_archive(source)
    inputs, _, _ = load_inputs(source, study)
    expected = 44000 if study == "controlled" else 10980
    if (source / "archive_manifest.json").is_file() and len(inputs) != expected:
        raise ValueError("The paper archive must retain the complete original workload")
    tables = summarize(study, source)
    return {**audit, "study": study, "contribution": tables["contribution"].to_dict("records"),
            "quality": tables["quality"].to_dict("records")}



def save(fig, out, name):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{extension}", dpi=220, bbox_inches="tight")


def plot(study, source, out):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "lv-paper-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, PercentFormatter
    from scipy.stats import t
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 9,
                         "axes.linewidth": .65, "axes.edgecolor": "#7F878E",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    source, out = Path(source), Path(out)
    tables = summarize(study, source)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.17g")
    data, _, _ = load_inputs(source, study)
    if study == "controlled":
        bounds = read(source / "standalone/bounds.csv.gz").set_index("batch_index")
        data = data.set_index("batch_index").join(bounds[["L", "U"]])
        data["alarm"] = data.L > data.h
        data["compatible"] = data.U <= data.h
        data["resolved"] = data.alarm | data.compatible
        curves = data.groupby(["N", "eta"])[["alarm", "compatible", "resolved"]].mean().reset_index()
        curves.to_csv(out / "standalone_decisions.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.55))
        for (eta, group), color, marker in zip(curves.groupby("eta"),
                ("#0072B2", "#D55E00", "#009E73", "#8B6BB1"), ("o", "s", "^", "D")):
            axes[0].plot(group.N, group.resolved, marker=marker, color=color,
                         markerfacecolor="white", markersize=4, linewidth=1.4, label=rf"$\eta={eta:g}$")
        axes[0].set(xscale="log", xlabel=r"Sample size $N$", ylabel="Batches decided by LV", ylim=(0, 1.17))
        axes[0].set_xticks(sorted(curves.N.unique()), [str(n) for n in sorted(curves.N.unique())])
        axes[0].xaxis.set_minor_formatter(NullFormatter())
        axes[0].yaxis.set_major_formatter(PercentFormatter(1))
        axes[0].legend(ncol=2, loc="lower left", fontsize=9)
        part = curves[curves.N.eq(curves.N.max())].sort_values("eta")
        x, bottom = np.arange(len(part)), np.zeros(len(part))
        for values, name, color in ((part.alarm, "Alarm", "#D55E00"),
                                    (part.compatible, "Compatible explanation", "#0072B2"),
                                    (1-part.resolved, "Exact needed", "#AAB2BB")):
            axes[1].bar(x, values, bottom=bottom, width=.57, color=color, label=name,
                        edgecolor="white", linewidth=.6, zorder=3)
            for i, (lower, height) in enumerate(zip(bottom, values)):
                if height > .09:
                    axes[1].text(i, lower+height/2, f"{100*height:.0f}%", ha="center",
                                 va="center", color="white", fontsize=9)
            bottom += values.to_numpy()
        axes[1].set(xticks=x, xticklabels=[f"{v:g}" for v in part.eta],
                    xlabel=r"Mislabeling probability $\eta$", ylabel="Fraction of batches",
                    ylim=(0, 1.55), yticks=(0, .25, .5, .75, 1.))
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1].legend(loc="upper left", bbox_to_anchor=(.015, .88), fontsize=8.3, labelspacing=.2)
        for ax, title in zip(axes, ("(a) Direct decision rate", rf"(b) Decision types, $N={part.N.iloc[0]}$")):
            ax.text(.045, .945, title, transform=ax.transAxes, va="top", fontsize=11)
            ax.grid(color="#E4E8EB", linewidth=.5)
            ax.set_axisbelow(True)
            ax.tick_params(direction="in", top=True, right=True, length=3.5)
            ax.spines[["top", "right"]].set_visible(True)
        fig.subplots_adjust(left=.077, right=.985, bottom=.19, top=.98, wspace=.27)
        save(fig, out, "figure_7_decisions")
        plt.close(fig)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(9, 3), layout="constrained",
                                 gridspec_kw={"width_ratios": (1., 1., 1.14)})
        for annotation, color, marker, line in zip(ANNOTATIONS,
                ("#28658A", "#4A8492", "#BB7056"), ("o", "s", "^"), ("-", "--", ":")):
            full = read(source / "raw" / filename(study, 0, "full", annotation)).set_index("case_id")
            selected = data[data.annotation.eq(annotation)].set_index("case_id").join(full[["decision"]])
            vertex = selected[selected.path.str.startswith("toward_") & selected.clean_shifted]
            curves = vertex.assign(alarm=vertex.decision.eq("alarm")).groupby("strength").alarm.mean()
            axes[0].plot(curves.index, 100*curves, color=color, marker=marker, linestyle=line,
                         linewidth=1.55, markersize=4.5, label=NAMES[annotation])
        axes[0].set(xlabel=r"Shift strength $s$", ylabel="Exact ROT detection rate (%)",
                    xlim=(.16, .84), xticks=(.2, .4, .6, .8), ylim=(-3, 103), yticks=np.arange(0, 101, 20))
        axes[0].legend(fontsize=7.5, loc="upper left")
        counts = tables["contribution"].set_index("annotation").reindex(ANNOTATIONS)
        x = np.arange(3)
        denominator = counts.remaining_after_basic.to_numpy()
        alarms = 100*counts.new_lv_alarm.to_numpy()/denominator
        compatible = 100*counts.new_lv_compatible.to_numpy()/denominator
        axes[1].bar(x, alarms, width=.52, color="#BB7056", label="Alarm")
        axes[1].bar(x, compatible, bottom=alarms, width=.52, color="#4A8492", label="Compatible explanation")
        for i, row in enumerate(counts.itertuples()):
            for count, height, bottom in ((row.new_lv_alarm, alarms[i], 0),
                                          (row.new_lv_compatible, compatible[i], alarms[i])):
                if height >= 4:
                    axes[1].text(i, bottom+height/2, str(count), ha="center", va="center",
                                 fontsize=7.5, color="white")
            axes[1].text(i, alarms[i]+compatible[i]+1.3, f"{row.new_lv}/{row.remaining_after_basic}",
                         ha="center", va="bottom", fontsize=7.6)
        axes[1].set(xticks=x, xticklabels=[NAMES[a] for a in ANNOTATIONS],
                    ylim=(0, max(55, float((alarms+compatible).max())*1.55)),
                    ylabel="Remaining cases certified (%)", xlabel="Human annotation variant")
        axes[1].legend(fontsize=7.5, loc="upper left", handlelength=.9)
        runtime = tables["runtime_summary"].set_index(["annotation", "method"])
        runtime_top = 0.
        for method, offset, color, name in (("screen", -.18, "#ADBCC4", "KL → Basic+ → Exact"),
                                           ("sharp", .18, "#28658A", "KL → Basic+ → LV → Exact")):
            part = runtime.xs(method, level="method").reindex(ANNOTATIONS)
            count = part["count"].to_numpy()
            half = np.where(count > 1, t.ppf(.975, count-1)*part["std"].fillna(0).to_numpy()/np.sqrt(count), 0)
            axes[2].bar(x+offset, part["mean"], width=.3, yerr=half, capsize=2, color=color, label=name)
            runtime_top = max(runtime_top, float((part["mean"].to_numpy()+half).max()))
            for i, (mean, error) in enumerate(zip(part["mean"], half)):
                axes[2].text(i+offset, mean+error+.07, f"{mean:.2f}", ha="center", va="bottom", fontsize=7.5)
        axes[2].set(xticks=x, xticklabels=[NAMES[a] for a in ANNOTATIONS],
                    ylabel="Online runtime (s)", xlabel="Human annotation variant", ylim=(0, max(.1, runtime_top*1.55)))
        axes[2].legend(fontsize=7, loc="upper left", handlelength=.9)
        for ax, title in zip(axes, ("(a) Detection under human noise", "(b) Additional LV certificates",
                                    "(c) End-to-end runtime")):
            ax.set_title(title, loc="left", fontsize=9, pad=7)
            ax.grid(axis="y", color="#E1E5E8", linewidth=.5)
            ax.set_axisbelow(True)
            ax.tick_params(length=3, width=.6, labelsize=8)
        save(fig, out, "figure_cifar10n_validation")
        plt.close(fig)
