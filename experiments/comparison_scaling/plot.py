"""Plot measured total times for one reference versus N target datasets."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd

from experiments.common import DATA, check_archive, fresh_directory
from experiments.solver_scaling.plot import LABELS, METHODS, scaling_style


def plot(source, out):
    source, out = Path(source), Path(out)
    check_archive(source)
    config = json.loads((source / "config.json").read_text())
    summary = pd.read_csv(source / "summary.csv")
    counts = config["counts"]
    families = config["families"]
    points = config["points"]
    completion = json.loads((source / "completion.json").read_text())
    if not completion.get("complete") or not completion.get("all_certified"):
        raise ValueError("Only a fully completed, verified run can be plotted")
    expected = len(families) * len(counts) * len(METHODS)
    if (len(summary) != expected or summary.duplicated(["family", "N", "method"]).any()
            or not summary.n_seeds.eq(len(config["seeds"])).all()
            or not summary.all_certified.eq(True).all()
            or not summary.completed_calls.eq(summary.N * len(config["seeds"])).all()):
        raise ValueError("Every plotted group must contain all scheduled calls and seeds")
    low = summary.runtime_q25.min()
    high = summary.runtime_q75.max()
    if not np.isfinite([low, high]).all() or low <= 0:
        raise ValueError("Total runtimes must be finite and positive")

    scaling_style()
    fig, axes = plt.subplots(1, len(families), figsize=(9.1, 3.95),
                             sharey=True, squeeze=False)
    fig.subplots_adjust(left=.090, right=.985, bottom=.170, top=.805, wspace=.100)
    backend_ratios = []
    for index, (ax, family) in enumerate(zip(axes.flat, families)):
        ax.set(xscale="linear", yscale="linear",
               xlim=(0, max(counts) * 1.19), ylim=(0, np.ceil(high * 1.12 / 10) * 10))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, prune="upper"))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.grid(which="major", color="#E4E8EB", lw=.55, zorder=0)
        ax.tick_params(which="both", direction="in", top=True, right=True, length=3.5)
        ax.tick_params(which="minor", length=1.8, color="#A4ACB2")
        medians = {}
        for method, (label, color, marker, line) in METHODS.items():
            group = summary[(summary.family == family) & (summary.method == method)]
            group = group.set_index("N").reindex(counts)
            if group.runtime_median.isna().any():
                raise ValueError(f"Missing measured group: {family}, {method}")
            ax.fill_between(counts, group.runtime_q25, group.runtime_q75,
                            color=color, alpha=.13, linewidth=0, zorder=2)
            ax.plot(counts, group.runtime_median, color=color, ls=line, lw=1.75,
                    marker=marker, ms=4.7, mew=.65, mec="white", label=label, zorder=3)
            median = float(group.loc[max(counts), "runtime_median"])
            medians[method] = median
            ax.annotate(f"{median:.2f} s", (max(counts), median), xytext=(-6, 6),
                        textcoords="offset points", ha="right", va="bottom",
                        color=color, fontsize=9.5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.6))
        ratio_pot = medians["rot_clarabel"] / medians["ot_network_simplex"]
        ratio_cvxpy = medians["rot_clarabel"] / medians["ot_clarabel"]
        backend_ratios.append(f"{LABELS[family]}: {ratio_cvxpy:.2f}")
        lower = medians["ot_network_simplex"]
        upper = medians["rot_clarabel"]
        ax.annotate("", xy=(max(counts) * 1.075, upper),
                    xytext=(max(counts) * 1.075, lower),
                    arrowprops=dict(arrowstyle="<->", color="#414951", lw=.9))
        ax.text(max(counts) * 1.105, (lower + upper) / 2,
                rf"ROT / OT (POT): ${ratio_pot:.1f}\times$", rotation=90,
                ha="left", va="center", fontsize=9.5, color="#414951")
        ax.set_title(f"({chr(97 + index)}) {LABELS[family]}\n"
                     rf"$n=m={points}$ points per dataset", loc="left", fontsize=11, pad=10)
        ax.set_xlabel(r"Number of target datasets $N$", labelpad=8)
        if index == 0:
            ax.set_ylabel("Total wall-clock time (s)", labelpad=8)
            ax.legend(loc="upper left", bbox_to_anchor=(.015, .985), fontsize=10,
                      frameon=True, facecolor="white", edgecolor="none",
                      framealpha=.96, borderpad=.35, labelspacing=.42, handlelength=2.2)
    fig.savefig(out / "figure_solver_scaling.pdf",
                metadata={"Title": "One reference versus N targets: measured total runtime"})
    fig.savefig(out / "figure_solver_scaling.png", dpi=180)
    plt.close(fig)
    caption = (
        "Total runtime for comparing one fixed reference dataset with N target "
        "datasets. The left and right panels show shifted Gaussian and Gaussian "
        f"mixture data, respectively. Each dataset contains {points} points. "
        "For each seed, the same reference is used for every comparison, and "
        "smaller N uses a prefix of the same target sequence. Each plotted "
        "runtime is the sum of N separately measured calls, including model "
        "setup, compilation, solving, retries and numerical verification; "
        "input generation, file I/O and between-call garbage collection are "
        "excluded, as in the original single-call timing. Markers show the median "
        f"across {len(config['seeds'])} seeds; shading shows the interquartile range. "
        "Both axes are linear and the time axis starts at zero. Endpoint labels "
        f"report median totals at N={max(counts)}. Vertical arrows connect the "
        "OT (POT) and ROT (CVXPY) time levels; their labels report the ratio of "
        "the unrounded ROT (CVXPY) median total to the OT (POT) median total. "
        "These are ratios of medians, not medians of paired ratios. The POT "
        "comparison includes backend differences. With the same CVXPY backend, "
        "the corresponding ROT / OT ratios are " + "; ".join(backend_ratios) + ". "
        f"ROT uses source and target KL radii of {config['rho']:g}.\n"
    )
    (out / "caption.txt").write_text(caption)
    manifest = {"plot_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inputs": {}}
    for name in ("config.json", "summary.csv", "completion.json"):
        manifest["inputs"][name] = hashlib.sha256((source / name).read_bytes()).hexdigest()
    (out / "plot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "intro" / "comparison_scaling")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.data, fresh_directory(args.out, args.data))


if __name__ == "__main__":
    main()
