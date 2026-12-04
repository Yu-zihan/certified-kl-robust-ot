"""Draw the supplemental support-size scaling figure from saved measurements."""
import argparse
import json
from pathlib import Path

from experiments.common import DATA, fresh_directory

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, ScalarFormatter

LABELS = {"shifted_gaussian": "Shifted Gaussian", "gaussian_mixture": "Gaussian mixture"}
METHODS = {
    "ot_network_simplex": ("OT (POT)", "#0072B2", "o", "-"),
    "ot_clarabel": ("OT (CVXPY)", "#7A828A", "s", (0, (4, 2.5))),
    "rot_clarabel": ("ROT (CVXPY)", "#D55E00", "D", "-"),
}
MAIN_METHODS = ("ot_network_simplex", "rot_clarabel")


def scaling_style():
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix",
                         "font.size": 11, "axes.labelsize": 12, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.linewidth": .65,
                         "axes.edgecolor": "#727B83", "text.color": "#24282D",
                         "axes.labelcolor": "#24282D", "xtick.color": "#414951",
                         "ytick.color": "#414951", "savefig.facecolor": "white"})


def scaling_figure(summary, config, path, methods=tuple(METHODS)):
    families, sizes = config["families"], config["sizes"]
    compact = len(methods) == 2
    valid = summary[(summary.n_complete_seeds > 0) & summary.method.isin(methods)]
    lo, hi = valid.runtime_q25.min(), valid.runtime_q75.max()
    if not np.isfinite([lo, hi]).all() or lo <= 0:
        raise ValueError("No positive verified timings to plot")
    # Keep full panel width; tighten height and excess headroom without clipping
    # any displayed median or IQR. Both families retain a common log scale.
    limits = (10**np.floor(np.log10(lo)), hi*1.5)
    fig, axes = plt.subplots(1, len(families), figsize=(9.1, 3.25 if compact else 3.95),
                             sharey=True, squeeze=False)
    fig.subplots_adjust(left=.080, right=.991, bottom=.190 if compact else .160,
                        top=.978, wspace=.080)
    for i, (ax, family) in enumerate(zip(axes.flat, families)):
        ax.set(xscale="log", yscale="log", xlim=(min(sizes)/1.2, max(sizes)*1.2), ylim=limits)
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=[2, 5]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(which="major", color="#E4E8EB", lw=.55, zorder=0)
        ax.tick_params(which="both", direction="in", top=True, right=True, length=3.5)
        ax.tick_params(which="minor", length=1.8, color="#A4ACB2")
        incomplete = []
        for method in methods:
            label, color, marker, line = METHODS[method]
            g = summary[(summary.family == family) & (summary.method == method)].set_index("K").reindex(sizes)
            # Solid curves use complete groups. Partial groups are separate open
            # markers showing only the successfully verified subset, with its count.
            good = g.all_certified.fillna(False).astype(bool)
            values = [g[f"runtime_{q}"].where(good).to_numpy(float) for q in ("q25", "median", "q75")]
            ax.fill_between(sizes, values[0], values[2], color=color, alpha=.13, linewidth=0, zorder=2)
            ax.plot(sizes, values[1], color=color, ls=line, lw=1.75, marker=marker,
                    ms=4.7, mew=.65, mec="white", label=label, zorder=3)
            short = "ROT" if method == "rot_clarabel" else label
            for k, row in g[~good].iterrows():
                n_valid, n_total = int(row.n_complete_seeds), int(row.n_seeds)
                if n_valid:
                    median = float(row.runtime_median)
                    error = [[median-float(row.runtime_q25)], [float(row.runtime_q75)-median]]
                    ax.errorbar(k, median, yerr=error, fmt=marker, color=color,
                                mfc="white", mec=color, mew=1.35, ms=6.5,
                                elinewidth=1., capsize=3., linestyle="none", zorder=5)
                    ax.annotate(f"{n_valid}/{n_total} seeds", (k, median), xytext=(-5, 13),
                                textcoords="offset points", ha="right", va="bottom",
                                color=color, fontsize=8.5,
                                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
                else:
                    incomplete.append(f"{short}, $K={k}$: 0/{n_total}")
        ax.text(.035, .965, f"({chr(97+i)}) {LABELS[family]}", va="top", transform=ax.transAxes,
                fontsize=12, bbox=dict(facecolor="white", edgecolor="none", pad=2))
        ax.set_xlabel(r"Support size $K$ ($n=m=K$)", labelpad=8)
        if i == 0:
            ax.set_ylabel("Wall-clock time (s)", labelpad=8)
            ax.legend(loc="upper left", bbox_to_anchor=(.018, .900 if compact else .873),
                      fontsize=10.5, ncol=2 if compact else 1, columnspacing=1.3,
                      frameon=True, facecolor="white", edgecolor="none", framealpha=.96,
                      borderpad=.35, labelspacing=.42, handlelength=2.2)
        if incomplete:
            ax.text(.97, .045, "No verified timings:\n"+"\n".join(incomplete),
                    ha="right", va="bottom", transform=ax.transAxes, fontsize=8.2,
                    linespacing=1.35, bbox=dict(facecolor="white", edgecolor="#DDE2E6", pad=3.5, linewidth=.5))
    fig.savefig(path, metadata={"Title": "Balanced OT and constrained reverse-KL ROT: runtime scaling"})
    plt.close(fig)



def plot(source, out):
    source, out = Path(source), Path(out)
    scaling_style()
    scaling_figure(pd.read_csv(source / "summary.csv"),
                   json.loads((source / "config.json").read_text()),
                   out / "figure_solver_scaling.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "intro/scaling")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.data, fresh_directory(args.out, args.data))


if __name__ == "__main__":
    main()
