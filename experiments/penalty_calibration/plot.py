"""Draw fixed/calibrated penalty figures from recorded measurements."""
import argparse
from pathlib import Path

from experiments.common import DATA, fresh_directory

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

LABELS = {"shifted_gaussian": "Shifted Gaussian", "gaussian_mixture": "Gaussian mixture"}

COLORS = ("#CC6677", "#D99532", "#159488", "#357ABD", "#7367A8")
FAMILY_COLORS = {"shifted_gaussian": "#0072B2", "gaussian_mixture": "#D55E00"}


def style():
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix",
                         "font.size": 10, "axes.labelsize": 12,
                         "axes.edgecolor": "#747C84", "axes.linewidth": .65,
                         "text.color": "#24282D", "axes.labelcolor": "#24282D",
                         "xtick.color": "#3A4249", "ytick.color": "#3A4249",
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "legend.frameon": True, "legend.framealpha": .95,
                         "legend.edgecolor": "none", "legend.facecolor": "white"})


def log_axes(ax, bounds):
    ax.set(xscale="log", yscale="log", xlim=bounds, ylim=bounds)
    ax.set_aspect("equal", adjustable="box")
    ax.plot(bounds, bounds, color="#8D969D", lw=.85, linestyle=(0, (4, 3)), zorder=1)
    ax.grid(which="major", color="#E6E9EC", lw=.5, zorder=0)
    ax.tick_params(which="both", direction="in", top=True, right=True, length=3.5)
    ax.tick_params(which="minor", length=1.8, color="#A9AFB5")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(LogLocator(base=10, subs=[2, 5]))
        axis.set_minor_formatter(NullFormatter())


def fixed_penalty_figure(data, output):
    families = list(FAMILY_COLORS)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.95))
    fig.subplots_adjust(left=.082, right=.987, bottom=.155, top=.98, wspace=.24)
    for i, (ax, family) in enumerate(zip(axes, families)):
        log_axes(ax, (2e-8, 8.))
        ax.set_xticks([1e-7, 1e-5, 1e-3, .1, 1.])
        ax.set_yticks([1e-7, 1e-5, 1e-3, .1, 1.])
        # set_ticks may expand the upper bound; explicitly restore equal axes.
        ax.set(xlim=(2e-8, 8.), ylim=(2e-8, 8.))
        for (tau, group), color in zip(data[data.family == family].groupby("tau", sort=True), COLORS):
            exponent = int(round(np.log10(tau)))
            label = rf"$\tau=10^{{{exponent}}}$" if exponent else r"$\tau=1$"
            ax.scatter(group.source_kl, group.target_kl, s=21, facecolors=color,
                       alpha=.75, edgecolors="white", linewidths=.28, zorder=3, label=label)
        ax.text(.045, .955, f"({chr(97+i)}) {LABELS[family]}", va="top", transform=ax.transAxes,
                fontsize=11, bbox=dict(facecolor="white", edgecolor="none", pad=2))
        ax.set_xlabel(r"Realized source KL, $D_{\mathrm{KL}}(a\Vert p_\tau)$", labelpad=7)
        ax.set_ylabel(r"Realized target KL, $D_{\mathrm{KL}}(b\Vert q_\tau)$", labelpad=6)
        if i == 0:
            ax.legend(loc="lower right", fontsize=9, labelspacing=.3,
                      borderpad=.45, handletextpad=.35, markerscale=1.15)
    fig.savefig(output)
    plt.close(fig)


def calibrated_penalty_figure(data, output):
    symmetric = data[np.isclose(data.rho_source, data.rho_target, rtol=0, atol=1e-14)]
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 7.25))
    fig.subplots_adjust(left=.09, right=.982, bottom=.078, top=.985, wspace=.24, hspace=.24)
    bounds = {1e-4: (.1, 16.), 1e-3: (.025, 5.), 1e-2: (.008, 1.5), 1e-1: (.0015, .4)}
    budgets = list(bounds)
    for i, (ax, (rho, group)) in enumerate(zip(axes.flat, symmetric.groupby("rho_source", sort=True))):
        # Float CSV roundtrips are matched to the prescribed budget constants.
        chosen = budgets[0]
        for candidate in budgets[1:]:
            if abs(candidate-rho) < abs(chosen-rho):
                chosen = candidate
        log_axes(ax, bounds[chosen])
        for family, color in FAMILY_COLORS.items():
            g = group[group.family == family]
            ax.scatter(g.tau_source, g.tau_target, s=24, color=color, alpha=.68,
                       edgecolors="white", linewidths=.3, zorder=3, label=LABELS[family])
        exponent = int(round(np.log10(rho)))
        ax.text(.045, .957, rf"({chr(97+i)}) $\rho_s=\rho_t=10^{{{exponent}}}$",
                va="top", transform=ax.transAxes, fontsize=11.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
        ax.set_xlabel(r"Calibrated source penalty $\tau_s^\star$", labelpad=6)
        ax.set_ylabel(r"Calibrated target penalty $\tau_t^\star$", labelpad=6)
        if i == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(.025, .025), fontsize=9.5, labelspacing=.4,
                      borderpad=.45, handletextpad=.3, markerscale=1.05)
    fig.savefig(output)
    plt.close(fig)



def plot(source, out):
    source, out = Path(source), Path(out)
    style()
    fixed_penalty_figure(pd.read_csv(source / "fixed_penalty_raw.csv"),
                         out / "figure_fixed_penalty_realized_budgets.pdf")
    calibrated_penalty_figure(pd.read_csv(source / "calibration_raw.csv"),
                              out / "figure_calibrated_penalties.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "intro/penalty")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.data, fresh_directory(args.out, args.data))


if __name__ == "__main__":
    main()
