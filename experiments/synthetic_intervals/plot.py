"""Plot synthetic bounds from the saved results without running new solves."""
import argparse
from pathlib import Path

from experiments.common import DATA, fresh_directory
import os
import tempfile

import numpy as np
import pandas as pd


def lower_quartile(values):
    return values.quantile(.25)


def upper_quartile(values):
    return values.quantile(.75)


def plot(source, out):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "lv-paper-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix",
                         "font.size": 9.5, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.edgecolor": "#6E7780", "axes.linewidth": .55,
                         "axes.spines.top": True, "axes.spines.right": True})
    data = pd.read_csv(Path(source) / "conditions.csv.gz", float_precision="round_trip")
    out = Path(out)
    scan = data[data.suite.eq("size_scan")]
    sizes = sorted(scan.K.unique())
    fig, axes = plt.subplots(3, len(sizes), figsize=(8.5, 7.1), squeeze=False,
                             sharex=True, sharey="row")
    maximum_width = 0.
    for column, k in enumerate(sizes):
        for row, mode in enumerate(("one_sided", "two_sided")):
            part = scan[scan.K.eq(k) & scan["mode"].eq(mode) & scan.seed.eq(2)].sort_values("rho")
            ax = axes[row, column]
            x = np.log10(part.rho.to_numpy())
            reference = part.exact_value.where(part.exact_accepted).to_numpy()/part.V0.to_numpy()
            exact, = ax.plot(x, reference, color="#222222", label="Exact", linewidth=1.4,
                             marker="o", markersize=2.6, markerfacecolor="white", markevery=3)
            lines = [exact]
            for prefix, style in (("lp", "-"), ("sh", "--")):
                lower = part[prefix+"_lower"].where(part[prefix+"_accepted"]).to_numpy()/part.V0.to_numpy()
                upper = part[prefix+"_upper"].where(part[prefix+"_accepted"]).to_numpy()/part.V0.to_numpy()
                lower_line, = ax.plot(x, lower, style, color="#0072B2", linewidth=1.1)
                upper_line, = ax.plot(x, upper, style, color="#D55E00", linewidth=1.1,
                                     marker="s" if prefix == "sh" else None,
                                     markersize=2.4, markerfacecolor="white", markevery=4)
                lines.extend((lower_line, upper_line))
                if prefix == "sh":
                    ax.fill_between(x, lower, reference, color="#D8EAF3", linewidth=0)
                    ax.fill_between(x, reference, upper, color="#FBE7D5", linewidth=0)
            lines.append(ax.axhline(1, color="#78838C", linestyle=":", linewidth=.85))
            ax.set(ylim=(0, 1.04), yticks=np.arange(0, 1.01, .1))
            ax.text(.08, .075, rf"$K={k}$", transform=ax.transAxes, fontsize=10)
            if column == 0:
                ax.set_ylabel(r"OT / $V_0$", fontsize=13)
            if row == column == 0:
                ax.legend(lines, ["Exact", "LP lower", "LP upper", "SH lower", "SH upper", "Balanced"],
                          loc="lower left", bbox_to_anchor=(.035, .22), frameon=False,
                          fontsize=8.5, handlelength=1.8, labelspacing=.15)
        ax = axes[2, column]
        for mode, color in (("one_sided", "#0072B2"), ("two_sided", "#D55E00")):
            for prefix, style in (("lp", "-"), ("sh", "--")):
                part = scan[scan.K.eq(k) & scan["mode"].eq(mode)].copy()
                part["width"] = part[prefix+"_upper"] - part[prefix+"_lower"]
                part = part[part[prefix+"_accepted"]]
                stats = part.groupby("rho").width.agg(median="median", q25=lower_quartile, q75=upper_quartile)
                x = np.log10(stats.index.to_numpy())
                ax.plot(x, stats["median"], style, color=color, linewidth=1)
                ax.fill_between(x, stats.q25.to_numpy(), stats.q75.to_numpy(), color=color, alpha=.07)
                maximum_width = max(maximum_width, float(stats.q75.max()))
        ax.text(.08, .90, rf"$K={k}$", transform=ax.transAxes, fontsize=10)
        if column == 0:
            ax.set_ylabel(r"Width $U-L$")
            ax.legend(handles=[Line2D([], [], color=color, linestyle=style, label=f"{name} {method}")
                for name, color in (("One-sided", "#0072B2"), ("Two-sided", "#D55E00"))
                for method, style in (("LP", "-"), ("SH", "--"))],
                loc="upper left", bbox_to_anchor=(.035, .88), frameon=False,
                fontsize=8.5, handlelength=1.8, labelspacing=.3)
    axes[2, 0].set_ylim(0, 1.08*maximum_width)
    for row in range(3):
        for column, ax in enumerate(axes[row]):
            ax.set(xticks=np.arange(-5, 0), xlim=(-5.125, -.85))
            ax.grid(axis="y", color="#E7EBEE", linewidth=.45)
            ax.set_axisbelow(True)
            ax.tick_params(length=2.5, width=.55, pad=3, labelsize=9)
            if column:
                ax.tick_params(axis="y", which="both", left=False)
        axes[row, 0].set_title(("(a) One-sided certificate", "(b) Two-sided certificate",
                               "(c) Certificate width")[row], loc="left", fontsize=10.5, pad=8)
    fig.supxlabel(r"$\log_{10}(\epsilon^{\mathrm{KL}})$", fontsize=13, y=.015)
    fig.subplots_adjust(left=.085, right=.985, bottom=.08, top=.96, hspace=.22, wspace=.15)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(out / f"figure_certificate_comparison.{extension}", dpi=220)
    plt.close(fig)
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    families = ("shifted_gaussian", "anisotropic_gaussian", "gaussian_mixture")
    titles = ("Shifted Gaussian", "Anisotropic Gaussian", "Gaussian mixture")
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.1), sharex=True, sharey=True)
    counts = []
    for i, (ax, family, title) in enumerate(zip(axes, families, titles)):
        all_rows = data[data.suite.eq("weight_geometry") & data.family.eq(family)]
        part = all_rows[all_rows.exact_accepted & all_rows.lp_accepted]
        reference = part.exact_value/part.V0
        ax.scatter(reference, part.lp_lower/part.V0, s=7, color="#0072B2", alpha=.35, linewidths=0)
        ax.scatter(reference, part.lp_upper/part.V0, s=8, color="#D55E00", alpha=.35, marker="^", linewidths=0)
        ax.plot([0, 1.04], [0, 1.04], "--", color="#222222", linewidth=.8)
        ax.set(xlim=(0, 1.04), ylim=(0, 1.04), aspect="equal",
               xlabel=r"Numerical reference $V_{\rm ref}/V_0$")
        ax.set_title(f"({chr(97+i)}) {title}", loc="left", fontsize=10, pad=9)
        ax.xaxis.set_major_locator(MultipleLocator(.2))
        ax.yaxis.set_major_locator(MultipleLocator(.2))
        ax.grid(color="#D8E1EC", linewidth=.5, linestyle=(0, (2, 3)))
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=.6, labelsize=8)
        counts.append(dict(family=family, total=len(all_rows), checked=len(part), unresolved=len(all_rows)-len(part)))
    axes[0].set_ylabel(r"LV bound / $V_0$")
    axes[0].legend(handles=[
        Line2D([], [], color="#0072B2", marker="o", linestyle="none", markersize=4, label=r"Lower $L/V_0$"),
        Line2D([], [], color="#D55E00", marker="^", linestyle="none", markersize=4, label=r"Upper $U/V_0$"),
        Line2D([], [], color="#222222", linestyle="--", linewidth=.8, label="Equality")],
        loc="upper left", frameon=False, fontsize=7, labelspacing=.25)
    fig.subplots_adjust(left=.06, right=.995, bottom=.18, top=.90, wspace=.17)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(out / f"figure_validity_all_instances.{extension}", dpi=220)
    plt.close(fig)
    pd.DataFrame(counts).to_csv(out / "scatter_counts.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "synthetic")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.data, fresh_directory(args.out, args.data))


if __name__ == "__main__":
    main()
