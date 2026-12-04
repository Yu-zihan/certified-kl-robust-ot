"""Recreate the manuscript's five-set comparison using shared LV functions.

Polygon geometry, smooth KL contours, colors and layout follow the original
manuscript figure. The LV parameters are recomputed through src.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from src.lv_certificates import lv_balls

# B is the nominal class distribution. V maps probabilities to the triangle.
B = np.array([0.50, 0.30, 0.20])
V = np.array([[0., 0.], [1., 0.], [.5, np.sqrt(3) / 2]])
RADII = (0.10, 0.35, 0.80)


def kl(q):
    """Nominal-first KL for plotting points in the open simplex."""
    return np.sum(B * np.log(B / np.asarray(q)), axis=-1)


def boundary(budget):
    theta = np.linspace(0, 2 * np.pi, 2400, endpoint=False)
    u = np.array([1., -1., 0.]) / np.sqrt(2)
    v = np.array([1., 1., -2.]) / np.sqrt(6)
    directions = np.cos(theta)[:, None] * u + np.sin(theta)[:, None] * v
    with np.errstate(divide="ignore"):
        hi = np.where(directions < 0, -B / directions, np.inf).min(1) * (1 - 1e-12)
    lo = np.zeros_like(hi)
    for _ in range(65):
        mid = (lo + hi) / 2
        inside = kl(B + mid[:, None] * directions) <= budget
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    return B + lo[:, None] * directions


def vertices(lower):
    """Triangle vertices for q >= lower, without a raster contour."""
    return lower + (1.0-lower.sum()) * np.eye(3)


def build_panels():
    """Compute the four LV triangles and the KL contour in each panel."""
    panels, records = [], []
    for budget in RADII:
        sharp, recentered = lv_balls(B, budget, inner="sharp")
        conservative, _ = lv_balls(B, budget, inner="simple")
        # The largest same-center retained mass t satisfies t*b_i <= l_i
        # for every coordinate, hence t = min_i l_i/b_i.
        fixed_scale = float(np.min(recentered["lower"] / B))
        lower = dict(basic=conservative["lower"], sharp=sharp["lower"],
                     rec=recentered["lower"], std=fixed_scale*B)
        panel = {}
        for name in lower:
            panel[name] = vertices(lower[name])
        panel["budget"] = budget
        panel["exact"] = boundary(budget)
        residual = float(np.max(np.abs(kl(panel["exact"])-budget)))
        if (residual > 1e-10 or np.max(kl(panel["sharp"])) > budget+1e-10
                or np.min(panel["exact"]-lower["rec"]) < -1e-10
                or np.min(panel["basic"]-lower["sharp"]) < -1e-10
                or np.min(panel["rec"]-lower["std"]) < -1e-10):
            raise RuntimeError("Simplex geometry failed its set-inclusion checks")
        panels.append(panel)
        saved_vertices = {}
        for name in lower:
            saved_vertices[name] = panel[name].tolist()
        records.append({"rho": budget,
                        "max_kl_boundary_residual": residual,
                        "vertices": saved_vertices})
    return panels, records


COL = dict(ink="#293941", muted="#78868F", border="#9AA4AA", grid="#E9EDF0",
           basic="#478D80", basic_fill="#D4E9DF",
           sharp="#176A48", sharp_fill="#E8F2E7",
           exact="#CF8235", exact_fill="#F9EBD5",
           rec="#397EAD", rec_fill="#E7F0F8", std="#9575AE", std_fill="#F3EFF7")
LS_REC = (0, (4.5, 2.5))
LS_STD = (0, (6.5, 2.2, 1.3, 2.2))
LS_BASIC = (0, (3.5, 2.0))
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "cm",
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def outline(ax, points, color, lw=1.5, ls="-", zorder=1):
    """Draw the closed boundary of one triangle or KL contour."""
    closed_points = np.vstack([points, points[0]])
    ax.plot(closed_points[:, 0], closed_points[:, 1],
            color=color, lw=lw, ls=ls, zorder=zorder)


def draw(ax, panel):
    ax.set(xlim=(-.09, 1.09), ylim=(-.075, 1.065), aspect="equal")
    ax.axis("off")
    for mass in (.25, .50, .75):
        for i in range(3):
            j, k = [j for j in range(3) if j != i]
            q = np.zeros((2, 3))
            q[:, i] = mass
            q[0, j], q[1, k] = 1 - mass, 1 - mass
            coordinates = q @ V
            ax.plot(coordinates[:, 0], coordinates[:, 1],
                    lw=.5, color=COL["grid"], zorder=0)
    for key in ("std", "rec", "exact", "sharp", "basic"):
        ax.add_patch(Polygon(panel[key] @ V, closed=True,
                             facecolor=COL[key + "_fill"], edgecolor="none", zorder=1))
    outline(ax, V, color=COL["border"], lw=.9, zorder=2)
    outline(ax, panel["std"] @ V, color=COL["std"], lw=1.5, ls=LS_STD, zorder=3)
    outline(ax, panel["rec"] @ V, color=COL["rec"], lw=1.45, ls=LS_REC, zorder=4)
    outline(ax, panel["exact"] @ V, color=COL["exact"], lw=1.65, zorder=5)
    outline(ax, panel["sharp"] @ V, color=COL["sharp"], lw=1.65, zorder=6)
    outline(ax, panel["basic"] @ V, color=COL["basic"], lw=1.3, ls=LS_BASIC, zorder=7)
    nominal_point = B @ V
    ax.scatter(nominal_point[0], nominal_point[1], s=17, color=COL["ink"],
               edgecolor="white", linewidth=.5, zorder=8)
    for x, y, label in [(0, -.040, r"$e_1$"), (1, -.040, r"$e_2$"), (.5, .904, r"$e_3$")]:
        ax.text(x, y, label, ha="center", va="center", fontsize=10.4, color=COL["muted"])
    ax.text(.5, 1.005, rf'$\epsilon^{{\mathrm{{KL}}}}={panel["budget"]:.2f}$',
            ha="center", va="center", fontsize=14, color=COL["ink"])


def simplex_figure(destination):
    """Render the manuscript figure from freshly computed LV parameters."""
    destination = Path(destination)
    panels, records = build_panels()
    n = len(panels)
    fig = plt.figure(figsize=(3.45 * n, 4.00), facecolor="white")
    left, right, gap = .018, .018, .004
    width = (1 - left - right - (n - 1) * gap) / n
    for index in range(n):
        ax = fig.add_axes([left + index * (width + gap), .20, width, .78])
        draw(ax, panels[index])
    # Matplotlib fills legend columns first: each row groups related sets.
    handles = [Line2D([], [], color=COL["basic"], lw=1.3, ls=LS_BASIC),
               Line2D([], [], color=COL["rec"], lw=1.45, ls=LS_REC),
               Line2D([], [], color=COL["sharp"], lw=1.65),
               Line2D([], [], color=COL["std"], lw=1.5, ls=LS_STD),
               Line2D([], [], color=COL["exact"], lw=1.65),
               Line2D([], [], color=COL["ink"], marker="o", markersize=4, linestyle="none")]
    labels = ["LV inner (conservative)", "Recentered LV outer",
              "LV inner (sharp)", "LV outer (same center)", "KL", r"Empirical $b$"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .015),
                        ncol=3, frameon=False, fontsize=9.5, handlelength=2.4,
                        columnspacing=2.3, handletextpad=.65, labelspacing=.7)
    # Fixed margins and legend position match the manuscript figure.
    fig.savefig(destination / "figure_kl_inner_outers_3panels.pdf", facecolor="white", metadata={
        "Title": "Sharp LV inner and standard/recentered LV outer approximations"})
    plt.close(fig)
    (destination / "simplex_geometry.json").write_text(json.dumps(
        dict(nominal=B.tolist(), panels=records), indent=2) + "\n")


def main():
    from experiments.common import DATA, fresh_directory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="New empty output directory outside experiments/data/")
    args = parser.parse_args()
    destination = fresh_directory(args.out, DATA)
    simplex_figure(destination)
    print(destination / "figure_kl_inner_outers_3panels.pdf")


if __name__ == "__main__":
    main()
