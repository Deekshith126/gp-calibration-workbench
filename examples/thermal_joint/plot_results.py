"""Render three checks from saved CSV outputs. Requires the optional plot extra."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def col(records, key):
    return np.array([float(r[key]) for r in records])


def draw(run, out):
    sim = rows(run / "sim_validation.csv")
    grid = rows(run / "posterior_grid.csv")
    bench = rows(run / "bench_validation.csv")
    ink, blue, grey = "#243441", "#236582", "#73818a"
    with plt.rc_context({"font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": grey, "text.color": ink, "axes.labelcolor": ink,
                         "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9), constrained_layout=True)
        ax = axes[0]
        actual = col(sim, "actual_log10")
        trend_error = col(sim, "engineering_trend_log10") - actual
        gp_error = col(sim, "gp_mean_log10") - actual
        ax.axhline(0, color=grey, lw=0.8)
        ax.scatter(actual, trend_error, marker="x", s=20, color=grey, label="Engineering trend")
        ax.scatter(actual, gp_error, s=15, color=blue, label="Trend + GP")
        ax.set(title="Held-out simulator error", xlabel="Reference life (log₁₀ cycles)",
               ylabel="Predicted − reference (log₁₀ cycles)")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[1]
        x, y = col(grid, "thermal_restraint"), col(grid, "pressure_factor")
        xs, ys = np.unique(x), np.unique(y)
        z = col(grid, "mass").reshape(len(xs), len(ys)).T
        order = np.sort(z.ravel())[::-1]
        cutoffs = [order[np.searchsorted(order.cumsum(), q)] for q in (0.90, 0.50)]
        if 0 < cutoffs[0] < cutoffs[1] < z.max():
            ax.contourf(xs, ys, z, levels=[*cutoffs, z.max()], colors=["#c9e1e9", "#6dabc0"])
            ax.contour(xs, ys, z, levels=cutoffs, colors=blue, linewidths=0.9)
            region = z >= order[np.searchsorted(order.cumsum(), 0.995)]
            iy, ix = np.where(region)
            ax.set_xlim(xs[max(0, ix.min() - 1)], xs[min(len(xs) - 1, ix.max() + 1)])
            ax.set_ylim(ys[max(0, iy.min() - 1)], ys[min(len(ys) - 1, iy.max() + 1)])
            ax.legend(handles=[Patch(color="#c9e1e9", label="90% mass"),
                               Patch(color="#6dabc0", label="50% mass"),
                               Line2D([0], [0], color=ink, marker="+", lw=0, label="Mean")],
                      loc="upper right", frameon=False, fontsize=8)
        else:
            ax.pcolormesh(xs, ys, z, cmap="Blues", shading="nearest")
        ax.plot(np.dot(x, col(grid, "mass")), np.dot(y, col(grid, "mass")), "+", color=ink, ms=9)
        ax.set(title="Joint parameter posterior", xlabel="Thermal restraint", ylabel="Pressure factor")

        ax = axes[2]
        groups = {}
        for row in bench:
            groups.setdefault(row["condition_id"], []).append(row)
        ordered = sorted(groups, key=lambda k: np.median(col(groups[k], "specimen_median_cycles")))
        for j, key in enumerate(ordered):
            group = groups[key]
            offsets = np.linspace(-0.14, 0.14, len(group)) if len(group) > 1 else [0]
            for offset, row in zip(offsets, group):
                ypos = j + offset
                ax.plot([float(row["specimen_q05_cycles"]), float(row["specimen_q95_cycles"])],
                        [ypos, ypos], color=blue, lw=2.0)
                ax.scatter(float(row["observed_cycles"]), ypos, color=ink, s=15, zorder=3)
        ax.set_yticks(range(len(ordered)), ordered)
        ax.set_xscale("log")
        ax.set(title="Held-out specimen life", xlabel="Cycles to failure", ylabel="Test condition")
        ax.legend(handles=[Line2D([0], [0], color=blue, label="90% prediction interval"),
                           Line2D([0], [0], color=ink, marker="o", lw=0, ms=4, label="Observed life")],
                  frameon=False, fontsize=8, loc="lower right")
        for ax in axes:
            ax.title.set_fontweight("semibold")
            ax.grid(axis="y", color=grey, alpha=0.13, linewidth=0.6)
            ax.set_axisbelow(True)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.run, args.out)
