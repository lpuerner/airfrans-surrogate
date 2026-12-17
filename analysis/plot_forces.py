"""Draw the regression plots of CD and CL for several runs on the test set or the validation set.

Usage: python analysis/plot_forces.py <output folder> <run> [<run> ...] [--split test]   (run src/evaluate.py for each run first)
Output: forces_all.png (all runs in one plot) and forces_grid.png (one column per run, same axes)
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("runs", nargs="+")
ap.add_argument("--split", default="test", choices=["val", "test"])
a = ap.parse_args()
out, runs, split = a.out, a.runs, a.split
label = {"val": "Validation set", "test": "Test set"}[split]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e7e7e7"})
V = []
for r in runs:
    a = np.loadtxt(Path("results/runs") / r / f"forces_{split}.csv", delimiter=",", skiprows=1, usecols=range(1, 7))
    V.append({"CD (drag)": (a[:, 0] + a[:, 1], a[:, 3] + a[:, 4]), "CL (lift)": (a[:, 2], a[:, 5])})
short = [r.replace("mlp_bn_", "").replace("_1600", "") for r in runs]


def draw(ax, k, i, label):
    x, y = V[i][k]
    b, c = np.polyfit(x, y, 1)
    t = np.array([x.min(), x.max()])
    ax.scatter(x, y, s=24, color=COLORS[i], alpha=0.35, lw=0)
    ax.plot(t, b * t + c, color=COLORS[i], lw=2.2, label=label.format(b=b, c=c, s=spearmanr(x, y)[0], e=np.mean(np.abs((y - x) / x))))


def identity(ax, k):
    x = V[0][k][0]
    pad = 0.04 * np.ptp(x)
    t = np.array([x.min() - pad, x.max() + pad])
    ax.plot(t, t, color="#191919", lw=1.5, ls="--", label="perfect prediction")
    ax.set_xlim(t)


n = len(V[0]["CD (drag)"][0])
fig, axes = plt.subplots(1, 2, figsize=(17, 7.5), constrained_layout=True)
for ax, k in zip(axes, V[0]):
    identity(ax, k)
    for i, s in enumerate(short):
        draw(ax, k, i, s + ": {b:.2f} x {c:+.3f}, Spearman {s:.3f}")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.35 * (hi - lo))  # Space for the legend.
    ax.set(xlabel=f"{k}, reference solution", ylabel=f"{k}, prediction", title=k)
    ax.legend(frameon=True, framealpha=0.85, edgecolor="white", fontsize=9, loc="upper left")
fig.suptitle(f"{label} ({n} cases). Each point is one case, each line is the regression line of one run.")
fig.savefig(out / "forces_all.png", dpi=110)

fig, axes = plt.subplots(2, len(runs), figsize=(3.3 * len(runs), 7.2), constrained_layout=True, sharey="row", squeeze=False)
for row, k in zip(axes, V[0]):
    for i, ax in enumerate(row):
        identity(ax, k)
        draw(ax, k, i, "{b:.2f} x {c:+.3f}")
        x, y = V[i][k]
        ax.set_title(f"{short[i]}\nerror {np.mean(np.abs((y - x) / x)):.0%}, Spearman {spearmanr(x, y)[0]:.3f}", fontsize=10)
        ax.set_xlabel(f"{k}, reference")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    row[0].set_ylabel(f"{k}, prediction")
fig.suptitle(f"{label} ({n} cases), same axes for all runs")
fig.savefig(out / "forces_grid.png", dpi=110)
