"""Compare several runs on the test set or the validation set.

Usage: python analysis/summarize_runs.py <output name> <run> [<run> ...] [--split test]   (the first run is the baseline)
Run src/evaluate.py with the same --split for each run first. This script only reads the saved results.
Output: results/figures/compare/<output name>/{summary.csv,error.png,near_wall.png}
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import load_splits, overfitting_rate  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("runs", nargs="+")
ap.add_argument("--split", default="test", choices=["val", "test"])
a = ap.parse_args()
label = {"val": "validation set", "test": "test set"}[a.split]
out = Path("results/figures/compare") / a.name
out.mkdir(parents=True, exist_ok=True)
runs = a.runs
R = [Path("results/runs") / r for r in runs]
short = [r.replace("mlp_bn_", "").replace("_1600", "") for r in runs]
names = load_splits("scarce")[a.split]

cols = ["ux", "uy", "p", "nut", "p_surface", "cl_rel_error", "cl_spearman", "cd_rel_error", "cd_spearman", "train_loss", "val_loss", "overfitting", "epoch_time_s"]
T = []
for r in R:
    m, f = json.loads((r / f"metrics_{a.split}.json").read_text()), json.loads((r / f"forces_{a.split}.json").read_text())
    assert m["cases"] == f["cases"] == len(names) and m["split"] == f["split"] == a.split
    loss = [np.nan] * 4  # Trained models of other authors have no log.
    if (r / "log.csv").exists():
        d = np.genfromtxt(r / "log.csv", delimiter=",", names=True)
        b = d["val_loss"].argmin()
        loss = [d["train_loss"][b], d["val_loss"][b], overfitting_rate(d), np.median(d["epoch_time_s"])]
    T.append([*m["mse_volume_normalized"].values(), m["mse_surface_normalized"]["p"], f["cl"]["rel_error"], f["cl"]["spearman"],
              f["cd"]["rel_error"], f["cd"]["spearman"], *loss])
T = np.array(T)
np.savetxt(out / "summary.csv", np.column_stack([runs, T.round(5)]), fmt="%s", delimiter=",", header="run," + ",".join(cols), comments="")
print(f"{label:22s}" + "".join(f"{c:>13s}" for c in cols))
for s, t in zip(short, T):
    print(f"{s:22s}" + "".join(f"{v:13.4f}" for v in t))

# Error per case and mean speed per distance range.
C = [np.genfromtxt(r / f"cases_{a.split}.csv", delimiter=",", skip_header=1, usecols=range(1, 10)) for r in R]
E, neg = np.array([c[:, :4] for c in C]), [c[:, 8].mean() for c in C]
W = [np.genfromtxt(r / f"near_wall_{a.split}.csv", delimiter=",", names=True) for r in R]
m = E.mean(2)
print("\nmean of the 4 volume fields: mean, median, share of the 10 worst cases, better cases than the first run, nodes with a negative nut")
for k, s in enumerate(short):
    print(f"{s:22s} {m[k].mean():.4f} {np.median(m[k]):.4f} {np.sort(m[k])[-10:].sum() / m[k].sum():5.0%} {(m[k] < m[0]).sum():4d} {neg[k]:5.0%}")
mid, speed = W[0]["distance_um"], [W[0]["reference"]] + [w["prediction"] for w in W]
print("\nspeed / Uinf for each distance in um\n" + " " * 22 + "".join(f"{v:8.0f}" for v in mid[:12]))
for s, v in zip(["reference"] + short, speed):
    print(f"{s:22s}" + "".join(f"{w:8.3f}" for w in v[:12]))

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#7a5c3e"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e7e7e7"})
panels = [("ux", "ux, MSE"), ("uy", "uy, MSE"), ("p", "p, MSE"), ("nut", "νt, MSE"), ("p_surface", "p surface, MSE"),
          ("cl_rel_error", "CL, mean relative error"), ("cd_rel_error", "CD, mean relative error"), ("cd_spearman", "CD, Spearman (higher is better)")]
fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), constrained_layout=True, sharey=True)
for ax, (c, title) in zip(axes.flat, panels):
    v = T[:, cols.index(c)]
    ax.barh(range(len(v)), v, 0.7, color=COLORS[: len(v)])
    for i, w in enumerate(v):
        ax.text(max(w, 0), i, f" {w:.3f}", va="center", fontsize=9)
    ax.set(title=title, yticks=range(len(v)), yticklabels=short, xlim=(min(0, v.min()), v.max() * 1.2))
    ax.grid(axis="y", visible=False)
axes[0, 0].invert_yaxis()
fig.suptitle(f"{label.capitalize()} ({len(names)} cases), normalized MSE of the volume nodes")
fig.savefig(out / "error.png", dpi=110)

fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
for k, s in enumerate(short):
    ax.semilogx(mid, speed[k + 1], color=COLORS[k], lw=1.8, marker="o", ms=3, label=s)
ax.semilogx(mid, speed[0], color="#191919", lw=3, label="reference solution", zorder=1)
ax.set(xlabel="distance from the surface [µm]", ylabel="speed / U∞", title=f"Mean speed near the surface, {label} ({len(names)} cases)")
ax.legend(frameon=False)
fig.savefig(out / "near_wall.png", dpi=120)
