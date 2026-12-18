"""Plot the training loss and the validation loss of several runs in one figure.

Usage: python analysis/plot_losses.py <output file> <run> [<run> ...]
A run is the name of a folder in results/runs/ or a complete path, for example a folder on Google Drive.
CAUTION: Compare only runs with the same --scale. The loss of a different scale has different units.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import median_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import overfitting_rate  # noqa: E402

out, runs = Path(sys.argv[1]), sys.argv[2:]
R = [Path("results/runs") / r for r in runs]
assert len({json.loads((r / "config.json").read_text()).get("scale", "std") for r in R}) == 1, "the runs have different scales"
D = [np.genfromtxt(r / "log.csv", delimiter=",", names=True) for r in R]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e7e7e7", "legend.frameon": False})
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
print("run, epoch: train / val (median of 25 epochs)")
for r, d, col in zip(runs, D, COLORS):
    lab = Path(r).name.replace("mlp_bn_", "").replace("_1600", "")
    t, v = median_filter(d["train_loss"], 25, mode="nearest"), median_filter(d["val_loss"], 25, mode="nearest")
    for ax, raw, y in ((axes[0], d["train_loss"], t), (axes[1], d["val_loss"], v)):
        ax.semilogy(d["epoch"], raw, color=col, alpha=0.15, lw=0.8)
        ax.semilogy(d["epoch"], y, color=col, lw=2, label=lab)
    axes[2].plot(d["epoch"], v / t, color=col, lw=2, label=lab)
    b = d["val_loss"].argmin()
    print(f"{lab:20s}", "  ".join(f"{e}: {t[e - 1]:.4f}/{v[e - 1]:.4f}" for e in (100, 200, 400, 600, 800, 1000, 1200, 1400, 1600) if e <= len(d)),
          f"| best epoch {int(d['epoch'][b])}: {d['val_loss'][b]:.4f} | overfitting rate (last 25 epochs) {overfitting_rate(d):.1f}")
for ax in axes[:2]:
    ax.set_ylim(min(a.get_ylim()[0] for a in axes[:2]), max(a.get_ylim()[1] for a in axes[:2]))
axes[0].set(title="Loss on the training set", ylabel="loss (volume + surface)")
axes[1].set(title="Loss on the validation set")
axes[2].set(title="Overfitting: validation loss / training loss")
for ax in axes:
    ax.set_xlabel("epoch")
axes[0].legend()
fig.suptitle("Thick line: median of 25 epochs. Thin line: each epoch.", fontsize=11)
fig.savefig(out, dpi=110)
