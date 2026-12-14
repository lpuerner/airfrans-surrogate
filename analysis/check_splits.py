"""Compare the training set, the validation set and the test set to find a bias.

Plots the input parameters per data set and the distribution of the target fields (sample of nodes per case).
Usage: python analysis/check_splits.py   (needs data/processed/splits.json and the .npz files)
Output: results/figures/splits/
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import TARGETS, case_params, load_case, load_splits  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out = Path("results/figures/splits")
out.mkdir(parents=True, exist_ok=True)
splits = load_splits()
P = {k: [case_params(c) for c in v] for k, v in splits.items()}

# Input parameters.
params = [("U", "U∞ [m/s]"), ("aoa", "AoA [°]"), ("thickness", "thickness [% chord]")]
fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), constrained_layout=True)
for ax, (k, label) in zip(axes, params):
    bins = np.linspace(min(p[k] for v in P.values() for p in v), max(p[k] for v in P.values() for p in v), 13)
    for name, v in P.items():
        ax.hist([p[k] for p in v], bins=bins, histtype="step", density=True, label=f"{name} ({len(v)})", lw=1.5)
    ax.set(xlabel=label, ylabel="density")
fam = {n: np.mean([p["family"] == "5-digit" for p in v]) * 100 for n, v in P.items()}
axes[-1].bar(list(fam), list(fam.values()), color=["C0", "C1", "C2"])
axes[-1].set(ylabel="NACA 5-digit cases [%]", ylim=(0, 100))
axes[0].legend()
fig.savefig(out / "parameters.png", dpi=130)

print("Kolmogorov-Smirnov test against the training set (p < 0.05: the distributions differ):")
for k, _ in params:
    for name in ("val", "test"):
        r = ks_2samp([p[k] for p in P["train"]], [p[k] for p in P[name]])
        print(f"  {k:10s} {name:5s} p = {r.pvalue:.3f}")
print("NACA 5-digit share [%]:", {k: round(v, 1) for k, v in fam.items()})

# Target fields: 2000 random nodes per case (seed 0).
rng = np.random.default_rng(0)
vals = {}
for name, v in splits.items():
    ys = [load_case(c)[1] for c in v]
    vals[name] = np.vstack([y[rng.choice(len(y), 2000, replace=False)] for y in ys])
fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), constrained_layout=True)
for j, (ax, k) in enumerate(zip(axes, TARGETS)):
    lo, hi = np.percentile(vals["train"][:, j], [0.5, 99.5])
    for name, a in vals.items():
        ax.hist(a[:, j], bins=np.linspace(lo, hi, 60), histtype="step", density=True, label=name, lw=1.5)
    ax.set(xlabel=k, yscale="log")
axes[0].legend()
fig.savefig(out / "targets.png", dpi=130)
print("figures in", out)
