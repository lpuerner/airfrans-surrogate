"""Check the distribution of Re and AoA in the data sets of each task.

Prints the number of cases per bin and Kolmogorov-Smirnov (KS) tests against a uniform distribution.
Usage: python analysis/check_splits.py   (needs only data/processed/splits.json)
Output: results/figures/splits/{scarce,reynolds,aoa}.png
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import ks_2samp, kstest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import NU, TASKS, case_params, load_splits  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out = Path("results/figures/splits")
out.mkdir(parents=True, exist_ok=True)
PARAMS = {"Re": ("Re [million]", np.linspace(2, 6, 9)), "aoa": ("AoA [°]", np.linspace(-5, 15, 9)),
          "thickness": ("thickness [% chord]", np.linspace(5, 20, 9))}

for task in TASKS:
    P = {}
    for name, cases in load_splits(task).items():
        if cases:
            q = [case_params(c) for c in cases]
            P[name] = {"Re": np.array([c["U"] for c in q]) / NU / 1e6, "aoa": np.array([c["aoa"] for c in q]),
                       "thickness": np.array([c["thickness"] for c in q]), "5-digit": np.array([c["family"] == "5-digit" for c in q])}
    print(f"\n=== {task} ===")
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), constrained_layout=True)
    for ax, (k, (label, bins)) in zip(axes, PARAMS.items()):
        for name, v in P.items():
            n, _ = np.histogram(v[k], bins)
            u = kstest(v[k], "uniform", args=(bins[0], bins[-1] - bins[0])).pvalue
            t = ks_2samp(v[k], P["train"][k]).pvalue
            print(f"{k:9s} {name:5s} cases per bin {n}  p(uniform) = {u:.3f}  p(same as train) = {t:.3f}")
            ax.hist(v[k], bins=bins, histtype="step", lw=2, density=True, label=f"{name} ({len(v[k])})")
        ax.set(xlabel=label, ylabel="density")
    for name, v in P.items():
        axes[3].scatter(v["Re"], v["aoa"], s=10, label=name)
    axes[3].set(xlabel="Re [million]", ylabel="AoA [°]")
    axes[0].legend()
    fig.suptitle(f"task {task}")
    fig.savefig(out / f"{task}.png", dpi=110)
    print("NACA 5-digit share [%]:", {n: round(100 * v["5-digit"].mean(), 1) for n, v in P.items()})
    print("correlation of Re and AoA:", {n: round(np.corrcoef(v["Re"], v["aoa"])[0, 1], 3) for n, v in P.items()})
