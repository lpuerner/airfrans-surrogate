"""Compare two runs of the surrogate model on the validation set (never on the test set).

Usage: python analysis/compare_runs.py <run A> <run B>   (folders in results/runs/, with metrics_val.json)
Output: results/figures/compare/<run A>__<run B>/{loss,error,cases,surface_cp}.png and cases_val.csv
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import TARGETS, case_params, load_case, load_splits, load_stats  # noqa: E402
from predict import load_predictor  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLORS, GRAY = ["#257de0", "#f47230"], "#898781"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": GRID, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11, "legend.frameon": False})

runs = sys.argv[1:3]
R = [Path("results/runs") / r for r in runs]
cfg = [json.loads((r / "config.json").read_text()) for r in R]
assert cfg[0]["task"] == cfg[1]["task"], "the runs have different tasks"
names = load_splits(cfg[0]["task"])["val"]
out = Path("results/figures/compare") / "__".join(runs)
out.mkdir(parents=True, exist_ok=True)


pred = [load_predictor(r)[0] for r in R]
st = load_stats(R[0] / "stats.json")
P = [case_params(c) for c in names]
U = np.array([p["U"] for p in P])
E = np.zeros((2, len(names), 5))  # Normalized MSE per run and case: ux, uy, p, nut (volume), p (surface).
neg = np.zeros(2)
for n, c in enumerate(names):
    x, y, s = load_case(c)
    for k in range(2):
        f = pred[k](c, x)
        e = ((f - y) / st["std_out"]) ** 2
        E[k, n] = [*e[~s].mean(0), e[s, 2].mean()]
        neg[k] += (f[:, 3] < 0).mean() / len(names)
m = E[:, :, :4].mean(2)  # Mean of the four volume fields.

LABELS = ["ux", "uy", "p", "νt", "p surface"]
print(f"validation set, {len(names)} cases, normalized MSE")
for k in range(2):
    top = np.sort(m[k])[::-1]
    print(f"{runs[k]}: mean {E[k].mean(0).round(4)}  median {np.median(E[k], 0).round(4)}")
    print(f"  share of the 10 worst cases {top[:10].sum() / top.sum():.0%}, nodes with a negative nut {neg[k]:.1%}")
    print("  worst:", [(round(float(m[k, i]), 3), round(P[i]["U"], 1), round(P[i]["aoa"], 1), P[i]["family"], P[i]["thickness"]) for i in np.argsort(-m[k])[:5]])
print(f"{runs[1]} is better in {(m[1] < m[0]).sum()} of {len(names)} cases")
for lab, v, b in [("AoA", np.array([p["aoa"] for p in P]), [-5, 0, 5, 10, 15]), ("U", U, [30, 46, 62, 78, 94])]:
    for lo, hi in zip(b[:-1], b[1:]):
        q = (v >= lo) & (v < hi)
        print(f"  {lab} {lo}..{hi} ({q.sum()} cases): mean {m[0][q].mean():.4f} / {m[1][q].mean():.4f}, p {E[0][q, 2].mean():.4f} / {E[1][q, 2].mean():.4f}")
np.savetxt(out / "cases_val.csv", np.column_stack([names, m.T.round(6)]), fmt="%s", delimiter=",", header=f"case,{runs[0]},{runs[1]}", comments="")

# 1. Loss curves. The two scales have different units, thus one panel per run.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True, sharey=True)
for k, ax in enumerate(axes):
    d = np.genfromtxt(R[k] / "log.csv", delimiter=",", names=True)
    b = d["val_loss"].argmin()
    ax.semilogy(d["epoch"], d["train_loss"], color=COLORS[k], alpha=0.4, lw=1, label="training set")
    ax.semilogy(d["epoch"], d["val_loss"], color=COLORS[k], lw=1.5, label="validation set")
    ax.plot(d["epoch"][b], d["val_loss"][b], "o", ms=8, color=INK, mec="white", mew=2, label=f"best epoch {int(d['epoch'][b])}: {d['val_loss'][b]:.3f}")
    ax.set(title=runs[k], xlabel="epoch")
    ax.legend()
axes[0].set_ylabel("loss (volume + surface)")
fig.suptitle("Loss per epoch. The losses of the two runs have different scales: do not compare the panels.", fontsize=11)
fig.savefig(out / "loss.png", dpi=130)

# 2. Error per field with the values of the paper.
paper = json.loads((R[0] / "metrics_val.json").read_text()).get("paper_mlp_scarce_test")
bars = [(E[0].mean(0), COLORS[0], f"{runs[0]} (validation set)"), (E[1].mean(0), COLORS[1], f"{runs[1]} (validation set)")]
if paper:
    bars.append((np.array(list(paper.values())), GRAY, "paper MLP (test set, mean of 5 runs)"))
fig, ax = plt.subplots(figsize=(9.5, 4.5), constrained_layout=True)
for j, (v, col, lab) in enumerate(bars):
    pos = np.arange(5) + (j - (len(bars) - 1) / 2) * 0.27
    ax.bar(pos, v, 0.25, color=col, label=lab)
    for a, b in zip(pos, v):
        ax.text(a, b, f"{b:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
ax.set(xticks=range(5), xticklabels=LABELS, ylabel="normalized MSE", title="Error per field")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left")
fig.savefig(out / "error.png", dpi=130)

# 3. Error per validation case against the input parameters.
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True, sharey=True)
for ax, (lab, v) in zip(axes, [("AoA [°]", [p["aoa"] for p in P]), ("U∞ [m/s]", U), ("thickness [% chord]", [p["thickness"] for p in P])]):
    for k in range(2):
        ax.scatter(v, m[k], s=26, color=COLORS[k], edgecolor="white", lw=0.5, label=runs[k])
    ax.set(xlabel=lab, yscale="log")
axes[0].set_ylabel("normalized MSE (mean of 4 fields)")
axes[0].legend(loc="upper left")
fig.suptitle(f"Error of each case, validation set ({len(names)} cases)", fontsize=11)
fig.savefig(out / "cases.png", dpi=130)

# 4. Pressure coefficient on the surface for a median, a difficult and the worst validation case of run B.
order = np.argsort(m[1])
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
for ax, (lab, i) in zip(axes, [("median case", order[len(order) // 2]), ("90 % of the cases are better", order[int(0.9 * len(order))]), ("worst case", order[-1])]):
    x, y, s = load_case(names[i])
    q = 0.5 * U[i] ** 2
    ax.scatter(x[s, 0], y[s, 2] / q, s=14, color=INK, label="reference solution")
    for k in range(2):
        ax.scatter(x[s, 0], pred[k](names[i], x)[s, 2] / q, s=5, color=COLORS[k], label=runs[k])
    ax.invert_yaxis()
    ax.set(title=f"{lab}: U∞ {U[i]:.1f} m/s, AoA {P[i]['aoa']:.1f}°, {P[i]['thickness']:.1f} % thick", xlabel="x [m]")
axes[0].set_ylabel("Cp on the surface (axis reversed)")
axes[0].legend(markerscale=1.5)
fig.suptitle(f"Pressure on the surface, validation cases selected with the error of {runs[1]}", fontsize=11)
fig.savefig(out / "surface_cp.png", dpi=130)
print("figures in", out)
