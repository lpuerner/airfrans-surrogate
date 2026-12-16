"""Compare several runs on the validation set (never on the test set).

Usage: python analysis/summarize_runs.py <output name> <run> [<run> ...]   (the first run is the baseline)
Run src/evaluate.py and src/forces.py for each run first.
Output: results/figures/compare/<output name>/{summary.csv,error.png,near_wall.png}
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import case_params, load_case, load_splits, load_stats  # noqa: E402
from predict import load_predictor  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out = Path("results/figures/compare") / sys.argv[1]
out.mkdir(parents=True, exist_ok=True)
runs = sys.argv[2:]
R = [Path("results/runs") / r for r in runs]
short = [r.replace("mlp_bn_", "").replace("_1600", "") for r in runs]
names = load_splits("scarce")["val"]

cols = ["ux", "uy", "p", "nut", "p_surface", "cl_rel_error", "cl_spearman", "cd_rel_error", "cd_spearman", "train_loss", "val_loss", "epoch_time_s"]
T = []
for r in R:
    m, f = json.loads((r / "metrics_val.json").read_text()), json.loads((r / "forces_val.json").read_text())
    assert m["cases"] == f["cases"] == len(names) and m["split"] == f["split"] == "val"
    d = np.genfromtxt(r / "log.csv", delimiter=",", names=True)
    b = d["val_loss"].argmin()
    T.append([*m["mse_volume_normalized"].values(), m["mse_surface_normalized"]["p"], f["cl"]["rel_error"], f["cl"]["spearman"],
              f["cd"]["rel_error"], f["cd"]["spearman"], d["train_loss"][b], d["val_loss"][b], np.median(d["epoch_time_s"])])
T = np.array(T)
np.savetxt(out / "summary.csv", np.column_stack([runs, T.round(5)]), fmt="%s", delimiter=",", header="run," + ",".join(cols), comments="")
print(f"{'validation set':22s}" + "".join(f"{c:>13s}" for c in cols))
for s, t in zip(short, T):
    print(f"{s:22s}" + "".join(f"{v:13.4f}" for v in t))

# Error per case and mean speed per distance range.
pred = [load_predictor(r)[0] for r in R]
st = load_stats(R[0] / "stats.json")
bins = np.logspace(-6, -1, 21)
E, total, count, neg = np.zeros((len(R), len(names), 4)), np.zeros((len(R) + 1, 20)), np.zeros(20), np.zeros(len(R))
for n, c in enumerate(names):
    x, y, s = load_case(c)
    u = case_params(c)["U"]
    b = np.digitize(x[:, 4], bins) - 1
    q = ~s & (b >= 0) & (b < 20) & (x[:, 0] > 0.02) & (x[:, 0] < 0.98)
    count += np.bincount(b[q], minlength=20)
    for k, f in enumerate([y] + [p(c, x) for p in pred]):
        total[k] += np.bincount(b[q], np.linalg.norm(f[q, :2], axis=1) / u, minlength=20)
        if k:
            E[k - 1, n] = (((f - y)[~s] / st["std_out"]) ** 2).mean(0)
            neg[k - 1] += (f[:, 3] < 0).mean() / len(names)
m = E.mean(2)
print("\nmean of the 4 volume fields: mean, median, share of the 10 worst cases, better cases than the first run, nodes with a negative nut")
for k, s in enumerate(short):
    print(f"{s:22s} {m[k].mean():.4f} {np.median(m[k]):.4f} {np.sort(m[k])[-10:].sum() / m[k].sum():5.0%} {(m[k] < m[0]).sum():4d} {neg[k]:5.0%}")
ok = count > 0
mid, speed = np.sqrt(bins[1:] * bins[:-1])[ok] * 1e6, total[:, ok] / count[ok]
print("\nspeed / Uinf for each distance in um\n" + " " * 22 + "".join(f"{v:8.0f}" for v in mid[:12]))
for s, v in zip(["reference"] + short, speed):
    print(f"{s:22s}" + "".join(f"{w:8.3f}" for w in v[:12]))

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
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
fig.suptitle(f"Validation set ({len(names)} cases), 1600 epochs, normalized MSE of the volume nodes")
fig.savefig(out / "error.png", dpi=110)

fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
for k, s in enumerate(short):
    ax.semilogx(mid, speed[k + 1], color=COLORS[k], lw=1.8, marker="o", ms=3, label=s)
ax.semilogx(mid, speed[0], color="#191919", lw=3, label="reference solution", zorder=1)
ax.set(xlabel="distance from the surface [µm]", ylabel="speed / U∞", title=f"Mean speed near the surface, validation set ({len(names)} cases)")
ax.legend(frameon=False)
fig.savefig(out / "near_wall.png", dpi=120)
