"""Plot the speed near the surface: reference solution against the predictions of two runs (validation set only).

Usage: python analysis/plot_near_wall.py <run A> <run B> [case name]   (default: median case of cases_val.csv)
Output: results/figures/compare/<run A>__<run B>/near_wall.png
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import case_params, load_case, load_splits, load_stats  # noqa: E402
from predict import load_predictor  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

runs = sys.argv[1:3]
out = Path("results/figures/compare") / "__".join(runs)
names = load_splits("scarce")["val"]
if len(sys.argv) > 3:
    case = sys.argv[3]
    assert case in names, "the case is not in the validation set"
else:
    t = sorted((out / "cases_val.csv").read_text().split()[1:], key=lambda r: float(r.split(",")[2]))
    case = t[len(t) // 2].split(",")[0]
pred = [load_predictor(Path("results/runs") / r)[0] for r in runs]
STYLE = [("reference solution", "#191919"), (runs[0], "#257de0"), (runs[1], "#f47230")]


def speeds(name):
    x, y, s = load_case(name)
    u = case_params(name)["U"]
    return x, s, [np.linalg.norm(f[:, :2], axis=1) / u for f in (y, pred[0](name, x), pred[1](name, x))]


x, s, V = speeds(case)
p = case_params(case)
# Profile: the nodes on the line normal to the upper surface at x = 0.5 m.
up = np.flatnonzero(s & (x[:, 6] > 0.5))
w = up[np.abs(x[up, 0] - 0.5).argmin()]
n = x[w, 5:7] / np.linalg.norm(x[w, 5:7])
d = x[:, :2] - x[w, :2]
h, tang = d @ n, np.abs(d @ [-n[1], n[0]])
half = 0.5 * np.sort(np.linalg.norm(x[up, :2] - x[w, :2], axis=1))[1]
line = np.flatnonzero((h > 0) & (h < 0.1) & (tang < half) & ~s)
line = line[np.argsort(h[line])]
first = np.flatnonzero(~s & (x[:, 4] < 3e-6))  # First layer of nodes, both sides.

# Mean over all validation cases, for each distance range.
bins = np.logspace(-6, -1, 26)
total, count = np.zeros((3, 25)), np.zeros(25)
for c in names:
    xc, sc, vc = speeds(c)
    b = np.digitize(xc[:, 4], bins) - 1
    q = ~sc & (b >= 0) & (b < 25) & (xc[:, 0] > 0.02) & (xc[:, 0] < 0.98)
    count += np.bincount(b[q], minlength=25)
    for k in range(3):
        total[k] += np.bincount(b[q], vc[k][q], minlength=25)
ok = count > 0
mid, mean = np.sqrt(bins[1:] * bins[:-1])[ok], total[:, ok] / count[ok]

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e7e7e7", "axes.titlesize": 11, "legend.frameon": False})
fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
for k, (lab, col) in enumerate(STYLE):
    kw = dict(color=col, label=lab, lw=2, marker="o", ms=4)
    ax[0, 0].plot(h[line] * 1e3, V[k][line], **kw)
    ax[0, 1].semilogx(h[line] * 1e6, V[k][line], **kw)
    ax[1, 0].scatter(x[first, 0], V[k][first], s=8, color=col, label=lab)
    ax[1, 1].semilogx(mid * 1e6, mean[k], **kw)
ax[0, 0].set(title="Profile at x = 0.5 m, upper surface, linear distance", xlabel="distance from the surface [mm]", ylabel="speed / U∞", xlim=(0, 40))
ax[0, 1].set(title="Same profile, logarithmic distance", xlabel="distance from the surface [µm]")
ax[1, 0].set(title="First layer of nodes (about 2 µm), along the airfoil", xlabel="x [m]", ylabel="speed / U∞")
ax[1, 1].set(title=f"Mean of all {len(names)} validation cases, 0.02 m < x < 0.98 m", xlabel="distance from the surface [µm]")
ax[0, 0].legend()
fig.suptitle(f"Speed near the surface. Case: U∞ {p['U']:.1f} m/s, AoA {p['aoa']:.1f}°, {p['thickness']:.1f} % thick (validation set)")
fig.savefig(out / "near_wall.png", dpi=120)
for j in range(len(mid)):
    print(f"{mid[j] * 1e6:10.1f} um  share of nodes {count[ok][j] / count.sum():.3f}  speed/U: " + "  ".join(f"{mean[k, j]:.3f}" for k in range(3)))

# What the model sees: normalized inputs on the line.
st = load_stats(Path("results/runs") / runs[1] / "stats.json")
z = (x - st["mean_in"][:7]) / st["std_in"][:7]
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("inputs x y ux uy dist nx ny; surface node then nodes on the line")
for i in [w, *line[[0, 1, 2, 5, 10, 20]], line[np.abs(h[line] - 1e-2).argmin()]]:
    print(f"{x[i, 4] * 1e6:9.2f} um", z[i], " speed/U ref, A, B:", *[f"{v[i]:.3f}" for v in V])
