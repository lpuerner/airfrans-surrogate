"""Draw the 5 shape inputs (camber at 4 positions, maximum thickness) on three airfoils of the training and validation sets.

Usage: python analysis/plot_shape.py
Output: results/figures/shape_inputs.png
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import case_params, load_case, load_splits  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

POS = np.array([0.10, 0.25, 0.50, 0.75])
BLUE, ORANGE, GRAY, INK = "#257de0", "#d9541e", "#8a8a8a", "#191919"
SHOW = [("4-digit airfoil with camber", [4.618, 3.827, 10.191]), ("5-digit airfoil with camber", [3.243, 6.962, 0.0, 10.641]),
        ("4-digit airfoil with position number 0: no camber", [5.283, 0.0, 8.444])]
sp = load_splits("scarce")
cases = {tuple(case_params(c)["naca"]): c for c in sp["train"] + sp["val"]}

fig, axes = plt.subplots(3, 1, figsize=(13, 12), constrained_layout=True, sharex=True, sharey=True)
for ax, (title, naca) in zip(axes, SHOW):
    x, _, s = load_case(cases[tuple(naca)])
    q = x[s]
    up, low = (q[m][np.argsort(q[m][:, 0])] for m in (q[:, 6] > 0, q[:, 6] < 0))
    g = np.linspace(0.002, 0.998, 500)
    u, l = (100 * np.interp(g, a[:, 0], a[:, 1]) for a in (up, low))
    camber, i = (u + l) / 2, np.argmax(u - l)
    ax.fill_between(100 * g, l, u, color="#e9eef5", lw=0)
    outline = 100 * np.vstack([low[::-1, :2], up[:, :2], low[-1:, :2]])
    ax.plot(outline[:, 0], outline[:, 1], color=INK, lw=1.8)
    ax.plot([0, 100], [0, 0], color=GRAY, lw=1.2, ls="--")
    ax.plot(100 * g, camber, color=BLUE, lw=2.2)
    c = np.interp(POS, g, camber) + 0.0
    for k, (p, v) in enumerate(zip(100 * POS, c), 1):
        ax.plot([p, p], [-10.2, 0], color=BLUE, lw=0.8, ls=":")
        ax.plot([p, p], [0, v], color=BLUE, lw=4, solid_capstyle="butt")
        ax.plot(p, v, "o", color=BLUE, ms=8, mec="white", mew=1.2)
        ax.text(p, -10.6, f"camber {k}, at {p:.0f} %\n{abs(v) if abs(v) < 0.05 else v:.1f} %", color=BLUE, ha="center", va="top", fontsize=11, fontweight="bold")
    xt = 100 * g[i]
    ax.annotate("", (xt, u[i]), (xt, l[i]), arrowprops={"arrowstyle": "<->", "color": ORANGE, "lw": 2.2, "shrinkA": 0, "shrinkB": 0})
    ax.annotate(f"maximum thickness: {u[i] - l[i]:.1f} %", (xt, u[i]), (xt + 6, 13), color=ORANGE, fontsize=12, fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 1})
    ax.text(100.8, 0, "chord line", color=GRAY, va="center", fontsize=10)
    ax.annotate("camber line", (62, np.interp(0.62, g, camber)), (84, 9), color=BLUE, ha="center", fontsize=11,
                arrowprops={"arrowstyle": "-", "color": BLUE, "lw": 1})
    ax.set_title(f"{title} (NACA numbers {', '.join(f'{v:g}' for v in naca)})", loc="left", fontsize=12.5)
    ax.set(xlim=(-3, 109), ylim=(-15.5, 15.5), ylabel="y [% of the chord]", xticks=range(0, 101, 10))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_yticks([-10, -5, 0, 5, 10])
axes[-1].set_xlabel("x [% of the chord]")
fig.suptitle("The 5 shape inputs: camber at 4 positions (blue) and maximum thickness (orange)\n"
             "Camber = height of the center line above the chord line. The y axis is stretched.", fontsize=13.5)
fig.savefig("results/figures/shape_inputs.png", dpi=110)
