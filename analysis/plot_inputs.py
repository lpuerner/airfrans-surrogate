"""Draw a diagram of the 7 inputs of the MLP with the real nodes of one case.

Usage: python analysis/plot_inputs.py <case name>
Output: results/figures/inputs.png
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import case_params, load_case  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, BLUE, ORANGE, GREEN = "#191919", "#666666", "#257de0", "#f47230", "#008a17"
name = sys.argv[1]
x, _, s = load_case(name)
p = case_params(name)
xy, dist, nrm = x[:, :2], x[:, 4], x[:, 5:7]
S, N = xy[s], nrm[s]
o = np.argsort(np.arctan2(S[:, 1] - S[:, 1].mean(), S[:, 0] - 0.5))  # Order for the outline.


def near(px, py):
    return np.linalg.norm(xy - [px, py], axis=1).argmin()


def box(ax, text, pos, at, ha="left"):
    ax.annotate(text, at, pos, fontsize=9, color=INK, ha=ha, va="center", zorder=9,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c2c2c2"), arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))


fig, (a, b) = plt.subplots(1, 2, figsize=(17, 7.2), constrained_layout=True, width_ratios=[1.45, 1])

# Left: the airfoil with contour lines of the distance.
q = (xy[:, 0] > -0.75) & (xy[:, 0] < 1.65) & (np.abs(xy[:, 1]) < 0.8)
q[np.flatnonzero(q & (dist < 2e-3) & ~s)] = False  # The very thin cells are not necessary here.
tri = matplotlib.tri.Triangulation(*xy[q].T)
c = a.tricontour(tri, dist[q], levels=np.arange(0.1, 0.65, 0.1), colors="#9dc8f7", linewidths=1)
a.clabel(c, fmt="%.1f m", fontsize=8, colors=BLUE)
a.fill(*S[o].T, color="#d9d9d9", ec=INK, lw=1.2, zorder=3)
for t in np.linspace(0.03, 0.97, 9):
    for side in (1, -1):
        k = np.flatnonzero(s & (nrm[:, 1] * side > 0))
        i = k[np.abs(xy[k, 0] - t).argmin()]
        a.annotate("", xy[i] + 0.09 * nrm[i], xy[i], arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.5), zorder=4)
k = np.flatnonzero(s & (nrm[:, 1] > 0.5))
A = k[np.abs(xy[k, 0] - 0.5).argmin()]
B, C = near(0.28, 0.42), near(1.4, -0.12)
for i, t in ((B, "B"), (C, "C")):
    j = np.linalg.norm(S - xy[i], axis=1).argmin()
    a.plot(*np.array([xy[i], S[j]]).T, color=BLUE, lw=2.5, zorder=5)
for i, t in ((A, "A"), (B, "B"), (C, "C")):
    a.plot(*xy[i], "o", ms=11, color=GREEN, mec="white", mew=1.5, zorder=6)
a.text(0.55, -0.0 + S[:, 1].mean() - 0.01, "airfoil", color=MUTED, ha="center", va="center", zorder=7)
val = lambda i: f"x = {xy[i, 0]:.2f} m,  y = {xy[i, 1]:.2f} m\ndistance = {dist[i]:.2f} m\nnx = {nrm[i, 0]:.2f},  ny = {nrm[i, 1]:.2f}"  # noqa: E731
box(a, "A: node on the surface\n" + val(A), (0.72, 0.6), xy[A])
box(a, "B: node in the flow\n" + val(B), (-0.12, 0.62), xy[B], "center")
box(a, "C: node in the wake\n" + val(C), (1.2, -0.5), xy[C], "center")
al = np.radians(p["aoa"])
v0, v = np.array([-0.68, -0.6]), 0.42 * np.array([np.cos(al), np.sin(al)])
for d0, d1, col, lw in ((v0, v0 + v, INK, 2.5), (v0, v0 + [v[0], 0], MUTED, 1.5), (v0 + [v[0], 0], v0 + v, MUTED, 1.5)):
    a.annotate("", d1, d0, arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, shrinkA=0, shrinkB=0))
a.text(-0.68, -0.44, f"inlet velocity U∞ = {p['U']:.1f} m/s, AoA = {p['aoa']:.1f}°", color=INK, fontsize=9)
a.text(v0[0] + v[0] / 2, v0[1] - 0.02, f"U∞x = {x[0, 2]:.1f} m/s", color=MUTED, fontsize=9, ha="center", va="top")
a.text(v0[0] + v[0] + 0.02, v0[1] + v[1] / 2, f"U∞y = {x[0, 3]:.1f} m/s\n(equal for all nodes)", color=MUTED, fontsize=9, va="center")
a.plot([], [], color=ORANGE, lw=2, label="normal (nx, ny): only on the surface, length 1")
a.plot([], [], color=BLUE, lw=2.5, label="distance: shortest line to the surface")
a.plot([], [], color="#9dc8f7", lw=1, label="lines of equal distance")
a.legend(loc="lower right", framealpha=1, edgecolor="white", fontsize=9)
a.set(xlim=(-0.75, 1.65), ylim=(-0.8, 0.8), aspect="equal", xlabel="x [m]", ylabel="y [m]", title="The inputs of three nodes")

# Right: the first layers of nodes near node A. The two axes have very different scales.
n = nrm[A] / np.linalg.norm(nrm[A])
d = xy.astype(float) - xy[A]
h, t = d @ n, d @ [n[1], -n[0]]
step = np.sort(np.linalg.norm(S - xy[A], axis=1))[1] * 1e3  # Node distance along the surface in mm.
r = (np.abs(t) * 1e3 < 2.5 * step) & (dist < 26e-6) & (h > -1e-3)  # Upper side only.
w, f = r & s, r & ~s
b.axhspan(-6, 0, color="#d9d9d9")
b.text(-2.4 * step, -3, "airfoil", color=MUTED, va="center")
b.scatter(t[f] * 1e3, dist[f] * 1e6, s=70, color=BLUE, edgecolor="white", zorder=3, label="node in the flow: nx = ny = 0")
b.scatter(t[w] * 1e3, np.zeros(w.sum()), s=90, color=ORANGE, edgecolor="white", zorder=4, label="node on the surface: distance = 0, normal is not 0")
for i in np.flatnonzero(w):
    b.annotate("", (t[i] * 1e3, 1.75), (t[i] * 1e3, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
col = np.flatnonzero(f & (np.abs(t) * 1e3 < 0.4 * step))
for i in col[np.argsort(dist[col])]:
    b.text(2.75 * step, dist[i] * 1e6, f"distance {dist[i] * 1e6:4.1f} µm,  nx = 0,  ny = 0", fontsize=9, va="center", color=INK)
b.text(2.75 * step, 0, f"distance 0 µm,  nx = {nrm[A, 0]:.2f},  ny = {nrm[A, 1]:.2f}", fontsize=9, va="center", color=INK, fontweight="bold")
b.set(xlim=(-2.7 * step, 7.2 * step), ylim=(-6, 31), xlabel="position along the surface [mm]", ylabel="distance from the surface [µm]",
      title="Zoom at node A: the first layers of nodes")
b.legend(loc="upper left", frameon=False, fontsize=9)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig("results/figures/inputs.png", dpi=110)
print(val(A), val(B), val(C), "\nstep mm", step)
