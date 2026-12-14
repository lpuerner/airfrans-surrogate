"""Show the fields and the mesh of one AirfRANS case.

Usage:
    python analysis/plot_case.py <case_dir>              # save PNG files to results/figures/<case>/
    python analysis/plot_case.py <case_dir> --show p     # also open a pyvista window with the field p
Fields for --show: ux, uy, p, nut, mesh.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

# Views in m: (name, xmin, xmax, ymin, ymax). The chord goes from x = 0 m to x = 1 m.
VIEWS = [
    ("full", -2.2, 4.25, -1.65, 1.65),
    ("airfoil", -0.2, 1.3, -0.4, 0.4),
    ("leading_edge", -0.04, 0.08, -0.05, 0.05),
    ("trailing_edge", 0.93, 1.05, -0.08, 0.02),
]
UNITS = {"ux": "m/s", "uy": "m/s", "p": "m²/s²", "nut": "m²/s"}


def load(case_dir):
    name = case_dir.name
    m = pv.read(case_dir / f"{name}_internal.vtu")
    quads = m.cells_dict[pv.CellType.QUAD]  # The AirfRANS mesh has only quad cells.
    fields = {
        "ux": m.point_data["U"][:, 0],
        "uy": m.point_data["U"][:, 1],
        "p": m.point_data["p"],
        "nut": m.point_data["nut"],
    }
    return m, quads, fields


def plot_fields(xy, quads, fields, view, out):
    _, x0, x1, y0, y1 = view
    tri = Triangulation(xy[:, 0], xy[:, 1], np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]))
    fig, axes = plt.subplots(2, 2, figsize=(13, 13 * (y1 - y0) / (x1 - x0) * 0.9 + 1.5), constrained_layout=True)
    inside = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)
    for ax, (k, v) in zip(axes.flat, fields.items()):
        vis = v[inside]
        if k == "nut" and vis.min() >= 0:  # An error field of nut can be negative: then use the centered scale.
            norm, cmap = plt.Normalize(0, vis.max()), "viridis"
        else:  # Center the color scale at 0 for velocity components and pressure.
            lim = max(abs(vis.min()), abs(vis.max()), 1e-12)
            norm, cmap = TwoSlopeNorm(0, -lim, lim), "RdBu_r"
        pc = ax.tripcolor(tri, v, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
        ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", title=k, xlabel="x [m]", ylabel="y [m]")
        ax.set_facecolor("0.85")  # The airfoil is the hole in the mesh: show it in gray.
        fig.colorbar(pc, ax=ax, label=f"{k} [{UNITS[k]}]", shrink=0.8)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_mesh(xy, quads, out):
    views = VIEWS[1:]
    fig, axes = plt.subplots(1, len(views), figsize=(6 * len(views), 6), constrained_layout=True)
    for ax, (name, x0, x1, y0, y1) in zip(axes, views):
        c = xy[quads].mean(axis=1)
        sel = (c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1)
        ax.add_collection(PolyCollection(xy[quads[sel]], facecolor="none", edgecolor="k", linewidth=0.15))
        ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", title=f"mesh: {name} ({sel.sum()} cells)", xlabel="x [m]")
        ax.set_facecolor("0.85")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def show(m, field):
    m = m.copy()
    m.points[:, 2] = 0.0
    p = pv.Plotter(window_size=(1400, 800))
    if field == "mesh":
        p.add_mesh(m, style="wireframe", color="black", line_width=0.5)
    else:
        m.point_data[field] = {"ux": m.point_data["U"][:, 0], "uy": m.point_data["U"][:, 1]}.get(field, m.point_data.get(field))
        v = m.point_data[field]
        lim = np.abs(v).max()  # Center the color scale at 0, as in the PNG files.
        p.add_mesh(m, scalars=field, cmap="viridis" if field == "nut" else "RdBu_r", show_edges=False, lighting=False,
                   clim=[0, lim] if field == "nut" else [-lim, lim],
                   scalar_bar_args={"title": f"{field} [{UNITS[field]}]"})
    p.add_text(f"{field}  (mouse wheel: zoom, shift + drag: pan)", font_size=10)
    p.view_xy()
    p.camera.zoom(2.0)
    p.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir", type=Path)
    ap.add_argument("--show", choices=["ux", "uy", "p", "nut", "mesh"])
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    a = ap.parse_args()

    m, quads, fields = load(a.case_dir)
    out = a.out / a.case_dir.name
    out.mkdir(parents=True, exist_ok=True)
    xy = np.asarray(m.points[:, :2])
    for view in VIEWS:
        plot_fields(xy, quads, fields, view, out / f"fields_{view[0]}.png")
    plot_mesh(xy, quads, out / "mesh.png")
    print("PNG files in", out)
    if a.show:
        show(m, a.show)


if __name__ == "__main__":
    main()
