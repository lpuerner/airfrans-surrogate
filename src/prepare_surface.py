"""Save the surface geometry of each processed case and the velocity profile lines of the validation set and the test set one time.
The evaluation then needs no raw data.

Usage: python src/prepare_surface.py   (the raw data is necessary)
Output: data/processed/surface/<case>.npz (surface) and data/processed/profiles/<case>.npz (profile lines).
The script skips the cases that exist. The cases of the validation set come first.
"""
import numpy as np
import pyvista as pv
import vtk
from scipy.spatial import cKDTree

from data import PROCESSED, RAW, crop_mask, load_splits
from forces import PROFILE_AT, PROFILE_LENGTH


def surface_data(name):
    m = pv.read(RAW / name / f"{name}_internal.vtu")
    s = pv.read(RAW / name / f"{name}_aerofoil.vtp")
    keep = crop_mask(np.asarray(m.points[:, :2], np.float32))  # The processed files contain only these nodes.
    wall = np.asarray(m.point_data["implicit_distance"]) == 0
    quads = m.cells_dict[pv.CellType.QUAD]
    sub = m.extract_cells(np.flatnonzero(wall[quads].any(1)))  # The cells that touch the surface.
    ids = np.asarray(sub.point_data["vtkOriginalPointIds"])
    gap, to_sub = cKDTree(sub.points[:, :2]).query(s.points[:, :2])  # Surface node -> node of the cells.
    assert gap.max() < 1e-6 and wall[ids[to_sub]].all() and keep[ids].all(), f"{name}: the surface nodes do not agree"
    lines = s.lines.reshape(-1, 3)[:, 1:]
    a, b = np.asarray(s.points[lines[:, 0], :2], float), np.asarray(s.points[lines[:, 1], :2], float)
    length = np.linalg.norm(b - a, axis=1)
    normal = -np.asarray(s.cell_data["Normals"][:, :2], float)  # Reversed: from the airfoil into the fluid.
    closure = np.abs((normal * length[:, None]).sum(0)).max()
    assert closure < 1e-3, f"{name}: the surface is not closed ({closure})"
    return {"points": np.asarray(sub.points), "cells": sub.cells_dict[pv.CellType.QUAD].astype(np.int32),
            "ids": (np.cumsum(keep) - 1)[ids].astype(np.int32),  # Node of the cells -> node of the processed file.
            "to_sub": to_sub.astype(np.int32), "lines": lines.astype(np.int32), "length": length, "normal": normal}


def profile_data(name):
    """Return the nodes and the weights that give the velocity on the profile lines of FluidsBench: value = sum(weight * value of the node).

    A line starts at the upper surface node nearest to x / chord = PROFILE_AT and follows the surface normal for 0.1 m, with 1001 positions.
    The weights are the VTK interpolation in the cell of each position, as in sample_over_line of the AirfRANS library.
    VTK takes a wrong thin cell near the surface for about 11 % of the positions and extrapolates (negative weights), also for the reference solution.
    We keep this, to agree with FluidsBench. With the correct cells, R2 changes by only 0.00002 (40 cases of the test set).
    """
    m = pv.read(RAW / name / f"{name}_internal.vtu")
    s = pv.read(RAW / name / f"{name}_aerofoil.vtp")
    keep = crop_mask(np.asarray(m.points[:, :2], np.float32))
    m.cell_data["cell"] = np.arange(m.n_cells)
    normal = -np.asarray(s.point_data["Normals"], float)[:, :2]  # Reversed: from the airfoil into the fluid.
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    upper = np.flatnonzero(normal[:, 1] > 0)
    nodes, weights = [], []
    for at in PROFILE_AT:
        k = upper[np.abs(s.points[upper, 0].astype(float) - at).argmin()]
        start = np.asarray(s.points[k], float)
        line = m.sample_over_line(start, start + PROFILE_LENGTH * np.append(normal[k], 0), resolution=1000)
        assert line["vtkValidPointMask"].all(), f"{name}: a profile line leaves the mesh"
        for p, i in zip(np.asarray(line.points, float), np.asarray(line["cell"]).astype(int)):
            cell, w = m.GetCell(i), [0.0] * 4
            cell.EvaluatePosition(p, [0.0] * 3, vtk.reference(0), [0.0] * 3, vtk.reference(0.0), w)
            nodes.append([cell.GetPointId(j) for j in range(4)])
            weights.append(w)
    nodes = np.array(nodes)
    assert keep[nodes].all(), f"{name}: the crop removes nodes of a profile line"
    return {"nodes": (np.cumsum(keep) - 1)[nodes].astype(np.int32), "weights": np.array(weights, np.float32)}


def save(folder, function, names):
    """Write one file for each case that has no file yet."""
    out = PROCESSED / folder
    out.mkdir(exist_ok=True)
    for i, c in enumerate(names, 1):
        if not (out / f"{c}.npz").exists():
            d = function(c)
            np.savez_compressed(out / "part.npz", **d)
            (out / "part.npz").replace(out / f"{c}.npz")  # A stop during the write makes no damaged file.
        if i % 100 == 0:
            print(f"{folder}: {i} of {len(names)} cases", flush=True)


def main():
    s = load_splits("scarce")
    save("surface", surface_data, list(dict.fromkeys(s["val"] + s["train"] + sorted(f.stem for f in PROCESSED.glob("airFoil2D*.npz")))))
    save("profiles", profile_data, s["val"] + s["test"])


if __name__ == "__main__":
    main()
