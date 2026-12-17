"""Save the surface geometry of each processed case one time. CL and CD then need no raw data.

Usage: python src/prepare_surface.py   (the raw data is necessary)
Output: data/processed/surface/<case>.npz. The script skips the cases that exist. The cases of the validation set come first.
"""
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from data import PROCESSED, RAW, crop_mask, load_splits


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


def main():
    out = PROCESSED / "surface"
    out.mkdir(exist_ok=True)
    s = load_splits("scarce")
    names = list(dict.fromkeys(s["val"] + s["train"] + sorted(f.stem for f in PROCESSED.glob("airFoil2D*.npz"))))
    for i, c in enumerate(names, 1):
        if not (out / f"{c}.npz").exists():
            d = surface_data(c)
            np.savez_compressed(out / "part.npz", **d)
            (out / "part.npz").replace(out / f"{c}.npz")  # A stop during the write makes no damaged file.
        if i % 100 == 0:
            print(f"{i} of {len(names)} cases", flush=True)


if __name__ == "__main__":
    main()
