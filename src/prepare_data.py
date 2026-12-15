"""Convert the AirfRANS cases of the splits to float32 .npz files and compute the normalization statistics.

The script keeps only the nodes in the crop box of the paper, [-2, 4] x [-1.5, 1.5] m.
Per case: inputs (n, 7) = x, y, uinf_x, uinf_y, dist, nx, ny; targets (n, 4) = ux, uy, p, nut; surf (n,) bool.
The statistics (stats_<task>.json) use only the training set of the task.
Usage: python src/prepare_data.py [case names ...]   (no names: all cases of splits.json)
"""
import json
import sys
import time

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from data import PROCESSED, RAW, TASKS, crop_mask, load_case, load_splits, uinf


def convert(name):
    d = RAW / name
    m = pv.read(d / f"{name}_internal.vtu")
    s = pv.read(d / f"{name}_aerofoil.vtp")
    xy = np.asarray(m.points[:, :2], dtype=np.float32)  # The coordinates are float32 values already.
    dist = (-m.point_data["implicit_distance"]).astype(np.float32)
    surf = dist == 0

    # Copy the surface normals of the .vtp file to the surface nodes of the mesh.
    gap, idx = cKDTree(s.points[:, :2]).query(xy[surf])
    assert gap.max() < 1e-6, f"{name}: surface nodes do not agree, gap {gap.max()} m"
    normals = np.zeros((len(xy), 2), np.float32)
    normals[surf] = -s.point_data["Normals"][idx, :2]  # The .vtp normals point into the airfoil. Reverse them.

    u = m.point_data["U"][:, :2]
    inputs = np.column_stack([xy, np.broadcast_to(uinf(name), (len(xy), 2)), dist, normals]).astype(np.float32)
    targets = np.column_stack([u, m.point_data["p"], m.point_data["nut"]]).astype(np.float32)
    assert np.isfinite(inputs).all() and np.isfinite(targets).all(), f"{name}: NaN or inf"
    assert np.abs(targets[surf, :2]).max() < 1e-6, f"{name}: U is not 0 m/s on the surface"
    keep = crop_mask(xy)
    assert keep[surf].all(), f"{name}: the crop removes surface nodes"
    np.savez(PROCESSED / f"{name}.npz", inputs=inputs[keep], targets=targets[keep], surf=surf[keep])
    return int(keep.sum()), int(surf.sum())


def stats(train):
    """Mean and standard deviation over all nodes of the training set (float64 sums)."""
    n, s1, s2 = 0, 0.0, 0.0
    for c in train:
        x, y, _ = load_case(c)
        a = np.hstack([x, y]).astype(np.float64)
        n, s1, s2 = n + len(a), s1 + a.sum(0), s2 + (a ** 2).sum(0)
    mean = s1 / n
    std = np.sqrt(s2 / n - mean ** 2)
    return {"mean_in": mean[:7].tolist(), "std_in": std[:7].tolist(),
            "mean_out": mean[7:].tolist(), "std_out": std[7:].tolist(), "nodes": n}


if __name__ == "__main__":
    splits = {t: load_splits(t) for t in TASKS}
    names = sys.argv[1:] or sorted({c for s in splits.values() for v in s.values() for c in v})
    t0 = time.time()
    for i, c in enumerate(names):
        if not (PROCESSED / f"{c}.npz").exists():
            n, ns = convert(c)
            print(f"{i + 1}/{len(names)} {c}: {n} nodes, {ns} surface nodes, {time.time() - t0:.0f} s", flush=True)
    if not sys.argv[1:]:
        for t in TASKS:
            (PROCESSED / f"stats_{t}.json").write_text(json.dumps(stats(splits[t]["train"]), indent=1))
            print(f"stats_{t}.json written", flush=True)
