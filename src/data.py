"""Shared paths and helpers for the AirfRANS data."""
import json
from pathlib import Path

import numpy as np

RAW = Path("data/raw/AirfRANS")
PROCESSED = Path("data/processed")
INPUTS = ["x", "y", "uinf_x", "uinf_y", "dist", "nx", "ny"]
TARGETS = ["ux", "uy", "p", "nut"]
TASKS = ["scarce", "reynolds", "aoa"]
BOX = (-2.0, 4.0, -1.5, 1.5)  # Crop box of the paper in m: x min, x max, y min, y max.
NU = 1.56e-5  # Kinematic viscosity in m2/s. The chord is 1 m, thus Re = U / NU.


def case_params(name):
    """Read the input parameters from the case name airFoil2D_SST_<U>_<AoA>_<NACA numbers>."""
    v = [float(t) for t in name.split("_")[2:]]
    return {"U": v[0], "aoa": v[1], "family": "5-digit" if len(v) == 6 else "4-digit",
            "naca": v[2:], "thickness": v[-1]}


def uinf(name):
    """Return the inlet velocity vector (m/s) from the case name."""
    p = case_params(name)
    a = np.radians(p["aoa"])
    return np.array([p["U"] * np.cos(a), p["U"] * np.sin(a)], dtype=np.float32)


def target_scale(name, scale):
    """Return the divisors of ux, uy, p, nut: 1 for "std", and U, U, U^2, U (U = inlet speed of the case) for "uinf"."""
    u = case_params(name)["U"]
    return np.array([u, u, u * u, u] if scale == "uinf" else [1, 1, 1, 1], np.float32)


def model_inputs(x, log_dist):
    """Add log10(distance) as input 8 if log_dist is True. The first nodes are at 1 to 2 um, the surface nodes get 1 um."""
    return np.column_stack([x, np.log10(np.maximum(x[:, 4], 1e-6))]) if log_dist else x


def crop_mask(xy):
    """Return True for the nodes inside the crop box."""
    return (xy[:, 0] >= BOX[0]) & (xy[:, 0] <= BOX[1]) & (xy[:, 1] >= BOX[2]) & (xy[:, 1] <= BOX[3])


def load_splits(task):
    """Return the case names of one task: {"train": [...], "val": [...], "test": [...]}."""
    return json.loads((PROCESSED / "splits.json").read_text())[task]


def load_stats(path):
    """Return the mean and the standard deviation of the training set as float32 arrays."""
    return {k: np.array(v, np.float32) for k, v in json.loads(Path(path).read_text()).items() if k != "nodes"}


def load_case(name):
    """Return (inputs, targets, surface mask) of one processed case."""
    d = np.load(PROCESSED / f"{name}.npz")
    return d["inputs"], d["targets"], d["surf"]
