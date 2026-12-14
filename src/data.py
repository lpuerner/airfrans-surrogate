"""Shared paths and helpers for the AirfRANS data."""
import json
from pathlib import Path

import numpy as np

RAW = Path("data/raw/AirfRANS")
PROCESSED = Path("data/processed")
INPUTS = ["x", "y", "uinf_x", "uinf_y", "dist", "nx", "ny"]
TARGETS = ["ux", "uy", "p", "nut"]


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


def load_splits():
    return json.loads((PROCESSED / "splits.json").read_text())


def load_case(name):
    """Return (inputs, targets, surface mask) of one processed case."""
    d = np.load(PROCESSED / f"{name}.npz")
    return d["inputs"], d["targets"], d["surf"]
