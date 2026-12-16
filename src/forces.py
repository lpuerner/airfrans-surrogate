"""Calculate the drag coefficient CD and the lift coefficient CL of the reference solution and of the predictions.

Method (same as in the code of the AirfRANS authors): integrate the pressure and the wall shear stress on the surface.
The wall shear stress comes from the velocity gradient in the first cells. The velocity on the surface is 0 m/s.
Usage: python src/forces.py --run mlp_bn_uinf_1600 [--split val]
CAUTION: Use --split test only for the final result. Do not use the test set to select a model.
Output in results/runs/<run>/: forces_<split>.csv, forces_<split>.json, forces_<split>.png. The raw data is necessary.
Run src/reference_forces.py one time first. It saves the values of the reference solution.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from data import NU, RAW, case_params, crop_mask, load_case, load_reference_forces, load_splits
from predict import load_predictor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER_MLP_SCARCE = {"cd_rel_error": 4.54, "cl_rel_error": 0.20, "cd_spearman": 0.25, "cl_spearman": 0.9927}  # Table 21, test set


class Surface:
    """The surface of one case and the cells that touch it."""

    def __init__(self, name):
        m = pv.read(RAW / name / f"{name}_internal.vtu")
        s = pv.read(RAW / name / f"{name}_aerofoil.vtp")
        self.keep = crop_mask(np.asarray(m.points[:, :2], np.float32))  # The processed files contain only these nodes.
        wall = np.asarray(m.point_data["implicit_distance"]) == 0
        quads = m.cells_dict[pv.CellType.QUAD]
        self.sub = m.extract_cells(np.flatnonzero(wall[quads].any(1)))
        self.ids = np.asarray(self.sub.point_data["vtkOriginalPointIds"])
        gap, self.to_sub = cKDTree(self.sub.points[:, :2]).query(s.points[:, :2])  # Surface node -> node of the cells.
        assert gap.max() < 1e-6 and wall[self.ids[self.to_sub]].all(), f"{name}: the surface nodes do not agree"
        lines = s.lines.reshape(-1, 3)[:, 1:]
        a, b = np.asarray(s.points[lines[:, 0], :2], float), np.asarray(s.points[lines[:, 1], :2], float)
        self.lines, self.length = lines, np.linalg.norm(b - a, axis=1)
        self.normal = -np.asarray(s.cell_data["Normals"][:, :2], float)  # Reversed: from the airfoil into the fluid.
        closure = np.abs((self.normal * self.length[:, None]).sum(0)).max()
        assert closure < 1e-3, f"{name}: the surface is not closed ({closure})"
        p = case_params(name)
        self.q, self.aoa = 0.5 * p["U"] ** 2, np.radians(p["aoa"])

    def coefficients(self, fields):
        """Return CD from the pressure, CD from the friction, and CL. fields: ux, uy, p, ... of the processed nodes."""
        raw = np.full((len(self.keep), 3), np.nan)
        raw[self.keep] = fields[:, :3]
        f = raw[self.ids]
        u = np.column_stack([f[:, :2], np.zeros(len(f))])
        u[self.to_sub] = 0.0  # No-slip condition.
        self.sub.point_data["u"] = u
        g = self.sub.compute_derivative(scalars="u", gradient="g").point_data["g"].reshape(-1, 3, 3)[self.to_sub, :2, :2]
        p = f[self.to_sub, 2]
        tau = NU * (g + g.transpose(0, 2, 1))
        mid = lambda v: 0.5 * (v[self.lines[:, 0]] + v[self.lines[:, 1]])  # noqa: E731  Node values -> line centers.
        dl = self.length[:, None]
        pressure = (-mid(p)[:, None] * self.normal * dl).sum(0) / self.q
        friction = (np.einsum("nij,nj->ni", mid(tau), self.normal) * dl).sum(0) / self.q
        drag, lift = np.array([np.cos(self.aoa), np.sin(self.aoa)]), np.array([-np.sin(self.aoa), np.cos(self.aoa)])
        return pressure @ drag, friction @ drag, (pressure + friction) @ lift


def scores(ref, pred):
    return {"rel_error": float(np.mean(np.abs((pred - ref) / ref))), "median_rel_error": float(np.median(np.abs((pred - ref) / ref))),
            "spearman": float(spearmanr(ref, pred)[0]), "r2": float(1 - ((pred - ref) ** 2).sum() / ((ref - ref.mean()) ** 2).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", default="results/runs", help="folder of the run folders")
    a = ap.parse_args()
    out = Path(a.out) / a.run
    predict, _, cfg = load_predictor(out)
    names = load_splits(cfg["task"])[a.split]
    ref = load_reference_forces()
    rows = [[*ref[c], *Surface(c).coefficients(predict(c, load_case(c)[0]))] for c in names]
    v = np.array(rows)
    assert np.isfinite(v).all()
    np.savetxt(out / f"forces_{a.split}.csv", np.column_stack([names, v.round(6)]), fmt="%s", delimiter=",", comments="",
               header="case,cd_pressure_ref,cd_friction_ref,cl_ref,cd_pressure_pred,cd_friction_pred,cl_pred")
    cd, cl = (v[:, 0] + v[:, 1], v[:, 3] + v[:, 4]), (v[:, 2], v[:, 5])
    res = {"split": a.split, "cases": len(names), "cd": scores(*cd), "cl": scores(*cl),
           "cd_pressure": scores(v[:, 0], v[:, 3]), "cd_friction": scores(v[:, 1], v[:, 4])}
    if cfg["task"] == "scarce":
        res["paper_mlp_scarce_test"] = PAPER_MLP_SCARCE
    (out / f"forces_{a.split}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

    label = {"val": "validation set", "test": "test set"}[a.split]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True)
    for ax, (k, (r, p)) in zip(axes, {"CD (drag)": cd, "CL (lift)": cl}.items()):
        pad = 0.05 * np.ptp(r)
        t = np.array([r.min() - pad, r.max() + pad])  # The axes of CD have different ranges, because the prediction is much too high.
        ax.plot(t, t, color="#666666", lw=1.5, ls="--", label="perfect prediction")
        b, i = np.polyfit(r, p, 1)
        ax.plot(t, b * t + i, color="#f47230", lw=2, label=f"regression line: {b:.2f} x {i:+.3f}")
        ax.scatter(r, p, s=26, color="#257de0", edgecolor="white", lw=0.5, label=f"case ({len(r)})")
        m = scores(r, p)
        ax.set(xlim=t, xlabel=f"{k}, reference solution", ylabel=f"{k}, prediction", title=f"R² = {m['r2']:.3f}, Spearman = {m['spearman']:.3f}")
        ax.grid(color="#e7e7e7")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle(f"{a.run}, {label}")
    fig.savefig(out / f"forces_{a.split}.png", dpi=130)


if __name__ == "__main__":
    main()
