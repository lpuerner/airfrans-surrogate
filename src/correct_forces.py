"""Predict CD and CL without the flow field: take the values of NeuralFoil and correct them with a Gaussian process.

Usage: python src/correct_forces.py [--split val | --save] [--gp neuralfoil | shape | physics]   (needs scikit-learn and results/neuralfoil.csv, no GPU, about 20 s)
The Gaussian process learns log(CD of the reference solution / CD of NeuralFoil) and the difference of CL from the training set (200 cases).
Its inputs are the values of NeuralFoil, the angle of attack, the inlet speed and the shape of the airfoil.
Output: results/runs/neuralfoil_gp/forces_<split>.json with the corrected values, and the values of NeuralFoil without the correction.
With --save: results/forces_corrected.csv with the corrected CL and CD of all 600 cases, for the option --first-field of src/train.py,
and the standard deviation of the Gaussian process (CL, ln CD) of each case, for the option --f1 of src/evaluate.py.
--gp selects the Gaussian process (names of the glossary in CLAUDE.md):
- neuralfoil (default, Track A): NeuralFoil Gaussian process, as above. Files: results/runs/neuralfoil_gp/, results/forces_corrected.csv.
- shape (Track B, old): shape Gaussian process. 8 inputs (angle of attack, inlet speed, shape), it learns CL and ln CD directly.
  Validation set: CD error 6.5 %, CL error 0.47 %. Files: results/runs/gp_forces_shape/, results/forces_corrected_shape.csv.
- physics (Track B, new): physics Gaussian process. The first values are the CL of the panel method and the Squire-Young CD of the integral
  boundary layer formula (src/physics_features.py, run it first). 14 inputs: angle of attack, inlet speed, shape (6) and 6 physics values.
  Validation set (2026-12-21): CD error 0.44 %, CL error 0.16 %. Files: results/runs/gp_forces_physics/, results/forces_corrected_physics.csv.
The values of the training cases come from a 5-fold cross-validation, so that their errors are similar to the errors of new cases.
CAUTION: Use --split val to select an option. The test set is for the final result only.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import CORRECTED_FILES, case_params, load_case, load_neuralfoil, load_physics, load_reference_forces, load_splits, shape_inputs
from forces import scores


def physics_values(v):
    """Return the 6 physics inputs: ln CD (Squire-Young), panel CL, ln(1 - lowest Cp), stagnation point, ln(1 + pressure rise) upper and lower side."""
    return [np.log(v["cd_sy"]), v["cl_panel"], np.log(1 - v["cp_min"]), v["s_stag"], np.log1p(v["recovery_up"]), np.log1p(v["recovery_low"])]


def inputs(names, gp="neuralfoil"):
    """Return the inputs of each case for the Gaussian process gp (12, 8 or 14). They do not contain values of the reference solution.

    neuralfoil: CL, log10(CD) and 2 more values of NeuralFoil, then AoA, ln U_inf and the 6 shape values.
    shape: AoA, ln U_inf and the 6 shape values. physics: the same, then the 6 values of physics_values.
    """
    physics = load_physics() if gp == "physics" else None
    rows = []
    for c in names:
        p = case_params(c)
        case = [p["aoa"], np.log(p["U"]), *shape_inputs(load_case(c)[0])]
        rows.append({"neuralfoil": lambda: [*load_neuralfoil(c), *case], "shape": lambda: case,
                     "physics": lambda: [*case, *physics_values(physics[c])]}[gp]())
    return np.array(rows, float)


def base(x, gp):
    """Return CL and ln(CD) that the Gaussian process corrects: the values of NeuralFoil, 0, or the panel CL and the Squire-Young CD."""
    if gp == "neuralfoil":
        return x[:, 0], x[:, 1] * np.log(10)
    return (np.zeros(len(x)), np.zeros(len(x))) if gp == "shape" else (x[:, 9], x[:, 8])


def model(n):
    kernel = ConstantKernel(1.0) * RBF(np.full(n, 3.0), (0.3, 1e3)) + WhiteKernel(1e-2, (1e-6, 1.0))
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0))


def save(gp="neuralfoil"):
    """Write the corrected CL and CD of all cases. The reference solution of the training set only is used for the correction."""
    ref, splits = load_reference_forces(), load_splits("scarce")
    train = splits["train"]
    x = inputs(train, gp)
    cl0, lncd0 = base(x, gp)
    y = np.column_stack([[ref[c][2] for c in train] - cl0, np.log([ref[c][0] + ref[c][1] for c in train]) - lncd0])
    fold = np.random.default_rng(0).permutation(len(train)) % 5
    fit = lambda xa, ya, xb: np.array([model(x.shape[1]).fit(xa, t).predict(xb, return_std=True) for t in ya.T])  # noqa: E731  (2, 2, n)
    d, sd = np.zeros_like(y), np.zeros_like(y)
    for k in range(5):
        m = fold == k
        d[m], sd[m] = fit(x[~m], y[~m], x[m]).transpose(1, 2, 0)
    rest = splits["val"] + splits["test"]
    xr = inputs(rest, gp)
    dr, sdr = fit(x, y, xr).transpose(1, 2, 0)
    d, sd = np.vstack([d, dr]), np.vstack([sd, sdr])
    cl0, lncd0 = base(np.vstack([x, xr]), gp)
    cl, cd = cl0 + d[:, 0], np.exp(lncd0 + d[:, 1])
    assert np.isfinite(cl).all() and (cd > 0).all() and (sd > 0).all()
    path = CORRECTED_FILES[gp]
    path.write_text("case,cl,cd,cl_std,ln_cd_std\n" + "".join(f"{c},{a:.8g},{b:.8g},{e:.6g},{f:.6g}\n" for c, a, b, (e, f) in zip(train + rest, cl, cd, sd)))
    print(f"{path}: {len(cl)} cases")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--save", action="store_true", help="write the file of corrected CL and CD for all cases")
    ap.add_argument("--gp", default="neuralfoil", choices=list(CORRECTED_FILES), help="the Gaussian process, see above")
    a = ap.parse_args()
    nf = a.gp
    warnings.filterwarnings("ignore", category=ConvergenceWarning)  # An input without an effect goes to the limit of its length scale.
    if a.save:
        return save(nf)
    ref, splits = load_reference_forces(), load_splits("scarce")
    x, xs = inputs(splits["train"], nf), inputs(splits[a.split], nf)
    r, rs = (np.array([[ref[c][0] + ref[c][1], ref[c][2]] for c in splits[k]]) for k in ("train", a.split))  # CD, CL.
    (cl_t, lncd_t), (cl0, lncd0) = base(x, nf), base(xs, nf)
    cd = np.exp(lncd0 + model(x.shape[1]).fit(x, np.log(r[:, 0]) - lncd_t).predict(xs))
    cl = cl0 + model(x.shape[1]).fit(x, r[:, 1] - cl_t).predict(xs)
    res = {"split": a.split, "cases": len(xs), "cd": scores(rs[:, 0], cd), "cl": scores(rs[:, 1], cl),
           "cd_largest_rel_error": float(np.abs(cd / rs[:, 0] - 1).max())}
    if nf == "neuralfoil":
        res |= {"cd_neuralfoil": scores(rs[:, 0], np.exp(lncd0)), "cl_neuralfoil": scores(rs[:, 1], cl0)}
    out = Path({"neuralfoil": "results/runs/neuralfoil_gp", "shape": "results/runs/gp_forces_shape", "physics": "results/runs/gp_forces_physics"}[nf])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"forces_{a.split}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
