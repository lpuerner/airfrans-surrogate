"""Predict CD and CL without the flow field: take the values of NeuralFoil and correct them with a Gaussian process.

Usage: python src/correct_forces.py [--split val | --save]   (needs scikit-learn and results/neuralfoil.csv, no GPU, about 20 s)
The Gaussian process learns log(CD of the reference solution / CD of NeuralFoil) and the difference of CL from the training set (200 cases).
Its inputs are the values of NeuralFoil, the angle of attack, the inlet speed and the shape of the airfoil.
Output: results/runs/neuralfoil_gp/forces_<split>.json with the corrected values, and the values of NeuralFoil without the correction.
With --save: results/forces_corrected.csv with the corrected CL and CD of all 600 cases, for the option --first-field of src/train.py.
With --no-neuralfoil: the Gaussian process has 8 inputs (angle, speed, shape) and learns CL and log(CD) directly.
Output: results/runs/gp_forces_no_neuralfoil/ and (with --save) results/forces_corrected_no_neuralfoil.csv.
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

from data import CORRECTED, CORRECTED_NO_NEURALFOIL, case_params, load_case, load_neuralfoil, load_reference_forces, load_splits, shape_inputs
from forces import scores


def inputs(names, neuralfoil=True):
    """Return the 12 inputs (8 without NeuralFoil) of each case. They do not contain values of the reference solution."""
    rows = []
    for c in names:
        p = case_params(c)
        rows.append([*(load_neuralfoil(c) if neuralfoil else []), p["aoa"], np.log(p["U"]), *shape_inputs(load_case(c)[0])])
    return np.array(rows, float)


def base(x, neuralfoil):
    """Return CL and ln(CD) that the Gaussian process corrects: the values of NeuralFoil, or 0."""
    return (x[:, 0], x[:, 1] * np.log(10)) if neuralfoil else (np.zeros(len(x)), np.zeros(len(x)))


def model(n):
    kernel = ConstantKernel(1.0) * RBF(np.full(n, 3.0), (0.3, 1e3)) + WhiteKernel(1e-2, (1e-6, 1.0))
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0))


def save(neuralfoil=True):
    """Write the corrected CL and CD of all cases. The reference solution of the training set only is used for the correction."""
    ref, splits = load_reference_forces(), load_splits("scarce")
    train = splits["train"]
    x = inputs(train, neuralfoil)
    cl0, lncd0 = base(x, neuralfoil)
    y = np.column_stack([[ref[c][2] for c in train] - cl0, np.log([ref[c][0] + ref[c][1] for c in train]) - lncd0])
    fold = np.random.default_rng(0).permutation(len(train)) % 5
    d = np.zeros_like(y)
    for k in range(5):
        m = fold == k
        d[m] = np.column_stack([model(x.shape[1]).fit(x[~m], t[~m]).predict(x[m]) for t in y.T])
    rest = splits["val"] + splits["test"]
    xr = inputs(rest, neuralfoil)
    d = np.vstack([d, np.column_stack([model(x.shape[1]).fit(x, t).predict(xr) for t in y.T])])
    cl0, lncd0 = base(np.vstack([x, xr]), neuralfoil)
    cl, cd = cl0 + d[:, 0], np.exp(lncd0 + d[:, 1])
    assert np.isfinite(cl).all() and (cd > 0).all()
    path = CORRECTED if neuralfoil else CORRECTED_NO_NEURALFOIL
    path.write_text("case,cl,cd\n" + "".join(f"{c},{a:.8g},{b:.8g}\n" for c, a, b in zip(train + rest, cl, cd)))
    print(f"{path}: {len(cl)} cases")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--save", action="store_true", help="write results/forces_corrected.csv for all cases")
    ap.add_argument("--no-neuralfoil", action="store_true", help="use no values of NeuralFoil")
    a = ap.parse_args()
    nf = not a.no_neuralfoil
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
    if nf:
        res |= {"cd_neuralfoil": scores(rs[:, 0], np.exp(lncd0)), "cl_neuralfoil": scores(rs[:, 1], cl0)}
    out = Path("results/runs/neuralfoil_gp" if nf else "results/runs/gp_forces_no_neuralfoil")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"forces_{a.split}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
