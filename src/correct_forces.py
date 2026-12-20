"""Predict CD and CL without the flow field: take the values of NeuralFoil and correct them with a Gaussian process.

Usage: python src/correct_forces.py [--split val | --save]   (needs scikit-learn and results/neuralfoil.csv, no GPU, about 20 s)
The Gaussian process learns log(CD of the reference solution / CD of NeuralFoil) and the difference of CL from the training set (200 cases).
Its inputs are the values of NeuralFoil, the angle of attack, the inlet speed and the shape of the airfoil.
Output: results/runs/neuralfoil_gp/forces_<split>.json with the corrected values, and the values of NeuralFoil without the correction.
With --save: results/forces_corrected.csv with the corrected CL and CD of all 600 cases, for the option --first-field of src/train.py.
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

from data import CORRECTED, case_params, load_case, load_neuralfoil, load_reference_forces, load_splits, shape_inputs
from forces import scores


def inputs(names):
    """Return the 12 inputs of each case. They do not contain values of the reference solution."""
    rows = []
    for c in names:
        p = case_params(c)
        rows.append([*load_neuralfoil(c), p["aoa"], np.log(p["U"]), *shape_inputs(load_case(c)[0])])
    return np.array(rows, float)


def model(n):
    kernel = ConstantKernel(1.0) * RBF(np.full(n, 3.0), (0.3, 1e3)) + WhiteKernel(1e-2, (1e-6, 1.0))
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0))


def save():
    """Write the corrected CL and CD of all cases. The reference solution of the training set only is used for the correction."""
    ref, splits = load_reference_forces(), load_splits("scarce")
    train = splits["train"]
    x = inputs(train)
    y = np.column_stack([[ref[c][2] for c in train] - x[:, 0], np.log([ref[c][0] + ref[c][1] for c in train]) - x[:, 1] * np.log(10)])
    fold = np.random.default_rng(0).permutation(len(train)) % 5
    d = np.zeros_like(y)
    for k in range(5):
        m = fold == k
        d[m] = np.column_stack([model(x.shape[1]).fit(x[~m], t[~m]).predict(x[m]) for t in y.T])
    rest = splits["val"] + splits["test"]
    xr = inputs(rest)
    d = np.vstack([d, np.column_stack([model(x.shape[1]).fit(x, t).predict(xr) for t in y.T])])
    x = np.vstack([x, xr])
    cl, cd = x[:, 0] + d[:, 0], 10 ** x[:, 1] * np.exp(d[:, 1])
    assert np.isfinite(cl).all() and (cd > 0).all()
    CORRECTED.write_text("case,cl,cd\n" + "".join(f"{c},{a:.8g},{b:.8g}\n" for c, a, b in zip(train + rest, cl, cd)))
    print(f"{CORRECTED}: {len(cl)} cases")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--save", action="store_true", help="write results/forces_corrected.csv for all cases")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)  # An input without an effect goes to the limit of its length scale.
    if a.save:
        return save()
    ref, splits = load_reference_forces(), load_splits("scarce")
    x, xs = inputs(splits["train"]), inputs(splits[a.split])
    r, rs = (np.array([[ref[c][0] + ref[c][1], ref[c][2]] for c in splits[k]]) for k in ("train", a.split))  # CD, CL.
    cl0, cd0 = xs[:, 0], 10 ** xs[:, 1]
    cd = cd0 * np.exp(model(x.shape[1]).fit(x, np.log(r[:, 0] / 10 ** x[:, 1])).predict(xs))
    cl = cl0 + model(x.shape[1]).fit(x, r[:, 1] - x[:, 0]).predict(xs)
    res = {"split": a.split, "cases": len(xs), "cd": scores(rs[:, 0], cd), "cl": scores(rs[:, 1], cl),
           "cd_neuralfoil": scores(rs[:, 0], cd0), "cl_neuralfoil": scores(rs[:, 1], cl0),
           "cd_largest_rel_error": float(np.abs(cd / rs[:, 0] - 1).max())}
    out = Path("results/runs/neuralfoil_gp")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"forces_{a.split}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
