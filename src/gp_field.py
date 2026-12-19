"""Predict the fields of each case with Gaussian processes. This is the first approximation for the option --gp of src/train.py.

Usage: python src/gp_field.py [--task scarce] [--jobs 2] [--no-neuralfoil]
The idea comes from MMGP (Casenave et al. 2023, arXiv 2305.12871) and O-MMGP (arXiv 2502.11632):
1. Move the fields of the training cases to common coordinates. The surface and the wake are then at the same position in all cases.
2. PCA: describe each field as the mean field + the sum of 50 patterns, each with one amount.
3. One Gaussian process predicts one amount from 12 values of the case (4 of NeuralFoil, AoA, U_inf, 6 of the shape).
4. Move the predicted fields back to the nodes of the mesh.
For nut, other Gaussian processes predict the center and the width of the wake, and the patterns follow them.
CAUTION: The fields of the training cases come from a 5-fold cross-validation. If not, their error is much too small and the MLP learns a wrong correction.
The validation set and the test set use the Gaussian processes of all training cases. The script does not read their reference solution.

Output: data/processed/gp_model_<task>.npz (patterns and amounts, about 150 MB; the steps 1 to 3 run only if this file does not exist),
data/processed/gp/<case>.npy: ux / U_inf, uy / U_inf, p / U_inf^2, nut / U_inf at all nodes.
With --no-neuralfoil, the Gaussian processes use only the 8 other values of the case. The output is then gp_model_<task>_no_neuralfoil.npz and gp_no_neuralfoil/.
"""
import argparse
import time
import warnings

import numpy as np
import torch
from joblib import Parallel, delayed
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel

import panel
from correct_forces import inputs
from data import PROCESSED, TASKS, case_params, load_case, load_splits, surface_loop, target_scale

H0, HW = 3e-6, 5e-3  # Smallest scale in m of the distance from the surface and of the distance from the wake line.
XI = np.linspace(-1, 1, 161)  # Along the surface: lower trailing edge (-1), leading edge (0), upper trailing edge (1).
V = np.linspace(0, np.log10(1 + 3 / H0), 96)  # log10(1 + distance / H0).
XW = 1 + 3 * np.linspace(0, 1, 72) ** 2  # x in the wake.
W = np.linspace(-np.arcsinh(2.2 / HW), np.arcsinh(2.2 / HW), 181)  # asinh(vertical distance from the wake line / HW).
UW = np.linspace(-6, 6, 161)  # Distance from the center of the wake of nut / width of the wake.
R_NUT = np.linspace(-6.5, 0.5, 120)  # log10(distance from the surface) for nut.
NS, NW = len(XI) * len(V), len(XW) * len(W)
MODES, SHAPE_MODES, FOLDS = 50, 12, 5


def common_coordinates(name, x):
    """Return (xi, v, corner, x, w) of all nodes and the x of the trailing edge.

    xi, v: position along the surface and distance from it. w: distance from the wake line of the potential flow.
    corner: True for the nodes whose nearest surface point is the trailing edge. The surface coordinates are not useful there.
    """
    g = np.load(PROCESSED / "surface" / f"{name}.npz")
    p = g["points"][g["to_sub"], :2]
    q = p[surface_loop(p, g["lines"])].astype(float)
    line = panel.wake_line(panel.solve(q, np.radians(case_params(name)["aoa"]))[0], q)
    r = np.roll(q[:-1], -int(q[:-1, 0].argmax()), 0)
    r = np.vstack([r, r[:1]])  # Trailing edge, lower side, leading edge, upper side, trailing edge.
    line[0] = r[0]
    d = np.diff(r, axis=0)
    length = np.linalg.norm(d, axis=1)
    t = d / length[:, None]
    # The length along the surface, with more points where the surface has a strong curvature (leading edge).
    turn = np.abs(np.gradient(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))))
    turn = np.convolve(np.pad(turn, 3, mode="edge"), np.ones(7) / 7, "valid")
    c, le = np.append(0, np.cumsum(length + 0.15 * turn)), int(r[:, 0].argmin())
    at = np.where(np.arange(len(r)) <= le, c / c[le] - 1, (c - c[le]) / (c[-1] - c[le]))

    z, n = x[:, :2].astype(float), len(r) - 1
    i = cKDTree(r[:-1]).query(z)[1]
    best, xi, corner = np.full(len(z), np.inf), np.zeros(len(z)), np.zeros(len(z), bool)
    for j in (np.where(i == 0, n, i) - 1, i % n):  # The two panels of the nearest surface node.
        f = ((z - r[j]) * t[j]).sum(1) / length[j]
        ff = np.clip(f, 0, 1)
        dist = ((z - r[j] - (ff * length[j])[:, None] * t[j]) ** 2).sum(1)
        b = dist < best - 1e-18
        best, xi = np.where(b, dist, best), np.where(b, at[j] + ff * (at[j + 1] - at[j]), xi)
        corner = np.where(b, ((j == 0) & (f < 0)) | ((j == n - 1) & (f > 1)), corner)
    v = np.log10(1 + x[:, 4].astype(float) / H0)
    for j, end, sign in ((0, 0, -1), (n - 1, 1, 1)):  # Behind the trailing edge: continue along the last panel of each side.
        f = ((z - r[j]) * t[j]).sum(1) / length[j]
        off = (z - r[j]) @ np.array([-t[j][1], t[j][0]])
        m = corner & (off > 0) & ((f > 1) if end else (f < 0))
        over = (f - end) * length[j]
        xi, v = np.where(m, sign + over, xi), np.where(m, np.log10(1 + np.maximum(off, 0) / H0), v)
        corner = corner & ~(m & (np.abs(over) < 0.3))
    return xi, v, corner, z[:, 0], np.arcsinh((z[:, 1] - np.interp(z[:, 0], *line.T)) / HW), r[0, 0]


def to_grid(name):
    """Return the fields of the reference solution on the surface grid and the wake grid: (NS + NW, 4), and the number of nodes at each grid point."""
    torch.set_num_threads(1)
    x, y, _ = load_case(name)
    y = (y / target_scale(name, "uinf")).astype(float)
    xi, v, corner, xw, w, te = common_coordinates(name, x)

    def move(a, b, keep, ax):
        co, q = np.column_stack([a, b])[keep], np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 2)
        sc = co.std(0)
        f = LinearNDInterpolator(co / sc, y[keep])(q / sc)
        hole = np.isnan(f[:, 0])
        f[hole] = NearestNDInterpolator(co / sc, y[keep])(q[hole] / sc)
        return f

    grid = np.vstack([move(xi, v, ~corner & (xw < te + 0.4), (XI, V)), move(xw, w, xw > te - 1e-9, (XW, W))])
    assert np.isfinite(grid).all(), name
    wake, half = xw > te, (V[1] - V[0]) / 2
    count = np.histogram2d(xi[~wake], v[~wake], [np.append(XI - 1 / 160, 1.01), np.append(V - half, 9)])[0]
    count_w = np.histogram2d(xw[wake], w[wake], [np.concatenate([[0], (XW[:-1] + XW[1:]) / 2, [9]]), np.append(W - (W[1] - W[0]) / 2, 99)])[0]
    return grid.astype(np.float32), np.append(count, count_w)


def align_nut(nut):
    """Return nut on the two aligned grids (one row), and the center and the log of the width of the wake at each XW. nut: NS + NW values on the normal grids."""
    s, g = nut[:NS].reshape(len(XI), len(V)).astype(float), nut[NS:].reshape(len(XW), len(W)).astype(float)
    y = HW * np.sinh(W)
    b = np.maximum(g - 0.1 * g.max(1, keepdims=True), 0) * np.gradient(y)
    center = (b * y).sum(1) / b.sum(1)
    width = np.sqrt((b * (y - center[:, None]) ** 2).sum(1) / b.sum(1))
    center, width = gaussian_filter1d(center, 1, mode="nearest"), gaussian_filter1d(np.log(width + 1e-5), 1, mode="nearest")
    a = np.stack([np.interp(np.log10(1 + 10 ** R_NUT / H0), V, k) for k in s])
    c = np.stack([np.interp(np.arcsinh((center[i] + np.exp(width[i]) * UW) / HW), W, g[i]) for i in range(len(XW))])
    return np.concatenate([a.ravel(), c.ravel()]), center, width


def pca(a, modes, weight=1.0):
    """Return the mean, the amounts (cases, modes) and the patterns (modes, values)."""
    mean = a.mean(0)
    u, s, vt = np.linalg.svd((a - mean) * weight, full_matrices=False)
    return mean, u[:, :modes] * s[:modes], vt[:modes] / weight


def fit_predict(x, y, xs, rbf):
    """Fit one Gaussian process and predict the amount of the cases xs."""
    warnings.filterwarnings("ignore")  # An input without an effect goes to the limit of its length scale.
    scale, limits = np.full(x.shape[1], 3.0), (0.3, 1e3)
    kernel = ConstantKernel(1.0) * (RBF(scale, limits) if rbf else Matern(scale, limits, nu=2.5)) + WhiteKernel(1e-2, (1e-7, 1.0))
    return GaussianProcessRegressor(kernel, normalize_y=True).fit(x, y).predict(xs)


def make_model(splits, parallel, path, neuralfoil=True):
    """Do the steps 1 to 3 and save the patterns and the predicted amounts of all cases. neuralfoil: use the 4 values of NeuralFoil."""
    train, new = splits["train"], splits["val"] + splits["test"]
    t0 = time.time()
    grids, counts = zip(*parallel(delayed(to_grid)(c) for c in train))
    grids, counts = np.stack(grids), np.stack(counts)
    nut, center, width = (np.stack(v) for v in zip(*(align_nut(g[:, 3]) for g in grids)))
    nut = np.sqrt(np.maximum(nut, 0))
    cut = len(XI) * len(R_NUT)
    print(f"common coordinates of {len(train)} training cases, {time.time() - t0:.0f} s", flush=True)

    x, xs = (inputs(c)[:, 0 if neuralfoil else 4:] for c in (train, new))  # The first 4 values are from NeuralFoil.
    fold = np.random.default_rng(0).permutation(len(train)) % FOLDS
    out, jobs, where = {"train": train, "new": new, "fold": fold}, [], []
    for k in range(FOLDS + 1):  # The last model uses all training cases.
        fit = np.where(fold != k)[0]
        assert k == FOLDS or not set(fit) & set(np.where(fold == k)[0])
        m, s = x[fit].mean(0), x[fit].std(0)
        target = ((xs if k == FOLDS else x[fold == k]) - m) / s
        c = counts[fit].sum(0)
        weight = np.sqrt(c / c.sum() + 1e-9)  # The PCA gives each grid point the weight of its nodes.
        parts = {name: pca(grids[fit][:, :, f].astype(float), MODES, weight) for f, name in enumerate(("ux", "uy", "p"))}
        parts |= {"center": pca(center[fit], SHAPE_MODES), "width": pca(width[fit], SHAPE_MODES),
                  "nut": pca(nut[fit][:, :cut], MODES), "nut_wake": pca(nut[fit][:, cut:], MODES)}
        for name, (mean, amounts, patterns) in parts.items():
            out[f"{k}_{name}_mean"], out[f"{k}_{name}_patterns"] = mean.astype(np.float32), patterns.astype(np.float32)
            jobs += [((x[fit] - m) / s, a, target, name == "p") for a in amounts.T]
            where += [f"{k}_{name}_amounts"] * amounts.shape[1]
    print(f"{len(jobs)} Gaussian processes", flush=True)
    result = parallel(delayed(fit_predict)(*j) for j in jobs)
    for key in dict.fromkeys(where):
        out[key] = np.column_stack([r for r, w in zip(result, where) if w == key]).astype(np.float32)
    tmp = path.with_name(f"tmp_{path.name}")  # A stop during the write must not leave an incomplete file.
    np.savez(tmp, **out)
    tmp.replace(path)
    print(f"{path}, {time.time() - t0:.0f} s", flush=True)


def at_nodes(name, parts, path):
    """Calculate the predicted fields at all nodes of one case and save them. parts: name of the part -> its values in common coordinates."""
    torch.set_num_threads(1)
    xi, v, _, xw, w, te = common_coordinates(name, load_case(name)[0])
    wake, out = xw > te, np.zeros((len(xi), 4))

    def value(axes, f, *co):
        return RegularGridInterpolator(axes, f.reshape(len(axes[0]), len(axes[1]), -1).astype(float))(
            np.column_stack([np.clip(c, a[0], a[-1]) for a, c in zip(axes, co)]))

    f = np.stack([parts[k] for k in ("ux", "uy", "p")], 1)
    out[~wake, :3] = value((XI, V), f[:NS], xi[~wake], v[~wake])
    out[wake, :3] = value((XW, W), f[NS:], xw[wake], w[wake])
    nut, nut_wake = (np.maximum(parts[k], 0) ** 2 for k in ("nut", "nut_wake"))
    out[~wake, 3:] = value((XI, R_NUT), nut, xi[~wake], np.log10(np.maximum((10 ** v[~wake] - 1) * H0, 1e-9)))
    x = np.clip(xw[wake], XW[0], XW[-1])
    u = (HW * np.sinh(w[wake]) - np.interp(x, XW, parts["center"])) / np.exp(np.interp(x, XW, parts["width"]))
    out[wake, 3:] = value((XW, UW), nut_wake, x, u)
    assert np.isfinite(out).all(), name
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, out.astype(np.float32))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="scarce", choices=TASKS)
    ap.add_argument("--jobs", type=int, default=2, help="number of processes")
    ap.add_argument("--no-neuralfoil", action="store_true", help="do not use the values of NeuralFoil, for the option --gp gp_no_neuralfoil of train.py")
    a = ap.parse_args()
    tag = "_no_neuralfoil" if a.no_neuralfoil else ""
    splits, path, folder = load_splits(a.task), PROCESSED / f"gp_model_{a.task}{tag}.npz", PROCESSED / f"gp{tag}"
    parallel = Parallel(n_jobs=a.jobs)
    if not path.exists():
        make_model(splits, parallel, path, not a.no_neuralfoil)
    t0 = time.time()
    with np.load(path) as d:
        model = dict(d)
    assert model["train"].tolist() == splits["train"] and model["new"].tolist() == splits["val"] + splits["test"], f"{path} is for different cases"
    folder.mkdir(exist_ok=True)

    def jobs():
        for k in range(FOLDS + 1):
            for row, c in enumerate(model["new"] if k == FOLDS else model["train"][model["fold"] == k]):
                if not (folder / f"{c}.npy").exists():
                    yield str(c), {n: model[f"{k}_{n}_mean"] + model[f"{k}_{n}_amounts"][row] @ model[f"{k}_{n}_patterns"]
                                   for n in ("ux", "uy", "p", "center", "width", "nut", "nut_wake")}, folder / f"{c}.npy"

    parallel(delayed(at_nodes)(*j) for j in jobs())
    print(f"{folder}: the fields of {len(splits['train']) + len(model['new'])} cases, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
