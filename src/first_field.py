"""Calculate a first approximation of the fields from the corrected CL and CD, without training on fields (option --first-field of src/train.py).

Usage: python src/first_field.py [--task scarce] [--check] [--gp neuralfoil | shape | physics]
With --gp shape or physics (Track B): only step 1, with the CL of that Gaussian process of src/correct_forces.py. Output: data/processed/first_<gp>/.
Needs results/forces_corrected.csv and results/neuralfoil_layer.npz (they are in the repository).
1. Fixed-lift potential flow: the circulation comes from the corrected CL, not from the Kutta condition.
2. Boundary layer: the momentum thickness, H and the edge speed of NeuralFoil give the speed profile and nut near the surface.
3. Wake: its momentum thickness is CD / 2. It follows the streamline from the trailing edge.
Output: data/processed/first/<case>.npy with 7 values for each node: ux / U_inf, uy / U_inf, p / U_inf^2 of step 1,
and ux / U_inf, uy / U_inf, nut / U_inf, log10(nut / U_inf) after step 3. The pressure does not change in the steps 2 and 3.
The calculation uses no values of the reference solution. The corrected CL and CD use the training set only.
"""
import argparse
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from data import NEURALFOIL_LAYER, NU, PROCESSED, TASKS, case_params, load_case, load_corrected, load_splits, surface_loop
from panel import DEV, influence, normals, solve, velocity, wake_line


def solve_fixed_lift(points, alpha, cl):
    """Solve as panel.solve, but with the circulation from CL. Return (solution for velocity(), the speed along each panel)."""
    z = torch.as_tensor(points, dtype=torch.float64, device=DEV)
    a, d = z[:-1], z[1:] - z[:-1]
    length = d.norm(dim=1)
    t = d / length[:, None]
    n = normals(t)
    u, w = influence(a + d / 2, a, t, length, centers=True)
    tt, tn, nt, nn = t @ t.T, t @ n.T, n @ t.T, n @ n.T
    inflow = torch.tensor([np.cos(alpha), np.sin(alpha)], dtype=torch.float64, device=DEV)
    vortex = torch.as_tensor(cl / (2 * float(length.sum())), dtype=torch.float64, device=DEV)  # The chord is 1 m.
    source = torch.linalg.solve(u * nt + w * nn, -(n @ inflow) - vortex * (w * nt - u * nn).sum(1))
    speed = (u * tt + w * tn) @ source + vortex * (w * tt - u * tn).sum(1) + t @ inflow
    return (a, t, length, source, vortex, inflow), speed


def speed_limit(x):
    """Return the limit of the speed / U_inf. With a fixed lift, the speed has no limit at the trailing edge (x = 1 m)."""
    return np.where(np.abs(x - 1) < 0.1, 1.5, 7.0)


def layer_profile(d, u_inf, ue, theta, h):
    """Return (speed / edge speed, nut / U_inf) at the distance d from the surface: law of Reichardt + wake law of Coles, friction of Ludwieg and Tillmann."""
    ue = np.maximum(np.abs(ue), 0.05)
    h = np.clip(h, 1.2, 8)
    cf = np.maximum(0.246 * 10 ** (-0.678 * h) * np.maximum(ue * u_inf * theta / NU, 50) ** -0.268, 2e-5)
    ut = ue * np.sqrt(cf / 2)
    delta = theta * (3.15 + 1.72 / (h - 1) + h)
    dp, deltap = d * ut * u_inf / NU, delta * ut * u_inf / NU

    def law(q):
        return np.log(1 + 0.41 * q) / 0.41 + 7.8 * (1 - np.exp(-q / 11) - q / 11 * np.exp(-q / 3))

    outer = (ue / ut - law(deltap)) * np.sin(np.pi / 2 * np.clip(d / delta, 0, 1)) ** 2
    u = np.where(d >= delta, 1, np.clip((law(np.minimum(dp, deltap)) + outer) * ut / ue, 0, 1))
    nut = np.minimum(0.41 * ut * d * (1 - np.exp(-dp / 26)) ** 2, 0.0168 * ue * h * theta) / (1 + 5.5 * (d / delta) ** 6)
    return u, nut


def first_field(name, layer, gp="neuralfoil"):
    """Return the 7 values of all nodes of one case, see the output above. layer: theta, H and the edge speed of NeuralFoil, (side, value, position).
    layer None: return only the 3 values of step 1. gp: the Gaussian process of the CL, see load_corrected."""
    x, _, surf = load_case(name)
    u_inf, alpha = case_params(name)["U"], np.radians(case_params(name)["aoa"])
    cl, cd = load_corrected(name, gp)
    g = np.load(PROCESSED / "surface" / f"{name}.npz")
    q = g["points"][g["to_sub"], :2]
    q = q[surface_loop(q, g["lines"])].astype(float)
    solution, speed = solve_fixed_lift(q, alpha, cl)
    end, line = q[:, 0].max(), wake_line(solution, q)
    v = velocity(solution, x[:, :2]).astype(float)
    # The surface nodes are the ends of the panels: use the mean of the two panels of each node.
    vt = (speed[:, None] * solution[1]).cpu().numpy()
    v[surf] = ((vt + np.roll(vt, 1, 0)) / 2)[cKDTree(q[:-1]).query(x[surf, :2])[1]]
    v *= np.minimum(1, speed_limit(x[:, 0]) / np.maximum(np.linalg.norm(v, axis=1), 1e-6))[:, None]
    p = 0.5 * (1 - (v ** 2).sum(1))
    if layer is None:
        out = np.column_stack([v, p]).astype(np.float32)
        assert np.isfinite(out).all(), name
        return out

    s = x[surf]
    near = cKDTree(s[:, :2]).query(x[:, :2])[1]
    at, upper = np.clip(s[near, 0], 0, 1), s[near, 6] > 0
    pos = (np.arange(32) + 0.5) / 32  # The positions of NeuralFoil.
    theta, h, ue = (np.where(upper, np.interp(at, pos, layer[1, k]), np.interp(at, pos, layer[0, k])) for k in range(3))
    profile, nut = layer_profile(x[:, 4], u_inf, ue, theta, h)
    wake, tw = x[:, 0] > end, cd / 2
    dy = x[:, 1] - np.interp(x[:, 0], *line.T)
    half = 0.3 * np.sqrt(tw * (np.maximum(x[:, 0] - end, 0) + 0.1)) + 0.5 * layer[:, 0, 31].sum()  # Half width of the wake in m.
    deficit = np.minimum(1.5 * tw / (2.13 * half), 0.8)
    profile = np.where(wake, 1 - deficit * np.exp(-np.log(2) * (dy / half) ** 2), profile)
    nut = np.where(wake, 0.032 * tw * np.exp(-np.log(2) * (dy / (1.5 * half)) ** 2), nut)
    out = np.column_stack([v, p, v * profile[:, None], nut, np.log10(np.maximum(nut, 1e-9) + 1e-6)]).astype(np.float32)
    assert np.isfinite(out).all(), name
    return out


def check():
    """With the CL of the panel method, the fixed-lift potential flow must be equal to the panel method (Joukowski airfoil)."""
    center = -0.08 + 0.05j
    z = center + abs(1 - center) * np.exp(1j * (-np.linspace(0, 2 * np.pi, 801) - np.arcsin(center.imag / abs(1 - center))))
    z = z + 1 / z
    q = np.column_stack([z.real, z.imag])
    _, speed, lift = solve(q, np.radians(5))
    difference = float((solve_fixed_lift(q, np.radians(5), lift)[1] - speed).abs().max())
    assert difference < 1e-6, difference
    d = np.logspace(-6, -1, 50)
    u, nut = layer_profile(d, 50.0, np.ones(50), np.full(50, 2e-3), np.full(50, 1.4))
    assert (np.diff(u) >= -1e-9).all() and u[0] < 0.05 and u[-1] == 1 and (nut >= 0).all()
    print(f"ok, largest difference from the panel method {difference:.1e} U_inf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="scarce", choices=TASKS)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gp", default="neuralfoil", choices=["neuralfoil", "shape", "physics"],
                    help="the Gaussian process of CL and CD. Not neuralfoil: only the fixed-lift potential flow (Track B)")
    a = ap.parse_args()
    if a.check:
        check()
    else:
        t0, folder = time.time(), PROCESSED / ("first" if a.gp == "neuralfoil" else f"first_{a.gp}")
        folder.mkdir(exist_ok=True)
        names = [c for s in load_splits(a.task).values() for c in s]
        if a.gp != "neuralfoil":
            layers = dict.fromkeys(names)
        else:
            with np.load(NEURALFOIL_LAYER) as f:
                layers = dict(zip(f["case"].tolist(), f["layer"].astype(float)))
        todo = [c for c in names if not (folder / f"{c}.npy").exists()]
        for i, c in enumerate(todo, 1):
            tmp = folder / "tmp.npy"  # A stop during the write must not leave an incomplete file.
            np.save(tmp, first_field(c, layers[c], a.gp))
            tmp.replace(folder / f"{c}.npy")
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} cases, {time.time() - t0:.0f} s", flush=True)
        print(f"{folder}: {len(names)} cases")
