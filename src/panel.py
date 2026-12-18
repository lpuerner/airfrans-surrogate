"""Calculate the potential flow of each case with a panel method (Hess and Smith). The option --panel of src/train.py uses the result.

Usage: python src/panel.py [--task scarce]     python src/panel.py --check (compare with two exact solutions)
Each line of the surface mesh is one panel (about 1000). Each panel has its own source strength, and all panels have the same vortex strength.
The conditions are: no flow through the surface, and the same speed on the two panels at the trailing edge (Kutta condition).
The potential flow has no boundary layer, no wake and no drag.
The script needs data/processed/surface/ (src/prepare_surface.py, or the file <task>_eval.tar) and uses the GPU if there is one.
Output: data/processed/panel/<case>.npz with nodes (n, 3) = ux / U_inf, uy / U_inf, p / U_inf^2 and the lift coefficient cl.
The script does not calculate a case again if its file exists.
"""
import argparse
import time

import numpy as np
import torch

from data import PROCESSED, TASKS, case_params, load_case, load_splits

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def normals(t):
    return torch.stack([-t[:, 1], t[:, 0]], 1)  # The panels go clockwise: the left side is outside.


def influence(q, a, t, length, centers=False):
    """Return the velocity at the points q from each panel with the source strength 1, along the panel and normal to it.

    A vortex strength of 1 (clockwise) gives (normal, -along) of these two values.
    centers: the points q are the panel centers.
    """
    n = normals(t)
    along, up = q @ t.T - (a * t).sum(1), q @ n.T - (a * n).sum(1)
    if centers:
        up.fill_diagonal_(1e-14)  # Use the outside of each panel.
    u = torch.log((along ** 2 + up ** 2) / ((along - length) ** 2 + up ** 2)) / (4 * torch.pi)
    w = (torch.atan2(up, along - length) - torch.atan2(up, along)) / (2 * torch.pi)
    return u, w


def solve(points, alpha):
    """Solve for U_inf = 1 m/s and the angle of attack alpha (rad). points: the closed surface, clockwise, the first point is also the last.

    Return the solution for velocity(), the speed along each panel, and the lift force divided by 0.5 (divide by the chord to get CL).
    """
    z = torch.as_tensor(points, dtype=torch.float64, device=DEV)
    a, d = z[:-1], z[1:] - z[:-1]
    length = d.norm(dim=1)
    t = d / length[:, None]
    n, k = normals(t), len(a)
    u, w = influence(a + d / 2, a, t, length, centers=True)
    tt, tn, nt, nn = t @ t.T, t @ n.T, n @ t.T, n @ n.T
    along, vortex_along = u * tt + w * tn, (w * tt - u * tn).sum(1)
    inflow = torch.tensor([np.cos(alpha), np.sin(alpha)], dtype=torch.float64, device=DEV)
    te = int(z[:-1, 0].argmax())  # The panels te - 1 and te touch the trailing edge.
    m, r = torch.zeros(k + 1, k + 1, dtype=torch.float64, device=DEV), torch.zeros(k + 1, dtype=torch.float64, device=DEV)
    m[:k, :k], m[:k, k], r[:k] = u * nt + w * nn, (w * nt - u * nn).sum(1), -(n @ inflow)
    m[k, :k], m[k, k], r[k] = along[te - 1] + along[te], vortex_along[te - 1] + vortex_along[te], -((t[te - 1] + t[te]) @ inflow)
    s = torch.linalg.solve(m, r)
    speed = along @ s[:k] + vortex_along * s[k] + t @ inflow
    return (a, t, length, s[:k], s[k], inflow), speed, float(2 * s[k] * length.sum())


def velocity(solution, q, chunk=4000):
    """Return the velocity at the points q. It is not valid at the ends of the panels."""
    a, t, length, source, vortex, inflow = (v.float() for v in solution)
    out = []
    for p in torch.as_tensor(q, dtype=torch.float32, device=DEV).split(chunk):
        u, w = influence(p, a, t, length)
        out.append((u * source + w * vortex) @ t + (w * source - u * vortex) @ normals(t) + inflow)
    return torch.cat(out).cpu().numpy()


def surface_loop(points, lines):
    """Return the numbers of the surface nodes along the closed surface, clockwise. The first node is also the last."""
    nb = [[] for _ in points]
    for i, j in lines:
        nb[i].append(j)
        nb[j].append(i)
    assert all(len(v) == 2 for v in nb), "the surface is not one closed line"
    loop = [0, nb[0][0]]
    while loop[-1] != 0:
        loop.append(nb[loop[-1]][int(nb[loop[-1]][0] == loop[-2])])
    assert len(loop) == len(points) + 1, "the surface is not one closed line"
    x, y = points[loop].T
    return loop if (x[:-1] * y[1:] - x[1:] * y[:-1]).sum() < 0 else loop[::-1]


def case_flow(name):
    """Return (nodes, cl) of one case, see the output above."""
    x, _, surf = load_case(name)
    g = np.load(PROCESSED / "surface" / f"{name}.npz")
    loop = surface_loop(g["points"][g["to_sub"], :2], g["lines"])
    points = g["points"][g["to_sub"], :2][loop].astype(float)
    solution, speed, cl = solve(points, np.radians(case_params(name)["aoa"]))
    v = np.zeros((len(x), 2), np.float32)
    v[~surf] = velocity(solution, x[~surf, :2])
    # The surface nodes are the ends of the panels: use the mean of the two panels of each node.
    vt = (speed[:, None] * solution[1]).cpu().numpy()
    ids = g["ids"][g["to_sub"]][loop[:-1]]
    assert len(ids) == surf.sum() and surf[ids].all()
    v[ids] = (vt + np.roll(vt, 1, 0)) / 2
    nodes = np.column_stack([v, 0.5 * (1 - (v ** 2).sum(1))]).astype(np.float32)
    assert np.isfinite(nodes).all() and np.isfinite(cl), name
    return nodes, cl  # The chord is 1 m.


def check():
    """Compare with the exact solutions of a cylinder (velocity) and of a Joukowski airfoil (CL)."""
    th = -np.linspace(0, 2 * np.pi, 401)
    z = 1.5 * np.exp(1j * (th[:-1] + 0.01))
    exact = 1 - 1 / z ** 2
    v = velocity(solve(np.column_stack([np.cos(th), np.sin(th)]), 0.0)[0], np.column_stack([z.real, z.imag]))
    err = np.abs(v - np.column_stack([exact.real, -exact.imag])).max()
    assert err < 0.005, err
    center = -0.08 + 0.05j
    r = abs(1 - center)
    beta = np.arcsin(center.imag / r)
    z = center + r * np.exp(1j * (-np.linspace(0, 2 * np.pi, 801) - beta))
    z = z + 1 / z
    for aoa in (0, 5, 10):
        cl, exact = solve(np.column_stack([z.real, z.imag]), np.radians(aoa))[2], 8 * np.pi * r * np.sin(np.radians(aoa) + beta)
        assert abs(cl / exact - 1) < 0.015, (aoa, cl, exact)
    print(f"ok, largest velocity error of the cylinder {err:.4f} U_inf, CL error of the Joukowski airfoil at 10 deg {cl / exact - 1:.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="scarce", choices=TASKS)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
    else:
        t0 = time.time()
        folder = PROCESSED / "panel"
        folder.mkdir(exist_ok=True)
        names = [c for s in load_splits(a.task).values() for c in s]
        todo = [c for c in names if not (folder / f"{c}.npz").exists()]
        for i, c in enumerate(todo, 1):
            nodes, cl = case_flow(c)
            tmp = folder / "tmp.npz"  # A stop during the write must not leave an incomplete file.
            np.savez(tmp, nodes=nodes, cl=np.float32(cl))
            tmp.replace(folder / f"{c}.npz")
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} cases, {time.time() - t0:.0f} s", flush=True)
        print(f"{folder}: {len(names)} cases")
