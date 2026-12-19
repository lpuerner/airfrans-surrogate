"""Calculate the potential flow of each case with a panel method (Hess and Smith) and the momentum thickness of the boundary layer.

The options --panel, --boundary-layer, --body and --panel-correction of src/train.py use the result.

Usage: python src/panel.py [--task scarce]     python src/panel.py --check (compare with exact solutions)
Each line of the surface mesh is one panel (about 1000). Each panel has its own source strength, and all panels have the same vortex strength.
The conditions are: no flow through the surface, and the same speed on the two panels at the trailing edge (Kutta condition).
The potential flow has no boundary layer, no wake and no drag.
The momentum thickness theta of the boundary layer comes from an integral method for a turbulent boundary layer that stays on the surface:
theta = (0.016 * (nu / ue)^(1/4) * ue^-4 * integral of ue^4 ds)^(4/5), with ue = speed of the potential flow, and s = distance from the stagnation point.
The script needs data/processed/surface/ (src/prepare_surface.py, or the file <task>_eval.tar) and uses the GPU if there is one.
Output: data/processed/panel/<case>.npz with nodes (n, 3) = ux / U_inf, uy / U_inf, p / U_inf^2, the lift coefficient cl,
layer (n, 2) = log10(theta) and ue / U_inf at the nearest surface node, and theta_te (2) = log10(theta) at the trailing edge, upper and lower side (theta in m),
body (n, 4) = body-fitted coordinates, see body_coordinates(), and parts (88, 12) = parts of the surface and of the wake, see flow_parts().
The script does not calculate a case again if its file is complete.
"""
import argparse
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from data import NU, PROCESSED, TASKS, case_params, load_case, load_splits, surface_direction, surface_loop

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


def momentum_thickness(ue, ds, u_inf):
    """Return theta in m at the end of each panel. ue: speed / U_inf of the panels from the stagnation point to the trailing edge, ds: their length in m."""
    ue = np.maximum(ue, 0.05)  # The speed is 0 at the stagnation point.
    return (0.016 * (NU / (u_inf * ue)) ** 0.25 * np.cumsum(ue ** 4 * ds) / ue ** 4) ** 0.8


def boundary_layer(points, speed, u_inf):
    """Return (theta in m at each panel, theta at the trailing edge of the upper and of the lower side).

    points: the closed surface, clockwise. speed: the result of solve().
    """
    k, te = len(speed), int(points[:-1, 0].argmax())
    order = (np.arange(k) + te) % k  # Start at the trailing edge: lower side, leading edge, upper side.
    ds = np.linalg.norm(np.diff(points, axis=0), axis=1)[order]
    x, v = ((points[:-1, 0] + points[1:, 0]) / 2)[order], speed[order]
    change = np.where((v[:-1] < 0) & (v[1:] >= 0) & (x[1:] < 0.5))[0]  # The flow goes away from the stagnation point on both sides.
    assert len(change) == 1, f"{len(change)} stagnation points"
    theta, end = np.zeros(k), []
    for side in (np.arange(change[0] + 1, k), np.arange(change[0], -1, -1)):
        t = momentum_thickness(np.abs(v[side]), ds[side], u_inf)
        # The speed of the potential flow goes to 0 at the trailing edge, and theta has no limit there. Keep the value at 97 % of the chord.
        last = np.where(x[side] <= 0.97)[0][-1]
        t[last:] = t[last]
        theta[order[side]] = t
        end.append(t[last])
    return theta, np.array(end)


def wake_line(solution, points):
    """Return the streamline of the potential flow from 2 mm behind the trailing edge to x = 4.05 m."""
    def direction(z):
        v = velocity(solution, z[None])[0].astype(float)
        return v / np.linalg.norm(v)

    line, step = [points[points[:, 0].argmax()] + [0.002, 0]], 0.04
    while line[-1][0] < 4.05:
        z = line[-1]
        line.append(z + step * direction(z + step / 2 * direction(z)))
        assert len(line) < 200, "the wake line does not reach the end of the domain"
    return np.array(line)


def body_coordinates(x, points, speed, solution):
    """Return 4 values for each node that describe its position relative to the airfoil and its wake.

    0: distance along the surface in m from the stagnation point to the nearest surface node, upper side positive, lower side negative, trailing edge 0.
    1, 2: direction from the surface to the node (surface_direction).
    3: sign(w) * log10(1 + |w| / 3 mm). w is the vertical distance from the wake line behind the trailing edge, and the distance from the surface elsewhere (lower side negative).
    """
    te = int(points[:-1, 0].argmax())
    loop, v = np.roll(points[:-1], -te, 0), np.roll(speed, -te)  # From the trailing edge: lower side, leading edge, upper side.
    s = np.append(0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1)))
    front = np.where((v[:-1] < 0) & (v[1:] >= 0) & (loop[1:, 0] < 0.5))[0]
    assert len(front) == 1, f"{len(front)} stagnation points"
    nearest = cKDTree(loop).query(x[:, :2])[1]
    s = s - s[front[0] + 1]
    s[0] = 0
    line = wake_line(solution, points)
    w = np.where(x[:, 0] > line[0, 0], x[:, 1] - np.interp(x[:, 0], *line.T), np.sign(s[nearest]) * x[:, 4])
    return np.column_stack([s[nearest], surface_direction(x), np.sign(w) * np.log10(1 + np.abs(w) / 0.003)]).astype(np.float32)


def flow_parts(points, speed, theta, theta_te, solution):
    """Divide the surface into 64 parts and the wake into 24 parts for the learned correction (--panel-correction). Return (88, 12).

    0 to 3: start and end point of the part. 4: 1 for the wake. 5: speed / U_inf of the potential flow. 6: log10(theta) + 3.
    7, 8: center of the part. 9: log10(length) + 2. 10, 11: 1 for the lower side, 1 for the upper side.
    The parts of the surface go clockwise from the trailing edge, thus their left side is outside. The parts of the wake go downstream.
    """
    te = int(points[:-1, 0].argmax())
    loop = np.roll(points[:-1], -te, 0)
    loop = np.vstack([loop, loop[:1]])
    s = np.append(0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1)))
    nose = s[loop[:, 0].argmin()]
    c = (1 - np.cos(np.linspace(0, np.pi, 33))) / 2  # Short parts at the leading edge and at the trailing edge.
    ends = np.concatenate([nose * c[:-1], nose + (s[-1] - nose) * c])
    mid, smid = (ends[1:] + ends[:-1]) / 2, (s[1:] + s[:-1]) / 2
    a = np.column_stack([np.interp(ends, s, loop[:, k]) for k in (0, 1)])
    ue, th = (np.interp(mid, smid, np.roll(v, -te)) for v in (np.abs(speed), np.log10(theta)))
    line = np.vstack([loop[:1], wake_line(solution, points)])
    sw = np.append(0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    ew = np.append(0, np.geomspace(0.005, sw[-1], 24))
    w = np.column_stack([np.interp(ew, sw, line[:, k]) for k in (0, 1)])
    uw = np.linalg.norm(velocity(solution, (w[1:] + w[:-1]) / 2 + [0, 1e-5]), axis=1)
    start, end = np.vstack([a[:-1], w[:-1]]), np.vstack([a[1:], w[1:]])
    wake = np.repeat([0.0, 1.0], [64, 24])
    lower, upper = np.repeat([1.0, 0.0], [32, 56]), np.repeat([0.0, 1.0, 0.0], [32, 32, 24])
    out = np.column_stack([start, end, wake, np.append(ue, uw), np.append(th, np.full(24, np.log10(theta_te.sum()))) + 3, (start + end) / 2,
                           np.log10(np.linalg.norm(end - start, axis=1)) + 2, lower, upper]).astype(np.float32)
    assert np.isfinite(out).all()
    return out


def case_flow(name):
    """Return the values of one case, see the output above."""
    x, _, surf = load_case(name)
    g = np.load(PROCESSED / "surface" / f"{name}.npz")
    loop = surface_loop(g["points"][g["to_sub"], :2], g["lines"])
    points = g["points"][g["to_sub"], :2][loop].astype(float)
    solution, speed, cl = solve(points, np.radians(case_params(name)["aoa"]))
    theta, theta_te = boundary_layer(points, speed.cpu().numpy(), case_params(name)["U"])
    v = np.zeros((len(x), 2), np.float32)
    v[~surf] = velocity(solution, x[~surf, :2])
    # The surface nodes are the ends of the panels: use the mean of the two panels of each node.
    vt = (speed[:, None] * solution[1]).cpu().numpy()
    ids = g["ids"][g["to_sub"]][loop[:-1]]
    assert len(ids) == surf.sum() and surf[ids].all()
    v[ids] = (vt + np.roll(vt, 1, 0)) / 2
    nodes = np.column_stack([v, 0.5 * (1 - (v ** 2).sum(1))]).astype(np.float32)
    assert np.isfinite(nodes).all() and np.isfinite(cl), name
    # The nodes on the surface and near it, and all nodes of the wake, get the values of the nearest surface node.
    nearest = cKDTree(points[:-1]).query(x[:, :2])[1]
    at_node = np.column_stack([np.log10((theta + np.roll(theta, 1)) / 2), np.linalg.norm(v[ids], axis=1)])
    layer = at_node[nearest].astype(np.float32)
    body = body_coordinates(x, points, speed.cpu().numpy(), solution)
    assert np.isfinite(layer).all() and np.isfinite(theta_te).all() and np.isfinite(body).all(), name
    return {"nodes": nodes, "cl": np.float32(cl), "layer": layer, "theta_te": np.log10(theta_te).astype(np.float32), "body": body,
            "parts": flow_parts(points, speed.cpu().numpy(), theta, theta_te, solution)}  # The chord is 1 m.


def complete(path):
    """Return True if the file exists and has all values. Old files do not have the parts for the learned correction."""
    if not path.exists():
        return False
    with np.load(path) as d:
        return "parts" in d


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
    # Flat plate with constant speed: theta = 0.036 s (u s / nu)^(-1/5).
    s = np.linspace(0.001, 1, 1000)
    plate = momentum_thickness(np.ones(1000), np.full(1000, 0.001), 50.0) / (0.036 * s * (50 * s / NU) ** -0.2)
    assert np.abs(plate - 1).max() < 0.03, plate
    # Cylinder without lift: the stagnation point is at x = -1, and both sides are equal.
    circle = np.column_stack([np.cos(th), np.sin(th)]) / 2 + [0.5, 0]
    upper, lower = boundary_layer(circle, solve(circle, 0.0)[1].cpu().numpy(), 50.0)[1]
    assert abs(upper / lower - 1) < 0.02, (upper, lower)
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
        todo = [c for c in names if not complete(folder / f"{c}.npz")]
        for i, c in enumerate(todo, 1):
            flow = case_flow(c)
            tmp = folder / "tmp.npz"  # A stop during the write must not leave an incomplete file.
            np.savez(tmp, **flow)
            tmp.replace(folder / f"{c}.npz")
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} cases, {time.time() - t0:.0f} s", flush=True)
        print(f"{folder}: {len(names)} cases")
