"""Calculate physics values of each case for the CD and CL Gaussian process without NeuralFoil (physics Gaussian process: src/correct_forces.py --gp physics).

The values come only from the surface shape, the angle of attack and U_inf: panel method (src/panel.py) and the empirical integral
boundary layer formula of src/panel.py. No value of the reference solution is used.
Usage: python src/physics_features.py [--jobs 2]   (needs data/processed/surface/, about 2.5 min with 2 jobs)     Output: results/physics_features.csv (600 cases of the task scarce)
Columns:
- cl_panel: CL of the potential flow (Kutta condition).
- cp_min: lowest Cp of the potential flow. x_cp_min: its x position (m).
- s_stag: distance along the surface from the leading edge (lowest x) to the stagnation point (m), upper side positive.
- recovery_up, recovery_low: Cp at 97 % of the chord minus the lowest Cp of the side (pressure rise that the boundary layer must go through).
- theta_up, theta_low: momentum thickness at 97 % of the chord (m), integral formula of src/panel.py.
- ue_up, ue_low: speed / U_inf of the potential flow at 97 % of the chord.
- cd_sy: Squire-Young estimate of CD: sum over both sides of 2 * theta * ue^3.2 (chord 1 m).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from data import PHYSICS, PHYSICS_COLUMNS, PROCESSED, case_params, load_splits, surface_loop
from panel import momentum_thickness, solve

torch.set_num_threads(2)  # Each job uses 2 threads, so that the PC is not overloaded.


def features(name):
    g = np.load(PROCESSED / "surface" / f"{name}.npz")
    loop = surface_loop(g["points"][g["to_sub"], :2], g["lines"])
    points = g["points"][g["to_sub"], :2][loop].astype(float)
    p = case_params(name)
    _, speed, lift = solve(points, np.radians(p["aoa"]))
    speed = speed.cpu().numpy()
    k, te = len(speed), int(points[:-1, 0].argmax())
    order = (np.arange(k) + te) % k  # From the trailing edge: lower side, leading edge, upper side (clockwise).
    ds = np.linalg.norm(np.diff(points, axis=0), axis=1)[order]
    mid = ((points[:-1] + points[1:]) / 2)[order]
    v = speed[order]
    change = np.where((v[:-1] < 0) & (v[1:] >= 0) & (mid[1:, 0] < 0.5))[0]
    assert len(change) == 1, f"{name}: {len(change)} stagnation points"
    cp = 1 - v ** 2
    s = np.cumsum(ds) - ds / 2
    le = int(mid[:, 0].argmin())
    out = {"cl_panel": lift, "cp_min": cp.min(), "x_cp_min": mid[cp.argmin(), 0], "s_stag": s[le] - s[change[0]]}
    cd_sy = 0.0
    for tag, side in (("up", np.arange(change[0] + 1, k)), ("low", np.arange(change[0], -1, -1))):
        theta = momentum_thickness(np.abs(v[side]), ds[side], p["U"])
        last = np.where(mid[side, 0] <= 0.97)[0][-1]
        ue = abs(v[side][last])
        out[f"recovery_{tag}"] = cp[side][last] - cp[side][: last + 1].min()
        out[f"theta_{tag}"], out[f"ue_{tag}"] = theta[last], ue
        cd_sy += 2 * theta[last] * ue ** 3.2
    out["cd_sy"] = cd_sy
    assert np.isfinite(list(out.values())).all(), name
    return [out[c] for c in PHYSICS_COLUMNS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    sp = load_splits("scarce")
    names = sp["train"] + sp["val"] + sp["test"]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(features, names, chunksize=10))
    with open(PHYSICS, "w", encoding="utf-8") as f:
        f.write("case," + ",".join(PHYSICS_COLUMNS) + "\n")
        f.writelines(f"{c}," + ",".join(f"{x:.8g}" for x in r) + "\n" for c, r in zip(names, rows))
    print(f"{PHYSICS}: {len(rows)} cases")


if __name__ == "__main__":
    main()
