"""Calculate the drag coefficient CD and the lift coefficient CL of the reference solution and of the predictions.

Method (same as in the code of the AirfRANS authors): integrate the pressure and the wall shear stress on the surface.
The wall shear stress comes from the velocity gradient in the first cells. The velocity on the surface is 0 m/s.
src/evaluate.py uses these functions. Run src/prepare_surface.py (geometry) and src/reference_forces.py (reference solution)
one time first. After that, the raw data is not necessary.
"""
import json

import matplotlib
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from data import NU, PROCESSED, case_params, surface_loop

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROFILE_AT, PROFILE_LENGTH = (0.25, 0.50, 0.75, 0.95), 0.1  # Velocity profiles of FluidsBench: x / chord on the upper side, length of the lines in m.
PAPER_MLP_SCARCE = {"cd_rel_error": 4.54, "cl_rel_error": 0.20, "cd_spearman": 0.25, "cl_spearman": 0.9927}  # Table 21, test set


# The score of FluidsBench uses the first four. The last one has equal weights of the surface nodes.
FIELD_ERRORS = ("velocity_rel_l2_percent", "p_rel_l2_percent", "p_surface_rel_l2_percent", "wall_shear_rel_l2_percent", "wall_shear_equal_rel_l2_percent")


def relative_l2(ref, pred, weight=1.0):
    """Return 100 * sqrt(sum(weight * error^2) / sum(weight * reference^2)). A vector counts with its squared length."""
    ref, pred = (np.asarray(v, float).reshape(len(v), -1) for v in (ref, pred))
    return 100 * np.sqrt((weight * ((pred - ref) ** 2).sum(1)).sum() / (weight * (ref ** 2).sum(1)).sum())


def velocity_profiles(name, fields):
    """Return ux / U_inf and uy / U_inf on the 4 profile lines: (4, 1001, 2). None if the file of src/prepare_surface.py does not exist."""
    path = PROCESSED / "profiles" / f"{name}.npz"
    if not path.exists():
        return None
    d = np.load(path)
    return np.einsum("nk,nkj->nj", d["weights"], fields[d["nodes"], :2]).reshape(len(PROFILE_AT), -1, 2) / case_params(name)["U"]


def profile_r2(ref, pred):
    """Return R2 of the velocity profiles for each line and each component (4, 2). ref, pred: (cases, 4, 1001, 2), all cases together.

    The score of FluidsBench is the mean of the 8 values, each one limited to 0 to 1.
    """
    return 1 - ((pred - ref) ** 2).sum((0, 2)) / ((ref - ref.mean((0, 2), keepdims=True)) ** 2).sum((0, 2))


class Surface:
    """The surface of one case and the cells that touch it."""

    def __init__(self, name):
        path = PROCESSED / "surface" / f"{name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist. Run: python src/prepare_surface.py")
        d = np.load(path)
        self.sub = pv.UnstructuredGrid({pv.CellType.QUAD: d["cells"]}, d["points"])
        self.ids, self.to_sub, self.lines, self.length, self.normal = (d[k] for k in ("ids", "to_sub", "lines", "length", "normal"))
        p = case_params(name)
        self.q, self.aoa = 0.5 * p["U"] ** 2, np.radians(p["aoa"])

    def stress(self, f):
        """Return the viscous stress tensor at the surface nodes. f: ux, uy, ... of the nodes of the cells."""
        u = np.column_stack([f[:, :2], np.zeros(len(f))])
        u[self.to_sub] = 0.0  # No-slip condition.
        self.sub.point_data["u"] = u
        g = self.sub.compute_derivative(scalars="u", gradient="g").point_data["g"].reshape(-1, 3, 3)[self.to_sub, :2, :2]
        return NU * (g + g.transpose(0, 2, 1))

    def node_normal(self):
        """Return the normal of each surface node: the mean of the normals of its two lines."""
        normal = np.zeros((len(self.to_sub), 2))
        for end in self.lines.T:
            np.add.at(normal, end, self.normal)
        return normal / np.linalg.norm(normal, axis=1, keepdims=True)

    def pressure_shift(self, d_cd, d_cl):
        """Return (numbers of the surface nodes in the processed file, change of p at these nodes) that changes CD by d_cd and CL by d_cl (F1).

        The change is dp = q (a n.e_drag + b n.e_lift) at the surface nodes only. a and b come from a 2 x 2 system,
        because CD and CL are linear in p. This is the smallest smooth change of the surface pressure for the two values.
        """
        e = np.array([[np.cos(self.aoa), np.sin(self.aoa)], [-np.sin(self.aoa), np.cos(self.aoa)]])  # Drag direction, lift direction.
        g = self.node_normal() @ e.T  # (nodes, 2)
        mid = 0.5 * (g[self.lines[:, 0]] + g[self.lines[:, 1]])
        a = -(self.normal * self.length[:, None]) @ e.T  # Change of CD and CL for dp / q = 1 on one line.
        ab = np.linalg.solve(a.T @ mid, [d_cd, d_cl])
        return self.ids[self.to_sub], self.q * g @ ab

    def wall_shear(self, fields):
        """Return (numbers of the surface nodes in the processed file, wall shear stress / (0.5 U_inf^2) in x and y at these nodes)."""
        normal = self.node_normal()
        tau = self.stress(np.asarray(fields[self.ids, :2], float))
        return self.ids[self.to_sub], np.einsum("nij,nj->ni", tau, normal) / self.q

    def slope_correction(self, x, fields, wall_shear=None):
        """Return the fields with a new velocity at the first nodes above the surface. x: inputs of the processed nodes.

        So near the surface, nut is almost 0 and the velocity is parallel to the surface: u = tau d / nu + (dp/ds) d^2 / (2 nu),
        with tau = wall shear stress / density. dp/ds comes from the surface pressure of the fields (mean of 11 nodes).
        tau is the best fit to the predicted velocity of the nodes with d < 7 um, or it comes from wall_shear (all nodes, unit of wall_shear()).
        """
        order = surface_loop(self.sub.points[self.to_sub, :2], self.lines)[:-1]
        nodes, normal = self.ids[self.to_sub][order], self.node_normal()[order]
        xy, along = x[nodes, :2].astype(float), np.column_stack([-normal[:, 1], normal[:, 0]])
        ds = ((np.roll(xy, -1, 0) - np.roll(xy, 1, 0)) * along).sum(1)
        p = fields[nodes, 2].astype(float)
        flat = np.abs(ds) > 1e-9  # ds is 0 at a sharp trailing edge.
        slope = np.where(flat, (np.roll(p, -1) - np.roll(p, 1)) / np.where(flat, ds, 1), 0)
        slope = np.convolve(np.pad(slope, 5, mode="wrap"), np.ones(11) / 11, "valid")
        near = np.where((x[:, 4] > 0) & (x[:, 4] < 7e-6))[0]
        base = cKDTree(xy).query(x[near, :2])[1]
        d = x[near, 4].astype(float)
        above = np.abs(((x[near, :2] - xy[base]) * along[base]).sum(1)) < 0.3 * d + 1e-7  # Only the nodes on the normal of their surface node.
        near, base, d = near[above], base[above], d[above]
        if wall_shear is None:
            u = (fields[near, :2] * along[base]).sum(1) - slope[base] * d ** 2 / (2 * NU)
            tau = NU * np.bincount(base, u * d, len(nodes)) / np.maximum(np.bincount(base, d ** 2, len(nodes)), 1e-30)
        else:
            tau = self.q * (wall_shear[nodes] * along).sum(1)
        first = np.isin(near, self.ids)  # The nodes of the cells that touch the surface. Only these set the wall shear stress.
        near, base, d = near[first], base[first], d[first]
        out = np.array(fields)
        out[near, :2] = ((tau[base] * d + slope[base] * d ** 2 / 2) / NU)[:, None] * along[base]
        return out

    def fluidsbench_errors(self, ref, pred):
        """Return the field errors of FluidsBench (relative L2 in %) from the fields ref and pred of the processed nodes, in the order of FIELD_ERRORS.

        Length weights: each surface node counts with half of its two lines.
        """
        nodes, w_ref = self.wall_shear(ref)
        w_pred = self.wall_shear(pred)[1]
        length = np.bincount(self.lines.ravel(), np.repeat(self.length / 2, 2), len(self.to_sub))
        return [relative_l2(ref[:, :2], pred[:, :2]), relative_l2(ref[:, 2], pred[:, 2]), relative_l2(ref[nodes, 2], pred[nodes, 2], length),
                relative_l2(w_ref, w_pred, length), relative_l2(w_ref, w_pred)]

    def friction_drag(self, wall_shear):
        """Return CD from the friction. wall_shear: the values of all processed nodes, same unit as in wall_shear()."""
        w = wall_shear[self.ids[self.to_sub]]
        f = ((w[self.lines[:, 0]] + w[self.lines[:, 1]]) / 2 * self.length[:, None]).sum(0)
        return f @ [np.cos(self.aoa), np.sin(self.aoa)]

    def coefficients(self, fields):
        """Return CD from the pressure, CD from the friction, and CL. fields: ux, uy, p, ... of the processed nodes."""
        f = np.asarray(fields[self.ids, :3], float)
        p, tau = f[self.to_sub, 2], self.stress(f)
        mid = lambda v: 0.5 * (v[self.lines[:, 0]] + v[self.lines[:, 1]])  # noqa: E731  Node values -> line centers.
        dl = self.length[:, None]
        pressure = (-mid(p)[:, None] * self.normal * dl).sum(0) / self.q
        friction = (np.einsum("nij,nj->ni", mid(tau), self.normal) * dl).sum(0) / self.q
        drag, lift = np.array([np.cos(self.aoa), np.sin(self.aoa)]), np.array([-np.sin(self.aoa), np.cos(self.aoa)])
        return pressure @ drag, friction @ drag, (pressure + friction) @ lift


def extra_targets(name, y):
    """Return the extra targets of all nodes of one case, calculated from its 4 fields y: (n, 3).

    0: total pressure / U_inf^2. 1, 2: wall shear stress / (0.5 U_inf^2) in x and y, 0 at the nodes that are not on the surface.
    """
    out = np.zeros((len(y), 3), np.float32)
    out[:, 0] = (y[:, 2] + 0.5 * (y[:, :2] ** 2).sum(1)) / case_params(name)["U"] ** 2
    nodes, w = Surface(name).wall_shear(y)
    out[nodes, 1:] = w
    return out


def scores(ref, pred):
    return {"rel_error": float(np.mean(np.abs((pred - ref) / ref))), "median_rel_error": float(np.median(np.abs((pred - ref) / ref))),
            "spearman": float(spearmanr(ref, pred)[0]), "r2": float(1 - ((pred - ref) ** 2).sum() / ((ref - ref.mean()) ** 2).sum())}


def save_forces(out, split, names, v, run, task, friction=None, tag=None):
    """Save the table, the metrics and the plot of CD and CL. v: one row per case, 3 reference values and 3 predictions.

    friction: CD from the friction, from the wall shear stress that the model predicts directly (only with --extra-targets).
    """
    assert np.isfinite(v).all()
    table = v if friction is None else np.column_stack([v, friction])
    np.savetxt(out / f"forces_{tag or split}.csv", np.column_stack([names, table.round(6)]), fmt="%s", delimiter=",", comments="",
               header="case,cd_pressure_ref,cd_friction_ref,cl_ref,cd_pressure_pred,cd_friction_pred,cl_pred" + ("" if friction is None else ",cd_friction_direct"))
    cd, cl = (v[:, 0] + v[:, 1], v[:, 3] + v[:, 4]), (v[:, 2], v[:, 5])
    res = {"split": split, "cases": len(names), "cd": scores(*cd), "cl": scores(*cl),
           "cd_pressure": scores(v[:, 0], v[:, 3]), "cd_friction": scores(v[:, 1], v[:, 4])}
    if friction is not None:
        res["cd_friction_direct"] = scores(v[:, 1], friction)
        res["cd_direct"] = scores(cd[0], v[:, 3] + friction)
    if task == "scarce":
        res["paper_mlp_scarce_test"] = PAPER_MLP_SCARCE
    (out / f"forces_{tag or split}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

    label = {"val": "validation set", "test": "test set"}[split]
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
    fig.suptitle(f"{run}, {label}")
    fig.savefig(out / f"forces_{tag or split}.png", dpi=130)
