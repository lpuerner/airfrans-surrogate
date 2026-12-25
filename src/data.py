"""Shared paths and helpers for the AirfRANS data."""
import functools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

RAW = Path("data/raw/AirfRANS")
PROCESSED = Path("data/processed")
NEURALFOIL = Path("results/neuralfoil.csv")
NEURALFOIL_LAYER = Path("results/neuralfoil_layer.npz")
CORRECTED = Path("results/forces_corrected.csv")
# The CL and CD files of the three Gaussian processes of src/correct_forces.py (names of the glossary in CLAUDE.md).
CORRECTED_FILES = {"neuralfoil": CORRECTED, "shape": Path("results/forces_corrected_shape.csv"), "physics": Path("results/forces_corrected_physics.csv")}
PHYSICS = Path("results/physics_features.csv")  # src/physics_features.py
PHYSICS_COLUMNS = ["cl_panel", "cp_min", "x_cp_min", "s_stag", "recovery_up", "recovery_low", "theta_up", "theta_low", "ue_up", "ue_low", "cd_sy"]
# numbers_no_neuralfoil and lift_no_neuralfoil use the shape Gaussian process. The old runs on Drive have these names.
FIRST_FIELDS = ["numbers", "lift", "complete", "numbers_no_neuralfoil", "lift_no_neuralfoil", "numbers_physics", "lift_physics", "layer_physics"]  # The versions of --first-field, see load_first.
INPUTS = ["x", "y", "uinf_x", "uinf_y", "dist", "nx", "ny"]
TARGETS = ["ux", "uy", "p", "nut"]
TASKS = ["scarce", "reynolds", "aoa"]
BOX = (-2.0, 4.0, -1.5, 1.5)  # Crop box of the paper in m: x min, x max, y min, y max.
CAMBER_AT = [0.05, 0.10, 0.25, 0.50, 0.75]  # Positions of the camber inputs, as a part of the chord.
NU = 1.56e-5  # Kinematic viscosity in m2/s. The chord is 1 m, thus Re = U / NU.


def case_params(name):
    """Read the input parameters from the case name airFoil2D_SST_<U>_<AoA>_<NACA numbers>."""
    v = [float(t) for t in name.split("_")[2:]]
    return {"U": v[0], "aoa": v[1], "family": "5-digit" if len(v) == 6 else "4-digit",
            "naca": v[2:], "thickness": v[-1]}


def uinf(name):
    """Return the inlet velocity vector (m/s) from the case name."""
    p = case_params(name)
    a = np.radians(p["aoa"])
    return np.array([p["U"] * np.cos(a), p["U"] * np.sin(a)], dtype=np.float32)


def no_slip_factor(x, length=0.1):
    """Return d / (d + length) of each node, (n, 1). d: distance from the surface, length in mm. It is exactly 0 on the surface and almost 1 far from it."""
    return x[:, 4:5] / (x[:, 4:5] + np.float32(length * 1e-3))


def target_scale(name, scale):
    """Return the divisors of ux, uy, p, nut: 1 for "std", and U, U, U^2, U (U = inlet speed of the case) for "uinf"."""
    u = case_params(name)["U"]
    return np.array([u, u, u * u, u] if scale == "uinf" else [1, 1, 1, 1], np.float32)


def shape_inputs(x):
    """Return the shape of the airfoil: the camber at 5, 10, 25, 50 and 75 % of the chord and the maximum thickness, in m (chord = 1 m).

    x: the inputs of all nodes of one case. The distance of the surface nodes is 0, and the sign of ny separates the two sides.
    """
    s = x[x[:, 4] == 0]
    s = s[np.argsort(s[:, 0])]
    at = np.append(CAMBER_AT, np.linspace(0.2, 0.4, 41))  # The maximum thickness of the NACA airfoils is at 30 % of the chord.
    a, b = (np.interp(at, s[m, 0], s[m, 1]) for m in (s[:, 6] > 0, s[:, 6] < 0))
    n = len(CAMBER_AT)
    return np.append((a[:n] + b[:n]) / 2, np.abs(a[n:] - b[n:]).max()).astype(np.float32)


def surface_direction(x):
    """Return the unit vector from the nearest surface node to each node. On the surface, it is the surface normal.

    The mesh lines are not exactly normal to the surface: the direction to the nearest surface node alone has an error of about 8 deg near the surface.
    Thus, add 3 mm (the approximate distance between two surface nodes) of the surface normal of this node. Far from the surface, this has no effect.
    """
    s = x[x[:, 4] == 0]
    i = cKDTree(s[:, :2]).query(x[:, :2])[1]
    v = x[:, :2].astype(float) - s[i, :2] + 0.003 * s[i, 5:7]
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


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


def load_neuralfoil(name):
    """Return the values of NeuralFoil for one case: CL, log10(CD), log10(H) near the trailing edge on the upper and on the lower side."""
    if not NEURALFOIL.exists():
        raise FileNotFoundError(f"{NEURALFOIL} does not exist. Run: python src/neuralfoil_cases.py")
    for line in NEURALFOIL.read_text().splitlines()[1:]:
        case, cl, cd, upper, lower, _ = line.split(",")
        if case == name:
            return np.array([float(cl), *np.log10(np.maximum([float(cd), float(upper), float(lower)], [1e-4, 1, 1]))], np.float32)
    raise KeyError(f"{NEURALFOIL} does not have the case {name}")


@functools.cache
def load_physics():
    """Return {case name: {column: value}} of src/physics_features.py for the 600 cases of the task scarce."""
    if not PHYSICS.exists():
        raise FileNotFoundError(f"{PHYSICS} does not exist. Run: python src/physics_features.py")
    lines = PHYSICS.read_text().splitlines()
    assert lines[0].split(",")[1:] == PHYSICS_COLUMNS, f"{PHYSICS} is from an old version. Run: python src/physics_features.py"
    return {r.split(",")[0]: dict(zip(PHYSICS_COLUMNS, map(float, r.split(",")[1:]))) for r in lines[1:]}


def load_parts(name):
    """Return the parts of the surface and of the wake of one case, see flow_parts in src/panel.py."""
    with np.load(PROCESSED / "panel" / f"{name}.npz") as d:
        if "parts" not in d:
            raise KeyError(f"the panel file of {name} is from an old version. Run: python src/panel.py")
        return d["parts"]


def surface_tokens(name, x, wind=False):
    """Return the 88 parts of load_parts as the inputs of the surface encoder: (88, 10).

    0, 1: center in m. 2, 3: direction of the part. 4: speed / U_inf of the potential flow. 5: log10(theta) + 3. 6: log10(length) + 2.
    7: 1 for the wake. 8, 9: 1 for the lower side, 1 for the upper side.
    x: the inputs of all nodes of the case. wind: center and direction in the wind frame (see rotate).
    """
    p = load_parts(name)
    c, t = p[:, 7:9], p[:, 2:4] - p[:, :2]
    t = t / np.linalg.norm(t, axis=1, keepdims=True)
    if wind:
        c, t = rotate(c, x), rotate(t, x)
    return np.column_stack([c, t, p[:, 5:7], p[:, 9:10], p[:, 4:5], p[:, 10:12]]).astype(np.float32)


def load_gp(name, version):
    """Return the fields of src/gp_field.py at the nodes: ux / U_inf, uy / U_inf, p / U_inf^2, nut / U_inf. version: "gp" or "gp_no_neuralfoil"."""
    path = PROCESSED / version / f"{name}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run: python src/gp_field.py{' --no-neuralfoil' if version != 'gp' else ''}")
    return np.load(path)


def load_corrected(name, gp="neuralfoil", std=False):
    """Return CL and CD of one case from the Gaussian process gp of src/correct_forces.py (neuralfoil, shape or physics).

    std: also return the standard deviation of the Gaussian process for CL and for ln CD.
    """
    path = CORRECTED_FILES[gp]
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run: python src/correct_forces.py --save --gp {gp}")
    for line in path.read_text().splitlines()[1:]:
        case, *v = line.split(",")
        if case == name:
            if std and len(v) < 4:
                raise ValueError(f"{path} has no standard deviation. Run: python src/correct_forces.py --save --gp {gp}")
            return tuple(map(float, v if std else v[:2]))
    raise KeyError(f"{path} does not have the case {name}")


def load_first(name, version):
    """Return the first field of src/first_field.py: (values at the nodes, values of the case).

    The values of the case are the corrected CL and log10(corrected CD).
    version "numbers": no values at the nodes. "lift": ux / U_inf, uy / U_inf, p / U_inf^2 of the fixed-lift potential flow.
    "complete": also ux / U_inf, uy / U_inf, nut / U_inf and log10(nut / U_inf) with the boundary layer and the wake.
    "numbers_no_neuralfoil", "lift_no_neuralfoil": as "numbers" and "lift", but CL and CD come from the shape Gaussian process.
    "numbers_physics", "lift_physics": as "numbers" and "lift", but CL and CD come from the physics Gaussian process.
    "layer_physics": as "numbers_physics", and 4 more values of the case from src/physics_features.py in place of the NeuralFoil
    shape factors: log10 of the momentum thickness and ln(1 + pressure rise) at 97 % of the chord, upper and lower side.
    """
    kind, _, gp = version.partition("_")
    gp = {"": "neuralfoil", "no_neuralfoil": "shape"}.get(gp, gp)
    cl, cd = load_corrected(name, gp)
    case = np.array([cl, np.log10(cd)], np.float32)
    if kind == "layer":
        v = load_physics()[name]
        return None, np.append(case, [np.log10(v["theta_up"]), np.log10(v["theta_low"]), np.log1p(v["recovery_up"]), np.log1p(v["recovery_low"])]).astype(np.float32)
    if kind == "numbers":
        return None, case
    path = PROCESSED / ("first" if gp == "neuralfoil" else f"first_{gp}") / f"{name}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run: python src/first_field.py --gp {gp}")
    return np.load(path)[:, :3 if kind == "lift" else 7], case


def load_panel(name, layer=False, body=False, neuralfoil=False, gp="", first_field=""):
    """Return the result of src/panel.py: (values at the nodes, values of the case).

    The potential flow: ux / U_inf, uy / U_inf, p / U_inf^2 at the nodes, and CL of the case.
    layer: add log10(theta) and the speed at the nearest surface node, and log10(theta) at the trailing edge, upper and lower side.
    body: add the 4 body-fitted coordinates of src/panel.py at the nodes.
    neuralfoil: add the 4 values of load_neuralfoil to the values of the case.
    gp: the version of load_gp. Add its 4 fields at the nodes (empty: no fields).
    first_field: the version of load_first. Add its values at the nodes and its values of the case (2, or 6 for layer_physics; empty: no values).
    """
    path = PROCESSED / "panel" / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run: python src/panel.py")
    d = np.load(path)
    if (layer and "layer" not in d) or (body and "body" not in d):
        raise KeyError(f"{path} is from an old version. Run: python src/panel.py")
    nodes = [d["nodes"]] + ([d["layer"]] if layer else []) + ([d["body"]] if body else []) + ([load_gp(name, gp)] if gp else [])
    case = [[d["cl"]], d["theta_te"] if layer else [], load_neuralfoil(name) if neuralfoil else []]
    if first_field:
        at_nodes, values = load_first(name, first_field)
        nodes += [] if at_nodes is None else [at_nodes]
        case.append(values)
    return np.column_stack(nodes), np.concatenate(case)


def rotate(v, x, back=False):
    """Turn the vectors v (n, 2) into the wind frame: the x axis is the inflow direction. back: from the wind frame into the airfoil frame.

    x: the inputs of all nodes of one case. The inflow direction comes from U_inf (columns 2, 3).
    """
    c, s = x[0, 2:4] / np.hypot(x[0, 2], x[0, 3])
    s = -s if back else s
    return np.column_stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]]).astype(v.dtype)


def model_inputs(x, log_dist, shape=False, direction=False, panel=None, wind=False):
    """Make the inputs of the model from the 7 inputs of the paper. x: the inputs of all nodes of one case.

    log_dist: log10(distance). The first nodes are at 1 to 2 um, the surface nodes get 1 um.
    shape: the 6 values of shape_inputs, the same for all nodes of the case.
    direction: replace nx, ny (0 at all nodes that are not on the surface) by surface_direction.
    panel: the result of load_panel. Add its values at the nodes and its values of the case. The values of the case are the last columns.
    wind: turn x, y, nx, ny and the panel ux, uy into the wind frame (see rotate). U_inf x, U_inf y become the speed U and the angle of attack in rad.
        The shape inputs stay in the airfoil frame.
    """
    extra = [np.log10(np.maximum(x[:, 4], 1e-6))] if log_dist else []
    if panel is not None:
        extra.append(np.column_stack([rotate(panel[0][:, :2], x), panel[0][:, 2:]]) if wind else panel[0])
    if shape:
        extra += [np.full(len(x), v, np.float32) for v in shape_inputs(x)]
    if panel is not None:
        extra += [np.full(len(x), v, np.float32) for v in panel[1]]
    if direction:
        x = np.column_stack([x[:, :5], surface_direction(x)])
    if wind:
        u = rotate(x[:1, 2:4], x)[0]
        assert abs(u[1]) < 1e-5 * u[0], "the inflow is not on the x axis of the wind frame"
        alpha = np.arctan2(x[0, 3], x[0, 2])
        x = np.column_stack([rotate(x[:, :2], x), np.full(len(x), u[0]), np.full(len(x), alpha), x[:, 4], rotate(x[:, 5:7], x)]).astype(np.float32)
    return np.column_stack([x, *extra]) if extra else x


def first_case_count(first_field):
    """Return the number of values of the case of load_first for this version (0 without a first field)."""
    return 0 if not first_field else 6 if first_field.startswith("layer") else 2


def case_columns(n_in, shape, panel=False, layer=False, neuralfoil=False, first_field=""):
    """Return the columns of model_inputs that are constant in one case: U_inf and, if used, the 6 shape inputs, the CL and the 2 theta of the panel method, the 4 values of NeuralFoil and the corrected CL and CD."""
    return [2, 3] + list(range(n_in - 6 * shape - panel - 2 * layer - 4 * neuralfoil - first_case_count(first_field), n_in))


def overfitting_rate(log):
    """Return validation loss / training loss at the end of the training: the median of the last 25 epochs. nan if there is no validation set.

    The epoch with the lowest validation loss is not a good basis: it is at a different time in each run, and the rate increases during the training.
    """
    return float(np.median(log["val_loss"][-25:] / log["train_loss"][-25:]))


def crop_mask(xy):
    """Return True for the nodes inside the crop box."""
    return (xy[:, 0] >= BOX[0]) & (xy[:, 0] <= BOX[1]) & (xy[:, 1] >= BOX[2]) & (xy[:, 1] <= BOX[3])


def load_splits(task):
    """Return the case names of one task: {"train": [...], "val": [...], "test": [...]}."""
    return json.loads((PROCESSED / "splits.json").read_text())[task]


def load_stats(path):
    """Return the mean and the standard deviation of the training set as float32 arrays."""
    return {k: np.array(v, np.float32) for k, v in json.loads(Path(path).read_text()).items() if k != "nodes"}


def load_case(name):
    """Return (inputs, targets, surface mask) of one processed case."""
    d = np.load(PROCESSED / f"{name}.npz")
    return d["inputs"], d["targets"], d["surf"]


def load_reference_forces():
    """Return {case name: (CD from the pressure, CD from the friction, CL)} of the reference solution for all processed cases."""
    path = PROCESSED / "forces_ref.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run: python src/reference_forces.py")
    rows = (line.split(",") for line in path.read_text().splitlines()[1:])
    return {r[0]: tuple(map(float, r[1:])) for r in rows}
