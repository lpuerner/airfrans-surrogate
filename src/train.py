"""Train the pointwise MLP on the training set. Log the train loss and the val loss for each epoch.

Usage: python src/train.py --run mlp_test --epochs 20 [--task scarce] [--norm batch] [--width 64] [--activation relu] [--scale std] [--log-dist] [--direction] [--panel] [--boundary-layer] [--body] [--neuralfoil] [--panel-correction] [--extra-targets 0] [--no-total-pressure] [--no-slip] [--mix-cases] [--residual] [--panel-p] [--nut-first] [--nut-rule 0] [--nut-log] [--divided-velocity 0] [--near-nodes 0] [--max-distance 0 --outer-run RUN] [--gp [gp_no_neuralfoil]] [--first-field lift] [--fourier 0] [--shape] [--second] [--weight-decay 0] [--second-weight-decay 0] [--second-dropout 0] [--nodes 32000] [--seed 0] [--out results/runs] [--resume]
The script uses the GPU if there is one.
Output: <out>/<run>/ with config.json, stats.json, log.csv, best.pt (lowest val loss), last.pt,
and checkpoint.pt (to continue a run).
The tasks reynolds and aoa have no validation set. Then the val loss is nan and the script does not write best.pt.
The log has the loss of the 4 fields only, also with --extra-targets.
With --gp, the log also has the loss of the fields and not of the correction, so that it is comparable. The train loss uses the weights of the cases.
With --nut-log, the train loss uses the logarithm of nut, but the val loss uses nut. Thus the train loss is not comparable with the other runs.
With --divided-velocity, the train loss uses the divided velocity, but the val loss uses the velocity. With --max-distance, both losses use only the nodes near the surface.
CAUTION: The losses of runs with a different --scale are not comparable. Compare the metrics of evaluate.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import FIRST_FIELDS, PROCESSED, TASKS, load_case, load_gp, load_panel, load_parts, load_splits, load_stats, model_inputs, no_slip_factor, rotate, surface_tokens, target_scale
from model import ACTIVATIONS, build_model


def add_run_stats(stats, names, scale, log_dist, shape, direction, panel, layer, body, neuralfoil, gp, first_field, wind, limit=np.inf):
    """Add the mean and the standard deviation of the scaled targets and of the optional inputs, from the training set.

    limit: use only the nodes up to this distance from the surface in m, then all inputs get new values.
    """
    first = 0 if wind or limit < np.inf else 5 if direction else 7  # The direction replaces the inputs 5 and 6 (nx, ny). The wind frame changes all inputs.
    n, s1, s2 = 0, 0.0, 0.0
    for c in names:
        x, y, _ = load_case(c)
        y = np.column_stack([rotate(y[:, :2], x), y[:, 2:]]) if wind else y
        a = np.column_stack([y / target_scale(c, scale), model_inputs(x, log_dist, shape, direction, load_panel(c, layer, body, neuralfoil, gp, first_field) if panel else None, wind)[:, first:]])[x[:, 4] <= limit].astype(np.float64)
        n, s1, s2 = n + len(a), s1 + a.sum(0), s2 + (a ** 2).sum(0)
    mean = s1 / n
    std = np.sqrt(s2 / n - mean ** 2)
    stats["mean_scaled"], stats["std_scaled"] = mean[:4].tolist(), std[:4].tolist()
    stats["mean_in"][first:] = mean[4:].tolist()
    stats["std_in"][first:] = std[4:].tolist()


def add_divided_stats(stats, names, length, limit):
    """Add the mean and the standard deviation of the divided velocity: ux, uy / (U_inf * factor), without the surface nodes. length: see no_slip_factor."""
    n, s1, s2 = 0, 0.0, 0.0
    for c in names:
        x, y, _ = load_case(c)
        use = (x[:, 4] > 0) & (x[:, 4] <= limit)
        v = (y[use, :2] / target_scale(c, "uinf")[:2] / no_slip_factor(x[use], length)).astype(np.float64)
        n, s1, s2 = n + len(v), s1 + v.sum(0), s2 + (v ** 2).sum(0)
    stats["mean_divided"], stats["std_divided"] = (s1 / n).tolist(), np.sqrt(s2 / n - (s1 / n) ** 2).tolist()


def add_gp_stats(stats, names, gp):
    """Replace the statistics of the targets by the statistics of the correction: reference solution - Gaussian process field.

    A few cases with separated flow have a very large correction. Thus, the scale of each field is the root mean square without the 5 % worst cases,
    and a case with a large correction gets a smaller weight in the loss.
    """
    ms = np.array([((load_case(c)[1] / target_scale(c, "uinf") - load_gp(c, gp)).astype(np.float64) ** 2).mean(0) for c in names])
    scale = np.sqrt(np.sort(ms, 0)[:len(names) - len(names) // 20].mean(0))
    stats["std_field"] = stats["std_scaled"]  # The log uses it.
    stats["mean_scaled"], stats["std_scaled"] = [0.0] * 4, scale.tolist()
    stats["case_weight"] = (1 / np.maximum(1, (ms / scale ** 2).mean(1))).tolist()


def add_extra_stats(stats, names):
    """Add the mean and the standard deviation of the extra targets, from the training set. Use only the surface nodes for the wall shear stress."""
    from forces import extra_targets
    parts = []
    for c in names:
        _, y, s = load_case(c)
        e = extra_targets(c, y).astype(np.float64)
        parts.append([(v.size, v.sum(), (v ** 2).sum()) for v in (e[:, 0], e[s, 1], e[s, 2])])
    n, s1, s2 = np.sum(parts, 0).T
    stats["mean_extra"], stats["std_extra"] = (s1 / n).tolist(), np.sqrt(s2 / n - (s1 / n) ** 2).tolist()


def add_extra_targets(cases, names, st, dev):
    """Add the normalized extra targets to the targets of the loaded cases."""
    from forces import extra_targets
    out = []
    for (x, y, s), c in zip(cases, names):
        e = (extra_targets(c, load_case(c)[1]) - st["mean_extra"]) / st["std_extra"]
        out.append((x, torch.cat([y, torch.from_numpy(e.astype(np.float32)).to(dev)], 1), s))
    return out


def load_normalized(names, st, dev, scale, log_dist, shape, direction, panel, layer, body, neuralfoil, gp, first_field, wind, limit=np.inf, divided=0.0):
    """Load the cases and normalize them with the statistics of the training set. limit: see add_run_stats.

    divided: length in mm of the divided velocity, the target in place of ux, uy (0: ux, uy). It has no value on the surface: the target is 0 there and the loss does not use it.
    """
    mean, std = (st["mean_scaled"], st["std_scaled"]) if scale == "uinf" else (st["mean_out"], st["std_out"])
    out = []
    for c in names:
        x, y, s = load_case(c)
        near, factor = x[:, 4] <= limit, no_slip_factor(x, divided) if divided else None
        y = np.column_stack([rotate(y[:, :2], x), y[:, 2:]]) if wind else y
        x = (model_inputs(x, log_dist, shape, direction, load_panel(c, layer, body, neuralfoil, gp, first_field) if panel else None, wind) - st["mean_in"]) / st["std_in"]
        y = (y / target_scale(c, scale) - (load_gp(c, gp) if gp else 0) - mean) / std
        if divided:
            v = (y[:, :2] * std[:2] + mean[:2]) / np.where(factor > 0, factor, 1)
            y[:, :2] = np.where(factor > 0, (v - st["mean_divided"]) / st["std_divided"], 0)
        x, y, s = x[near], y[near], s[near]
        out.append(tuple(torch.from_numpy(v).to(dev) for v in (x.astype(np.float32), y.astype(np.float32), s)))
    return out


def loss_fn(pred, y, surf, divided=False):
    """MSE on the volume nodes + MSE on the surface nodes (lambda = 1, as in the paper).

    divided: pred and y have the divided velocity. The velocity on the surface is always 0, thus its error there is 0.
    """
    loss = F.mse_loss(pred[~surf], y[~surf])
    if surf.any():
        loss = loss + (F.mse_loss(pred[surf, 2:], y[surf, 2:]) / 2 if divided else F.mse_loss(pred[surf], y[surf]))
    return loss


def extra_loss_fn(pred, y, surf, total_pressure=True):
    """MSE of the total pressure on the volume nodes (if total_pressure) + MSE of the wall shear stress on the surface nodes."""
    loss = F.mse_loss(pred[~surf, 4], y[~surf, 4]) if total_pressure else 0 * pred[0, 4]
    if surf.any():
        loss = loss + F.mse_loss(pred[surf, 5:], y[surf, 5:])
    return loss


def merge_cases(cases):
    """Return (x, y, surf) of all cases in one tensor each, and (first node, number of nodes) of each case. The list becomes empty to save memory."""
    size = torch.tensor([len(x) for x, _, _ in cases], device=cases[0][0].device)
    start = size.cumsum(0) - size
    merged = [torch.empty((int(size.sum()), *v.shape[1:]), dtype=v.dtype, device=v.device) for v in cases[0]]
    for i in range(len(cases) - 1, -1, -1):
        for big, v in zip(merged, cases.pop()):
            big[start[i]:start[i] + size[i]] = v
    return *merged, start, size


def near_surface_nodes(cases, x_max=0.05, limit=7e-6):
    """Return 2 groups of nodes with a distance from 0 to 7 um from the surface: x < 0.05 m (nose), and the other nodes.

    Each group is (numbers of the nodes in the merged cases, first position of each case, number of nodes of each case). cases: the inputs of each case, not normalized.
    """
    out = []
    for nose in (True, False):
        ids, first = [], 0
        for x in cases:
            ids.append(first + np.where((x[:, 4] > 0) & (x[:, 4] < limit) & ((x[:, 0] < x_max) == nose))[0])
            first += len(x)
        size = np.array([len(i) for i in ids])
        assert size.min() > 0, "a case has no node near the surface"
        out.append((np.concatenate(ids), size.cumsum() - size, size))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--task", default="scarce", choices=TASKS)
    ap.add_argument("--norm", default="batch", choices=["batch", "layer"])
    ap.add_argument("--width", type=int, default=64, help="number of values per hidden layer, a multiple of 8")
    ap.add_argument("--activation", default="relu", choices=list(ACTIVATIONS))
    ap.add_argument("--scale", default="std", choices=["std", "uinf"],
                    help="uinf: divide u and nut by U and p by U^2 of the case before the normalization")
    ap.add_argument("--log-dist", action="store_true", help="add log10(distance) as an input")
    ap.add_argument("--direction", action="store_true",
                    help="replace nx, ny by the direction from the nearest surface node, for all nodes")
    ap.add_argument("--panel", action="store_true", help="add the potential flow of the panel method as inputs. Run src/panel.py first")
    ap.add_argument("--boundary-layer", action="store_true", help="add the momentum thickness of the boundary layer as inputs, only with --panel")
    ap.add_argument("--body", action="store_true", help="add the position relative to the airfoil and its wake as inputs, only with --panel")
    ap.add_argument("--neuralfoil", action="store_true", help="add CL, CD and the shape factor H of NeuralFoil as inputs, only with --panel and --second")
    ap.add_argument("--panel-correction", action="store_true",
                    help="a third network predicts extra sources and vortices on the surface and in the wake, only with --panel and --second")
    ap.add_argument("--extra-targets", type=float, default=0.0,
                    help="predict also the total pressure and the wall shear stress, value: weight of their loss (0: no extra targets; 0.25: same weight as one field)")
    ap.add_argument("--no-total-pressure", action="store_true",
                    help="with --extra-targets: the loss uses the wall shear stress only. The model still has the output for the total pressure, do not use it")
    ap.add_argument("--gp", nargs="?", const="gp", default="", choices=["gp", "gp_no_neuralfoil"],
                    help="predict the correction of the Gaussian process fields, which are also inputs, only with --panel and --scale uinf. Run src/gp_field.py first. gp_no_neuralfoil: fields without the values of NeuralFoil")
    ap.add_argument("--no-slip", action="store_true",
                    help="multiply the predicted ux, uy by d / (d + 0.1 mm), d: distance from the surface. The velocity is then exactly 0 on the surface")
    ap.add_argument("--mix-cases", action="store_true",
                    help="each step uses nodes of all training cases (the same total number of nodes and steps), only with --second and --norm layer")
    ap.add_argument("--residual", action="store_true", help="4 residual blocks of the full width in place of the layers with width / 8 values, only with --second")
    ap.add_argument("--panel-p", action="store_true",
                    help="p = r + sigmoid(g) * p of the panel method, the model predicts r and g at each node, only with --panel and --scale uinf")
    ap.add_argument("--nut-first", action="store_true", help="predict nut first, the other outputs read it, only with --second")
    ap.add_argument("--nut-rule", type=float, default=0.0,
                    help="nut = r * U_inf * CD^n, the model predicts r and the corrected CD is an input, value: n (0: no rule; 1.7: fit of the training set), only with --first-field and --scale uinf")
    ap.add_argument("--nut-log", action="store_true",
                    help="the target of nut is ln(1 + nut / nu), a very high nut then has less weight in the loss, only with --mix-cases and --scale uinf")
    ap.add_argument("--divided-velocity", type=float, default=0.0,
                    help="the target is ux, uy / (d / (d + length)), d: distance from the surface, value: length in mm (0: ux, uy). The velocity is then exactly 0 on the surface, and the loss also sees the errors very near the surface, only with --scale uinf")
    ap.add_argument("--near-nodes", type=float, default=0.0,
                    help="part of the nodes of each step with a distance below 7 um from the surface, half of them at x < 0.05 m (0: only random nodes), only with --mix-cases")
    ap.add_argument("--max-distance", type=float, default=0.0,
                    help="near-surface network: use only the nodes up to this distance from the surface in mm (0: all nodes), only with --outer-run")
    ap.add_argument("--outer-run", default="", help="with --max-distance: the run in the same folder that predicts the other nodes")
    ap.add_argument("--first-field", default="", choices=["", *FIRST_FIELDS],
                    help="add the corrected CL and CD as inputs (numbers), also the fixed-lift potential flow (lift), also its boundary layer, wake and nut (complete), only with --panel and --second. Run src/first_field.py first")
    ap.add_argument("--surface", action="store_true",
                    help="surface encoder: the parts of the surface and of the wake exchange information, and each node reads them, only with --panel and --second")
    ap.add_argument("--wind", action="store_true",
                    help="inputs and targets ux, uy in the wind frame: the x axis is the inflow direction. The prediction is turned back")
    ap.add_argument("--fourier", type=float, default=0.0,
                    help="add 64 random Fourier features of the inputs, value: standard deviation of the frequencies (0: no Fourier features)")
    ap.add_argument("--shape", action="store_true", help="add the camber at 5 positions and the maximum thickness of the airfoil as inputs")
    ap.add_argument("--second", action="store_true",
                    help="a small second network reads U_inf and the shape inputs, and scales and shifts each hidden neuron of the main network")
    ap.add_argument("--second-weight-decay", type=float, default=0.0, help="AdamW weight decay for the second network only")
    ap.add_argument("--second-dropout", type=float, default=0.0, help="part of the hidden values of the second network that is 0 in a training step")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay (0: same as Adam, as in the paper)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--nodes", type=int, default=32000, help="random nodes per case and step")
    ap.add_argument("--lr", type=float, default=1e-3, help="maximum learning rate of the one-cycle schedule")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/runs", help="folder for the run folders, for example a Google Drive folder")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint.pt if it exists (saved every 10 epochs)")
    a = ap.parse_args()
    if (a.boundary_layer or a.body) and not a.panel:
        ap.error("--boundary-layer and --body need --panel")
    if (a.neuralfoil or a.panel_correction or a.first_field or a.surface) and not (a.panel and a.second):
        ap.error("--neuralfoil, --panel-correction, --first-field and --surface need --panel and --second")
    if a.surface and a.panel_correction:
        ap.error("--surface does not work with --panel-correction")

    if a.gp and (not a.panel or a.scale != "uinf" or a.extra_targets):
        ap.error("--gp needs --panel and --scale uinf, and it does not work with --extra-targets")
    if a.wind and (a.gp or a.first_field or a.body or a.panel_correction or a.extra_targets):
        ap.error("--wind does not work with --gp, --first-field, --body, --panel-correction and --extra-targets")
    if a.no_slip and (a.gp or a.scale != "uinf"):
        ap.error("--no-slip needs --scale uinf, and it does not work with --gp")
    if (a.mix_cases or a.residual or a.nut_first) and not a.second:
        ap.error("--mix-cases, --residual and --nut-first need --second")
    if a.second_dropout and not a.second:
        ap.error("--second-dropout needs --second")
    if a.mix_cases and (a.norm != "layer" or a.gp or a.no_slip or a.surface or a.panel_correction):
        ap.error("--mix-cases needs --norm layer, and it does not work with --gp, --no-slip, --surface and --panel-correction")
    if a.panel_p and (not a.panel or a.scale != "uinf" or a.gp or a.wind):
        ap.error("--panel-p needs --panel and --scale uinf, and it does not work with --gp and --wind")
    if a.nut_rule and (not a.first_field or a.scale != "uinf" or a.gp):
        ap.error("--nut-rule needs --first-field and --scale uinf, and it does not work with --gp")
    if a.nut_log and (not a.mix_cases or a.scale != "uinf" or a.nut_first or a.wind):
        ap.error("--nut-log needs --mix-cases and --scale uinf, and it does not work with --nut-first and --wind")
    if a.divided_velocity and (a.scale != "uinf" or a.gp or a.no_slip or a.wind):
        ap.error("--divided-velocity needs --scale uinf, and it does not work with --gp, --no-slip and --wind")
    if a.near_nodes and (not a.mix_cases or a.max_distance or not 0 < a.near_nodes < 1):
        ap.error("--near-nodes needs a value from 0 to 1 and --mix-cases, and it does not work with --max-distance")
    if bool(a.max_distance) != bool(a.outer_run):
        ap.error("--max-distance and --outer-run need each other")
    if a.max_distance and (a.scale != "uinf" or a.gp or a.no_slip or a.extra_targets or a.wind or a.panel_correction or a.surface):
        ap.error("--max-distance needs --scale uinf, and it does not work with --gp, --no-slip, --extra-targets, --wind, --panel-correction and --surface")
    if a.no_total_pressure and not a.extra_targets:
        ap.error("--no-total-pressure needs --extra-targets")

    limit = np.float32(a.max_distance * 1e-3) if a.max_distance else np.inf
    t0 = time.time()
    splits = load_splits(a.task)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(a).items() if k not in ("out", "resume")}
    ckpt = torch.load(out / "checkpoint.pt", map_location=dev) if a.resume and (out / "checkpoint.pt").exists() else None
    if ckpt:
        if {"scale": "std", "log_dist": False, "shape": False, "weight_decay": 0.0, "width": 64, "activation": "relu",
            "second": False, "second_weight_decay": 0.0, "direction": False, "fourier": 0.0, "panel": False, "boundary_layer": False, "body": False, "extra_targets": 0.0, "no_total_pressure": False, "neuralfoil": False, "panel_correction": False, "gp": "", "first_field": "", "wind": False, "surface": False, "no_slip": False, "mix_cases": False, "residual": False, "panel_p": False, "nut_first": False, "nut_rule": 0.0, "nut_log": False, "divided_velocity": 0.0, "near_nodes": 0.0, "max_distance": 0.0, "outer_run": "", "second_dropout": 0.0, **ckpt["config"]} != config:  # Old checkpoints do not have these options.
            ap.error(f"the checkpoint has a different configuration: {ckpt['config']}")
    else:
        (out / "config.json").write_text(json.dumps(config, indent=1))
        stats = json.loads((PROCESSED / f"stats_{a.task}.json").read_text())
        if a.scale == "uinf" or a.log_dist or a.shape or a.direction or a.panel or a.wind:
            add_run_stats(stats, splits["train"], a.scale, a.log_dist, a.shape, a.direction, a.panel, a.boundary_layer, a.body, a.neuralfoil, a.gp, a.first_field, a.wind, limit)
        if a.divided_velocity:
            add_divided_stats(stats, splits["train"], a.divided_velocity, limit)
        if a.gp:
            add_gp_stats(stats, splits["train"], a.gp)
        if a.extra_targets:
            add_extra_stats(stats, splits["train"])
        (out / "stats.json").write_text(json.dumps(stats, indent=1))  # The evaluation must use the same statistics.

    st = load_stats(out / "stats.json")
    train = load_normalized(splits["train"], st, dev, a.scale, a.log_dist, a.shape, a.direction, a.panel, a.boundary_layer, a.body, a.neuralfoil, a.gp, a.first_field, a.wind, limit, a.divided_velocity)
    if a.extra_targets:  # The validation loss uses the 4 fields only, so that all runs are comparable.
        train = add_extra_targets(train, splits["train"], st, dev)
    if a.near_nodes:
        near = [[torch.from_numpy(v).to(dev) for v in g] for g in near_surface_nodes([load_case(c)[0] for c in splits["train"]])]
        n_near = round(a.near_nodes * (a.nodes // len(splits["train"])) / 2)  # Nodes of each group and case in one step.
        assert n_near, "--near-nodes is too small for the number of nodes and cases"
    if a.mix_cases:
        train = merge_cases(train)
        if dev == "cuda":
            torch.cuda.empty_cache()  # Release the memory of the single cases before the validation set needs it.
    val = load_normalized(splits["val"], st, dev, a.scale, a.log_dist, a.shape, a.direction, a.panel, a.boundary_layer, a.body, a.neuralfoil, a.gp, a.first_field, a.wind, limit)

    def case_parts(c):
        return load_parts(c) if a.panel_correction else surface_tokens(c, load_case(c)[0], a.wind) if a.surface else None
    parts = {k: [None if (p := case_parts(c)) is None else torch.from_numpy(p).to(dev) for c in splits[k]] for k in ("train", "val")}

    def factors(c):
        x = load_case(c)[0]
        return torch.from_numpy(no_slip_factor(x[x[:, 4] <= limit], a.divided_velocity or 0.1)).to(dev)
    slip = {k: [factors(c) for c in splits[k]] if a.no_slip or a.divided_velocity and k == "val" else None for k in ("train", "val")}
    if a.no_slip or a.divided_velocity:
        field, own = ([torch.from_numpy(st[f"{v}_{kind}"][:2]).to(dev) for v in ("mean", "std")] for kind in ("scaled", "divided" if a.divided_velocity else "scaled"))

    def forward(k, i, x, idx):
        """Return the prediction in the normalization of the loss. The val loss always uses the velocity."""
        pred = model(x[idx], parts[k][i])
        if slip[k] is None:
            return pred
        return torch.cat([(slip[k][i][idx] * (pred[:, :2] * own[1] + own[0]) - field[0]) / field[1], pred[:, 2:]], 1)

    # With --gp, change the normalized correction to the normalization of the fields. The loss in the log is then comparable with the other runs.
    to_field = torch.from_numpy(st["std_scaled"] / st["std_field"]).to(dev) if a.gp else 1.0
    n_train = len(splits["train"])
    weight = st["case_weight"].tolist() if a.gp else [1.0] * n_train

    gen = torch.Generator(dev)

    def random_nodes(n):
        return torch.randperm(n, generator=gen, device=dev)[:a.nodes]

    # The val loss uses a fixed node subset per case, so that the values of the epochs are comparable.
    gen.manual_seed(a.seed)
    val_idx = [random_nodes(len(x)) for x, _, _ in val]
    print(f"loaded {n_train} training cases and {len(val)} validation cases on {dev} in {time.time() - t0:.0f} s", flush=True)

    torch.manual_seed(a.seed)
    model = build_model(vars(a), len(st["mean_in"])).to(dev)
    if a.panel_correction or a.surface:
        model.in_mean.copy_(torch.from_numpy(st["mean_in"]))
        model.in_std.copy_(torch.from_numpy(st["std_in"]))
    if a.panel_p:  # Input = (p - mean_in) / std_in, target = (p - mean_scaled) / std_scaled.
        model.gate_scale.fill_(float(st["std_in"][model.gate] / st["std_scaled"][2]))
        model.gate_shift.fill_(float((st["mean_in"][model.gate] - st["mean_scaled"][2]) / st["std_scaled"][2]))
    if a.nut_rule:  # CD^n for the normalized log10(CD), and mean / standard deviation of nut / U_inf.
        model.rule_power.fill_(float(a.nut_rule * np.log(10) * st["std_in"][model.rule]))
        model.rule_shift.fill_(float(st["mean_scaled"][3] / st["std_scaled"][3]))
    if a.nut_log:  # Replace the normalized nut of the training set by its normalized logarithm.
        model.log_stats[:2] = torch.tensor([st["mean_scaled"][3], st["std_scaled"][3]])
        model.u_stats.copy_(torch.from_numpy(np.stack([st["mean_in"][2:4], st["std_in"][2:4]])))
        log = model.to_log(train[0], train[1][:, 3])
        mean, std = log.double().mean(), log.double().std()
        model.log_stats[2:] = torch.stack([mean, std])
        train[1][:, 3] = (log - mean) / std
        print(f"ln(1 + nut / nu) of the training set: mean {mean:.3f}, standard deviation {std:.3f}", flush=True)
    # Weight decay acts on the weight matrices only, not on the bias and the batch norm parameters.
    named = list(model.named_parameters())
    groups = [{"params": [q for n, q in named if q.ndim > 1 and not n.startswith("second.")], "weight_decay": a.weight_decay},
              {"params": [q for n, q in named if q.ndim <= 1], "weight_decay": 0.0}]
    if a.second:
        groups.append({"params": [q for n, q in named if q.ndim > 1 and n.startswith("second.")], "weight_decay": a.second_weight_decay})
    opt = torch.optim.AdamW(groups, lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * n_train)
    best, first, rows = float("inf"), 1, ["epoch,train_loss,val_loss,lr,epoch_time_s"]
    if ckpt:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        best, first = ckpt["best"], ckpt["epoch"] + 1
        rows = (out / "log.csv").read_text().splitlines()[:first]  # Remove the epochs after the checkpoint.
        print(f"continue at epoch {first}", flush=True)

    with open(out / "log.csv", "w") as f:
        f.write("\n".join(rows) + "\n")
        for ep in range(first, a.epochs + 1):
            t = time.time()
            gen.manual_seed(a.seed * 1_000_000 + ep)  # One seed per epoch: a continued run uses the same nodes as a run without a stop.
            if a.second_dropout:
                torch.manual_seed(a.seed * 1_000_000 + ep)  # A continued run then uses the same dropout.
            model.train()
            total = torch.zeros((), device=dev)
            for i in torch.randperm(n_train, generator=gen, device=dev).tolist():
                opt.zero_grad()
                if a.mix_cases:  # The same number of random nodes from each case. i has no effect.
                    x, y, s, start, size = train
                    r = torch.rand(n_train, a.nodes // n_train, generator=gen, device=dev, dtype=torch.float64)
                    idx = start[:, None] + (r * size[:, None]).long()
                    if a.near_nodes:  # Replace the first nodes of each case.
                        for g, (ids, begin, count) in enumerate(near):
                            part = slice(g * n_near, (g + 1) * n_near)
                            idx[:, part] = ids[begin[:, None] + (r[:, part] * count[:, None]).long()]
                    idx = idx.flatten()
                    pred = model(x[idx], cases=n_train)
                else:
                    x, y, s = train[i]
                    idx = random_nodes(len(x))
                    pred = forward("train", i, x, idx)
                loss = weight[i] * loss_fn(pred[:, :4], y[idx, :4], s[idx], bool(a.divided_velocity))
                (loss + a.extra_targets * extra_loss_fn(pred, y[idx], s[idx], not a.no_total_pressure) if a.extra_targets else loss).backward()
                opt.step()
                sched.step()
                total += weight[i] * loss_fn(pred.detach() * to_field, y[idx] * to_field, s[idx]) if a.gp else loss.detach()
            train_loss = total.item() / n_train

            model.eval()
            with torch.no_grad():
                val_loss = sum(loss_fn(forward("val", k, x, i)[:, :4] * to_field, y[i] * to_field, s[i]).item() for k, ((x, y, s), i) in enumerate(zip(val, val_idx))) / len(val) if val else float("nan")
            dt = time.time() - t
            f.write(f"{ep},{train_loss:.6f},{val_loss:.6f},{sched.get_last_lr()[0]:.2e},{dt:.1f}\n")
            f.flush()
            if val_loss < best:
                best = val_loss
                torch.save(model.state_dict(), out / "best.pt")
            if ep % 10 == 0 or ep == a.epochs:
                tmp = out / "checkpoint.tmp"  # Write a temporary file first: a stop during the write must not destroy the checkpoint.
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "epoch": ep, "best": best, "config": config}, tmp)
                tmp.replace(out / "checkpoint.pt")
            print(f"epoch {ep}/{a.epochs}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  {dt:.1f} s", flush=True)
    torch.save(model.state_dict(), out / "last.pt")
    print(f"done in {(time.time() - t0) / 60:.1f} min, best val loss {best:.4f}")


if __name__ == "__main__":
    main()
