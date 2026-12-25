"""Load a trained run and predict the fields of a case in physical units."""
import json

import numpy as np
import torch

from data import load_gp, load_panel, load_parts, load_stats, model_inputs, no_slip_factor, rotate, surface_tokens, target_scale
from model import build_model


def load_ensemble(run_dir, cfg, last):
    """Return (predict, checkpoint names) of several runs: the mean of the runs with a long training, moved to the safe run where the two are very different.

    The long trainings are more exact in most cases, the safe run (short training) has no very large errors in unusual cases.
    A large difference d shows an unusual case, thus the reference solution is not necessary: prediction = mean - w * d, w = d^2 / (d^2 + limit^2),
    for each node and each field, with the standard normalization.
    run_dir contains stats.json of one of the runs, and config.json with "model": "ensemble", "task", "runs": the names of the long runs and
    "safe": the name of the safe run (all in the parent folder), and "limit": 0.4 (selected on the validation set).
    """
    runs = [load_predictor(run_dir.parent / r, last=last)[:2] for r in [*cfg["runs"], cfg["safe"]]]
    std = load_stats(run_dir / "stats.json")["std_out"]

    def predict(name, x):
        *long, safe = (p(name, x) for p, _ in runs)
        mean = np.mean(long, 0)
        d = (mean - safe) / std
        return mean - d ** 3 / (d ** 2 + cfg["limit"] ** 2) * std
    return predict, " + ".join(c for _, c in runs)


def load_predictor(run_dir, gp_p=False, last=False, slope=""):
    """Return (predict, checkpoint name, config). predict(name, inputs) gives ux, uy, p, nut of all nodes of one case.

    If the run has extra targets, predict(name, inputs, extra=True) gives (the 4 fields, the extra targets of forces.extra_targets).
    gp_p: use p of the Gaussian processes without the correction, only for a run with --gp.
    last: use last.pt (last epoch) in place of best.pt (lowest validation loss).
    slope: slope correction of the velocity at the first nodes above the surface, see Surface.slope_correction. "fit": wall shear stress from the predicted
    velocity, "output": from the predicted wall shear stress, only for a run with extra targets.
    A run with --max-distance predicts only the nodes near the surface. The other nodes come from its outer run, with a smooth change in the outer half of the distance.
    """
    if slope:
        from forces import Surface
        first, checkpoint, cfg = load_predictor(run_dir, gp_p, last)
        if slope == "output" and not cfg.get("extra_targets"):
            raise ValueError("the slope correction with the predicted wall shear stress needs a run with --extra-targets")

        def corrected(name, x, extra=False):
            fields, e = first(name, x, extra=True) if cfg.get("extra_targets") else (first(name, x), None)
            fields = Surface(name).slope_correction(x, fields, e[:, 1:] if slope == "output" else None)
            return (fields, e) if extra else fields
        return corrected, checkpoint, cfg
    cfg = json.loads((run_dir / "config.json").read_text())
    if cfg.get("model") == "mario":
        from mario import load_mario
        return *load_mario(), cfg
    if cfg.get("model") == "ensemble":
        return *load_ensemble(run_dir, cfg, last), cfg
    st = load_stats(run_dir / "stats.json")
    scale = cfg.get("scale", "std")
    mean, std = (st["mean_scaled"], st["std_scaled"]) if scale == "uinf" else (st["mean_out"], st["std_out"])
    if cfg.get("divided_velocity"):
        mean, std = np.append(st["mean_divided"], mean[2:]), np.append(st["std_divided"], std[2:])
    outer = load_predictor(run_dir.parent / cfg["outer_run"], last=last)[0] if cfg.get("outer_run") else None
    checkpoint = "best.pt" if (run_dir / "best.pt").exists() and not last else "last.pt"
    model = build_model(cfg, len(st["mean_in"]))
    model.load_state_dict(torch.load(run_dir / checkpoint, map_location="cpu"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.double().eval().to(dev)  # float32 gives large rounding errors in batch norm if the values of a layer are almost constant.

    def predict(name, x, extra=False):
        x0 = x
        x = model_inputs(x, cfg.get("log_dist", False), cfg.get("shape", False), cfg.get("direction", False),
                         load_panel(name, cfg.get("boundary_layer", False), cfg.get("body", False), cfg.get("neuralfoil", False), cfg.get("gp", ""), cfg.get("first_field", "")) if cfg.get("panel") else None,
                         cfg.get("wind", False))
        parts = load_parts(name) if cfg.get("panel_correction") else surface_tokens(name, x0, cfg.get("wind", False)) if cfg.get("surface") else None
        parts = None if parts is None else torch.from_numpy(parts).to(dev).double()
        with torch.no_grad():
            raw = model(torch.from_numpy((x - st["mean_in"]) / st["std_in"]).to(dev).double(), parts).cpu().numpy()
        fields = raw[:, :4] * std + mean
        if cfg.get("gp"):  # The model predicts the correction of the Gaussian process fields.
            first = load_gp(name, cfg["gp"])
            fields += first
            if gp_p:
                fields[:, 2] = first[:, 2]
        fields = fields * target_scale(name, scale)
        if cfg.get("no_slip"):
            fields[:, :2] *= no_slip_factor(x0)
        if cfg.get("divided_velocity"):
            fields[:, :2] *= no_slip_factor(x0, cfg["divided_velocity"])
        if cfg.get("wind"):  # The model predicts ux, uy in the wind frame.
            fields[:, :2] = rotate(fields[:, :2], x0, back=True)
        if outer:
            w = np.clip(2 - 2 * x0[:, 4:5] / (cfg["max_distance"] * 1e-3), 0, 1)  # 1 up to half of the distance, 0 from the full distance.
            fields = np.where(w > 0, w * fields, 0) + (1 - w) * outer(name, x0)  # Far from the surface, the values of this network have no meaning.
        return (fields, raw[:, 4:] * st["std_extra"] + st["mean_extra"]) if extra else fields
    return predict, checkpoint, cfg
