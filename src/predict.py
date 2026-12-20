"""Load a trained run and predict the fields of a case in physical units."""
import json

import torch

from data import load_gp, load_panel, load_parts, load_stats, model_inputs, target_scale
from model import build_model


def load_predictor(run_dir, gp_p=False):
    """Return (predict, checkpoint name, config). predict(name, inputs) gives ux, uy, p, nut of all nodes of one case.

    If the run has extra targets, predict(name, inputs, extra=True) gives (the 4 fields, the extra targets of forces.extra_targets).
    gp_p: use p of the Gaussian processes without the correction, only for a run with --gp.
    """
    cfg = json.loads((run_dir / "config.json").read_text())
    if cfg.get("model") == "mario":
        from mario import load_mario
        return *load_mario(), cfg
    st = load_stats(run_dir / "stats.json")
    scale = cfg.get("scale", "std")
    mean, std = (st["mean_scaled"], st["std_scaled"]) if scale == "uinf" else (st["mean_out"], st["std_out"])
    checkpoint = "best.pt" if (run_dir / "best.pt").exists() else "last.pt"
    model = build_model(cfg, len(st["mean_in"]))
    model.load_state_dict(torch.load(run_dir / checkpoint, map_location="cpu"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.double().eval().to(dev)  # float32 gives large rounding errors in batch norm if the values of a layer are almost constant.

    def predict(name, x, extra=False):
        x = model_inputs(x, cfg.get("log_dist", False), cfg.get("shape", False), cfg.get("direction", False),
                         load_panel(name, cfg.get("boundary_layer", False), cfg.get("body", False), cfg.get("neuralfoil", False), cfg.get("gp", ""), cfg.get("first_field", "")) if cfg.get("panel") else None)
        parts = torch.from_numpy(load_parts(name)).to(dev).double() if cfg.get("panel_correction") else None
        with torch.no_grad():
            raw = model(torch.from_numpy((x - st["mean_in"]) / st["std_in"]).to(dev).double(), parts).cpu().numpy()
        fields = raw[:, :4] * std + mean
        if cfg.get("gp"):  # The model predicts the correction of the Gaussian process fields.
            first = load_gp(name, cfg["gp"])
            fields += first
            if gp_p:
                fields[:, 2] = first[:, 2]
        fields = fields * target_scale(name, scale)
        return (fields, raw[:, 4:] * st["std_extra"] + st["mean_extra"]) if extra else fields
    return predict, checkpoint, cfg
