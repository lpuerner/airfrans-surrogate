"""Load a trained run and predict the fields of a case in physical units."""
import json

import torch

from data import load_panel, load_stats, model_inputs, target_scale
from model import build_model


def load_predictor(run_dir):
    """Return (predict, checkpoint name, config). predict(name, inputs) gives ux, uy, p, nut of all nodes of one case."""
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

    def predict(name, x):
        x = model_inputs(x, cfg.get("log_dist", False), cfg.get("shape", False), cfg.get("direction", False),
                         load_panel(name, cfg.get("boundary_layer", False)) if cfg.get("panel") else None)
        with torch.no_grad():
            raw = model(torch.from_numpy((x - st["mean_in"]) / st["std_in"]).to(dev).double()).cpu().numpy()
        return (raw * std + mean) * target_scale(name, scale)
    return predict, checkpoint, cfg
