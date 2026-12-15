"""Evaluate a trained run on all nodes of the validation set or the test set.

Usage: python src/evaluate.py --run mlp_test [--split val]
The metrics agree with the code of the authors: mean over the cases of the MSE of the normalized fields,
with the volume nodes and the surface nodes apart.
The metrics always use the standard normalization (--scale std), so that all runs are comparable.
CAUTION: Use --split test only for the final result. Do not use the test set to select a model.
Output in results/runs/<run>/: metrics_<split>.json, loss.png, case_<n>_{reference,prediction,error}_airfoil.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv
import torch

from data import RAW, TARGETS, crop_mask, load_case, load_splits, load_stats, target_scale
from model import PointwiseMLP

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from plot_case import VIEWS, plot_fields  # noqa: E402

PAPER_MLP_SCARCE = {"ux": 2.32e-2, "uy": 1.81e-2, "p": 4.25e-2, "nut": 6.20e-2, "p_surface": 1.21e-1}  # Table 20, test set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--plots", type=int, default=2, help="number of cases to plot")
    ap.add_argument("--out", default="results/runs", help="folder of the run folders, for example the Google Drive folder")
    a = ap.parse_args()
    out = Path(a.out) / a.run

    cfg = json.loads((out / "config.json").read_text())
    st = load_stats(out / "stats.json")
    scale = cfg.get("scale", "std")
    mean, std = (st["mean_scaled"], st["std_scaled"]) if scale == "uinf" else (st["mean_out"], st["std_out"])
    model = PointwiseMLP(norm=cfg["norm"])
    checkpoint = "best.pt" if (out / "best.pt").exists() else "last.pt"
    model.load_state_dict(torch.load(out / checkpoint, map_location="cpu"))
    model.eval()
    names = load_splits(cfg["task"])[a.split]
    if not names:
        ap.error(f"task {cfg['task']} has no {a.split} set")

    vol, surf_err, ranges = [], [], {k: [np.inf, -np.inf, np.inf, -np.inf] for k in TARGETS}
    for n, c in enumerate(names):
        x, y, s = load_case(c)
        with torch.no_grad():
            raw = model(torch.from_numpy((x - st["mean_in"]) / st["std_in"])).numpy()
        pred = (raw * std + mean) * target_scale(c, scale)  # Physical units.
        pn = (pred - st["mean_out"]) / st["std_out"]
        yn = (y - st["mean_out"]) / st["std_out"]
        vol.append(((pn[~s] - yn[~s]) ** 2).mean(0))
        surf_err.append(((pn[s] - yn[s]) ** 2).mean(0))
        for j, k in enumerate(TARGETS):  # Value ranges of the reference solution and the prediction.
            r = ranges[k]
            r[:] = [min(r[0], y[:, j].min()), max(r[1], y[:, j].max()), min(r[2], pred[:, j].min()), max(r[3], pred[:, j].max())]
        if n < a.plots:
            m = pv.read(RAW / c / f"{c}_internal.vtu")
            xy, quads = np.asarray(m.points[:, :2]), m.cells_dict[pv.CellType.QUAD]
            keep = crop_mask(xy)  # Use the same crop as prepare_data.py and correct the node numbers of the cells.
            xy, quads = xy[keep], (np.cumsum(keep) - 1)[quads[keep[quads].all(1)]]
            for tag, f in [("reference", y), ("prediction", pred), ("error", pred - y)]:
                plot_fields(xy, quads, dict(zip(TARGETS, f.T)), VIEWS[1], out / f"case_{n}_{tag}_airfoil.png")

    vol, surf_err = np.mean(vol, 0), np.mean(surf_err, 0)
    metrics = {"task": cfg["task"], "checkpoint": checkpoint, "split": a.split, "cases": len(names),
               "mse_volume_normalized": dict(zip(TARGETS, vol.round(6).tolist())),
               "mse_surface_normalized": dict(zip(TARGETS, surf_err.round(6).tolist())),
               "ranges_reference_min_max_prediction_min_max": {k: [float(v) for v in r] for k, r in ranges.items()}}
    if cfg["task"] == "scarce":
        metrics["paper_mlp_scarce_test"] = PAPER_MLP_SCARCE
    (out / f"metrics_{a.split}.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))

    log = np.genfromtxt(out / "log.csv", delimiter=",", names=True)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.semilogy(log["epoch"], log["train_loss"], label="train loss")
    ax.semilogy(log["epoch"], log["val_loss"], label="val loss")
    ax.set(xlabel="epoch", ylabel="loss (normalized MSE)", title=a.run)
    ax.legend()
    fig.savefig(out / "loss.png", dpi=130)


if __name__ == "__main__":
    main()
