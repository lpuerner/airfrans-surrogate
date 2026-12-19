"""Evaluate a trained run on all nodes of the test set or the validation set: the fields, CD and CL.

Usage: python src/evaluate.py --run mlp_test [--split test] [--gp-p]
The metrics agree with the code of the authors: mean over the cases of the MSE of the normalized fields,
with the volume nodes and the surface nodes apart.
The metrics always use the standard normalization (--scale std), so that all runs are comparable.
The final results come from the test set (the same 200 cases as in the papers).
CAUTION: Use --split val to select a model or an option. If you use the test set for this, its results are too good.
The raw data is necessary only for the plots of the cases. Use --plots 0 on Google Colab.
Output in results/runs/<run>/ (<split> = val or test, with --gp-p: val_gp_p or test_gp_p):
- metrics_<split>.json (with the overfitting rate: validation loss / training loss, median of the last 25 epochs), forces_<split>.{json,csv,png}: the results of all cases together, and CD and CL of each case
- cases_<split>.csv: the error of each case. near_wall_<split>.csv: the mean speed for each distance from the surface
- loss.png, case_<n>_{reference,prediction,error}_airfoil.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv

from data import RAW, TARGETS, case_params, crop_mask, load_case, load_reference_forces, load_splits, load_stats, overfitting_rate
from forces import Surface, save_forces
from predict import load_predictor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from plot_case import VIEWS, plot_fields  # noqa: E402

PAPER_MLP_SCARCE = {"ux": 2.32e-2, "uy": 1.81e-2, "p": 4.25e-2, "nut": 6.20e-2, "p_surface": 1.21e-1}  # Table 20, test set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--plots", type=int, default=2, help="number of cases to plot")
    ap.add_argument("--out", default="results/runs", help="folder of the run folders, for example the Google Drive folder")
    ap.add_argument("--gp-p", action="store_true", help="use p of the Gaussian processes without the correction, only for a run with --gp")
    a = ap.parse_args()
    out = Path(a.out) / a.run

    predict, checkpoint, cfg = load_predictor(out, a.gp_p)
    if a.gp_p and not cfg.get("gp"):
        ap.error("--gp-p needs a run with --gp")
    tag = a.split + ("_gp_p" if a.gp_p else "")
    st = load_stats(out / "stats.json")
    names = load_splits(cfg["task"])[a.split]
    if not names:
        ap.error(f"task {cfg['task']} has no {a.split} set")

    ref = load_reference_forces()
    bins = np.logspace(-6, -1, 21)  # Distance from the surface in m.
    count, speed = np.zeros(20), np.zeros((2, 20))
    vol, surf_err, forces, friction, negative, ranges = [], [], [], [], [], {k: [np.inf, -np.inf, np.inf, -np.inf] for k in TARGETS}
    for n, c in enumerate(names):
        x, y, s = load_case(c)
        pred = predict(c, x)  # Physical units.
        surface = Surface(c)
        if cfg.get("extra_targets"):
            friction.append(surface.friction_drag(predict(c, x, extra=True)[1][:, 1:]))
        pn = (pred - st["mean_out"]) / st["std_out"]
        yn = (y - st["mean_out"]) / st["std_out"]
        vol.append(((pn[~s] - yn[~s]) ** 2).mean(0))
        surf_err.append(((pn[s] - yn[s]) ** 2).mean(0))
        forces.append([*ref[c], *surface.coefficients(pred)])
        negative.append((pred[:, 3] < 0).mean())
        b = np.digitize(x[:, 4], bins) - 1
        q = ~s & (b >= 0) & (b < 20) & (x[:, 0] > 0.02) & (x[:, 0] < 0.98)
        count += np.bincount(b[q], minlength=20)
        for k, f in enumerate((y, pred)):
            speed[k] += np.bincount(b[q], np.linalg.norm(f[q, :2], axis=1) / case_params(c)["U"], minlength=20)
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

    np.savetxt(out / f"cases_{tag}.csv", np.column_stack([names, np.column_stack([vol, surf_err, negative]).round(8)]), fmt="%s", delimiter=",",
               comments="", header="case," + ",".join(TARGETS) + "," + ",".join(f"{k}_surface" for k in TARGETS) + ",share_negative_nut")
    ok = count > 0
    np.savetxt(out / f"near_wall_{tag}.csv", np.column_stack([np.sqrt(bins[1:] * bins[:-1])[ok] * 1e6, (speed[:, ok] / count[ok]).T]), fmt="%.6g",
               delimiter=",", comments="", header="distance_um,reference,prediction")
    vol, surf_err = np.mean(vol, 0), np.mean(surf_err, 0)
    metrics = {"task": cfg["task"], "checkpoint": checkpoint, "split": a.split, "cases": len(names),
               "mse_volume_normalized": dict(zip(TARGETS, vol.round(6).tolist())),
               "mse_surface_normalized": dict(zip(TARGETS, surf_err.round(6).tolist())),
               "ranges_reference_min_max_prediction_min_max": {k: [float(v) for v in r] for k, r in ranges.items()}}
    if cfg["task"] == "scarce":
        metrics["paper_mlp_scarce_test"] = PAPER_MLP_SCARCE
    log = None
    if (out / "log.csv").exists():  # Trained models of other authors have no log.
        log = np.genfromtxt(out / "log.csv", delimiter=",", names=True)
        if np.isfinite(log["val_loss"]).all():  # The tasks reynolds and aoa have no validation set.
            metrics["overfitting_rate"] = round(overfitting_rate(log), 2)
    (out / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))
    save_forces(out, a.split, names, np.array(forces), a.run, cfg["task"], np.array(friction) if friction else None, tag)

    if log is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.semilogy(log["epoch"], log["train_loss"], label="train loss")
    ax.semilogy(log["epoch"], log["val_loss"], label="val loss")
    ax.set(xlabel="epoch", ylabel="loss (normalized MSE)", title=a.run)
    ax.legend()
    fig.savefig(out / "loss.png", dpi=130)


if __name__ == "__main__":
    main()
