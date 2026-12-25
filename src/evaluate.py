"""Evaluate a trained run on all nodes of the test set or the validation set: the fields, CD and CL.

Usage: python src/evaluate.py --run mlp_test [--split test] [--gp-p] [--last] [--slope-correction fit | output] [--f1 neuralfoil | shape | physics]
The metrics agree with the code of the authors: mean over the cases of the MSE of the normalized fields,
with the volume nodes and the surface nodes apart.
The metrics always use the standard normalization (--scale std), so that all runs are comparable.
The final results come from the test set (the same 200 cases as in the papers).
CAUTION: Use --split val to select a model or an option. If you use the test set for this, its results are too good.
The raw data is necessary only for the plots of the cases. Use --plots 0 on Google Colab.
--f1 (F1 of IDEAS.md): change the predicted pressure at the surface nodes (Surface.pressure_shift), so that CD and CL move to
a mean of the field values and the values of the Gaussian process of src/correct_forces.py. The weight of the Gaussian process is
lambda = s_field^2 / (s_field^2 + s_gp^2) for each case: s_gp is its standard deviation for the case (ln CD, CL), s_field the RMS error
of the field values (ln CD, CL) of this run on the validation set. Thus an uncertain Gaussian process changes the fields less.
With --extra-targets, F1 takes the friction drag from the predicted wall shear stress. Then the result is cd_direct in forces_<split>_f1_<gp>.json.
--slope-correction: calculate the velocity of the first nodes above the surface again (Surface.slope_correction in src/forces.py), before F1.
Run the evaluation without --f1 with --split val first: it writes forces_val.csv, which gives s_field.
Output in results/runs/<run>/ (<split> = val or test, with --gp-p: val_gp_p or test_gp_p, with --last: + _last, with --slope-correction: + _slope or _slope_output, with --f1: + _f1_<gp>):
- metrics_<split>.json (with the overfitting rate: validation loss / training loss, median of the last 25 epochs), forces_<split>.{json,csv,png}: the results of all cases together, and CD and CL of each case
  metrics_<split>.json also has the field errors and the velocity profiles (R2) of FluidsBench. The profiles need data/processed/profiles/ (src/prepare_surface.py)
- cases_<split>.csv: the error of each case. ..._rel_l2_percent: relative L2 error in % as in the score of FluidsBench: velocity and p at all nodes,
  p at the surface and the wall shear stress (from the velocity) with length weights. wall_shear_equal: equal weights of the surface nodes. near_wall_<split>.csv: the mean speed for each distance from the surface
- loss.png, case_<n>_{reference,prediction,error}_airfoil.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv

from data import RAW, TARGETS, case_params, crop_mask, load_case, load_corrected, load_reference_forces, load_splits, load_stats, overfitting_rate
from forces import FIELD_ERRORS, PROFILE_AT, Surface, profile_r2, save_forces, velocity_profiles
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
    ap.add_argument("--last", action="store_true", help="use last.pt (last epoch) in place of best.pt (lowest validation loss)")
    ap.add_argument("--slope-correction", default="", choices=["fit", "output"],
                    help="slope correction of the velocity near the surface. fit: wall shear stress from the predicted velocity, output: predicted wall shear stress, only for a run with --extra-targets")
    ap.add_argument("--f1", choices=["neuralfoil", "shape", "physics"], help="correct CD and CL with the surface pressure (F1) with this Gaussian process. Use the Gaussian process of the training: neuralfoil (Track A), physics (Track B), shape (old Track B runs)")
    a = ap.parse_args()
    out = Path(a.out) / a.run

    predict, checkpoint, cfg = load_predictor(out, a.gp_p, a.last, a.slope_correction)
    if a.gp_p and not cfg.get("gp"):
        ap.error("--gp-p needs a run with --gp")
    kind = ("_gp_p" if a.gp_p else "") + ("_last" if a.last else "") + {"": "", "fit": "_slope", "output": "_slope_output"}[a.slope_correction]
    tag = a.split + kind + (f"_f1_{a.f1}" if a.f1 else "")
    f1 = []
    if a.f1:
        path = out / f"forces_val{kind}.csv"
        if not path.exists():
            ap.error(f"{path} does not exist. Run the evaluation with --split val (without --f1) first.")
        v = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        source = "cd_friction_direct" if cfg.get("extra_targets") else "cd_friction_pred"
        if source not in v.dtype.names:
            ap.error(f"{path} is from an old version. Run the evaluation with --split val (without --f1) again.")
        cd_r, cd_p = v["cd_pressure_ref"] + v["cd_friction_ref"], v["cd_pressure_pred"] + v[source]
        ok = cd_p > 0
        s_cd, s_cl = np.sqrt(np.mean(np.log(cd_p[ok] / cd_r[ok]) ** 2)), np.sqrt(np.mean((v["cl_pred"] - v["cl_ref"]) ** 2))
        print(f"F1: RMS error of the field values on the validation set: ln CD {s_cd:.4f}, CL {s_cl:.4f}")
    st = load_stats(out / "stats.json")
    names = load_splits(cfg["task"])[a.split]
    if not names:
        ap.error(f"task {cfg['task']} has no {a.split} set")

    ref = load_reference_forces()
    bins = np.logspace(-6, -1, 21)  # Distance from the surface in m.
    count, speed = np.zeros(20), np.zeros((2, 20))
    vol, surf_err, rel, forces, friction, negative, profiles, ranges = [], [], [], [], [], [], [], {k: [np.inf, -np.inf, np.inf, -np.inf] for k in TARGETS}
    for n, c in enumerate(names):
        x, y, s = load_case(c)
        pred = predict(c, x)  # Physical units.
        surface = Surface(c)
        if cfg.get("extra_targets"):
            friction.append(surface.friction_drag(predict(c, x, extra=True)[1][:, 1:]))
        if a.f1:
            cdp, cdf, cl_f = surface.coefficients(pred)
            if friction:
                cdf = friction[-1]
            cl_gp, cd_gp, sd_cl, sd_cd = load_corrected(c, a.f1, std=True)
            lam_cd, lam_cl = s_cd ** 2 / (s_cd ** 2 + sd_cd ** 2), s_cl ** 2 / (s_cl ** 2 + sd_cl ** 2)
            cd_f = cdp + cdf
            # shortcut: a field CD <= 0 has no logarithm, so take the CD of the Gaussian process. No case of the validation sets has one so far.
            cd_t = np.exp(lam_cd * np.log(cd_gp) + (1 - lam_cd) * np.log(cd_f)) if cd_f > 0 else cd_gp
            cl_t = lam_cl * cl_gp + (1 - lam_cl) * cl_f
            nodes, dp = surface.pressure_shift(cd_t - cd_f, cl_t - cl_f)
            pred[nodes, 2] += dp
            check = surface.coefficients(pred)
            assert abs(check[0] + cdf - cd_t) < 1e-6 * cd_t and abs(check[2] - cl_t) < 1e-6, c
            f1.append([lam_cd, lam_cl, np.abs(dp).max() / surface.q])
        pn = (pred - st["mean_out"]) / st["std_out"]
        yn = (y - st["mean_out"]) / st["std_out"]
        vol.append(((pn[~s] - yn[~s]) ** 2).mean(0))
        surf_err.append(((pn[s] - yn[s]) ** 2).mean(0))
        rel.append(surface.fluidsbench_errors(y, pred))
        profiles.append([velocity_profiles(c, f) for f in (y, pred)])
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
            for kind, f in [("reference", y), ("prediction", pred), ("error", pred - y)]:
                plot_fields(xy, quads, dict(zip(TARGETS, f.T)), VIEWS[1], out / f"case_{n}_{kind}_airfoil.png")

    np.savetxt(out / f"cases_{tag}.csv", np.column_stack([names, np.column_stack([vol, surf_err, negative, rel]).round(8)]), fmt="%s", delimiter=",",
               comments="", header="case," + ",".join(TARGETS) + "," + ",".join(f"{k}_surface" for k in TARGETS) + ",share_negative_nut," + ",".join(FIELD_ERRORS))
    ok = count > 0
    np.savetxt(out / f"near_wall_{tag}.csv", np.column_stack([np.sqrt(bins[1:] * bins[:-1])[ok] * 1e6, (speed[:, ok] / count[ok]).T]), fmt="%.6g",
               delimiter=",", comments="", header="distance_um,reference,prediction")
    vol, surf_err = np.mean(vol, 0), np.mean(surf_err, 0)
    metrics = {"task": cfg["task"], "checkpoint": checkpoint, "split": a.split, "cases": len(names),
               "mse_volume_normalized": dict(zip(TARGETS, vol.round(6).tolist())),
               "mse_surface_normalized": dict(zip(TARGETS, surf_err.round(6).tolist())),
               **{k: {"mean": round(float(np.mean(v)), 3), "median": round(float(np.median(v)), 3)}
                  for k, v in zip(FIELD_ERRORS, np.transpose(rel))},
               "ranges_reference_min_max_prediction_min_max": {k: [float(v) for v in r] for k, r in ranges.items()}}
    if any(r is None for r, _ in profiles):
        print("No R2 of the velocity profiles: data/processed/profiles/ is not complete. Run: python src/prepare_surface.py")
    else:
        r2 = profile_r2(*np.swapaxes(profiles, 0, 1))
        metrics["velocity_profile_r2"] = {"mean": round(float(np.clip(r2, 0, 1).mean()), 5), **{f"{k}_x{at:.2f}": round(float(v), 5) for at, row in zip(PROFILE_AT, r2) for k, v in zip(("ux", "uy"), row)}}
    if cfg["task"] == "scarce":
        metrics["paper_mlp_scarce_test"] = PAPER_MLP_SCARCE
    if a.f1:
        f1 = np.array(f1)
        metrics["f1"] = {"gaussian_process": a.f1, "rms_field_error_val_ln_cd": float(s_cd), "rms_field_error_val_cl": float(s_cl),
                         "lambda_cd_mean_min": [float(f1[:, 0].mean()), float(f1[:, 0].min())],
                         "lambda_cl_mean_min": [float(f1[:, 1].mean()), float(f1[:, 1].min())],
                         "largest_cp_change_median_max": [float(np.median(f1[:, 2])), float(f1[:, 2].max())]}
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
