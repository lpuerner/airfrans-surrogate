"""Train the pointwise MLP on the training set. Log the train loss and the val loss for each epoch.

Usage: python src/train.py --run mlp_test --epochs 20 [--task scarce] [--norm batch] [--width 64] [--activation relu] [--scale std] [--log-dist] [--direction] [--panel] [--boundary-layer] [--fourier 0] [--shape] [--second] [--weight-decay 0] [--second-weight-decay 0] [--nodes 32000] [--seed 0] [--out results/runs] [--resume]
The script uses the GPU if there is one.
Output: <out>/<run>/ with config.json, stats.json, log.csv, best.pt (lowest val loss), last.pt,
and checkpoint.pt (to continue a run).
The tasks reynolds and aoa have no validation set. Then the val loss is nan and the script does not write best.pt.
CAUTION: The losses of runs with a different --scale are not comparable. Compare the metrics of evaluate.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import PROCESSED, TASKS, load_case, load_panel, load_splits, load_stats, model_inputs, target_scale
from model import ACTIVATIONS, build_model


def add_run_stats(stats, names, scale, log_dist, shape, direction, panel, layer):
    """Add the mean and the standard deviation of the scaled targets and of the optional inputs, from the training set."""
    first = 5 if direction else 7  # The direction replaces the inputs 5 and 6 (nx, ny).
    n, s1, s2 = 0, 0.0, 0.0
    for c in names:
        x, y, _ = load_case(c)
        a = np.column_stack([y / target_scale(c, scale), model_inputs(x, log_dist, shape, direction, load_panel(c, layer) if panel else None)[:, first:]]).astype(np.float64)
        n, s1, s2 = n + len(a), s1 + a.sum(0), s2 + (a ** 2).sum(0)
    mean = s1 / n
    std = np.sqrt(s2 / n - mean ** 2)
    stats["mean_scaled"], stats["std_scaled"] = mean[:4].tolist(), std[:4].tolist()
    stats["mean_in"][first:] = mean[4:].tolist()
    stats["std_in"][first:] = std[4:].tolist()


def load_normalized(names, st, dev, scale, log_dist, shape, direction, panel, layer):
    """Load the cases and normalize them with the statistics of the training set."""
    mean, std = (st["mean_scaled"], st["std_scaled"]) if scale == "uinf" else (st["mean_out"], st["std_out"])
    out = []
    for c in names:
        x, y, s = load_case(c)
        x = (model_inputs(x, log_dist, shape, direction, load_panel(c, layer) if panel else None) - st["mean_in"]) / st["std_in"]
        y = (y / target_scale(c, scale) - mean) / std
        out.append(tuple(torch.from_numpy(v).to(dev) for v in (x.astype(np.float32), y.astype(np.float32), s)))
    return out


def loss_fn(pred, y, surf):
    """MSE on the volume nodes + MSE on the surface nodes (lambda = 1, as in the paper)."""
    loss = F.mse_loss(pred[~surf], y[~surf])
    if surf.any():
        loss = loss + F.mse_loss(pred[surf], y[surf])
    return loss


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
    ap.add_argument("--fourier", type=float, default=0.0,
                    help="add 64 random Fourier features of the inputs, value: standard deviation of the frequencies (0: no Fourier features)")
    ap.add_argument("--shape", action="store_true", help="add the camber at 5 positions and the maximum thickness of the airfoil as inputs")
    ap.add_argument("--second", action="store_true",
                    help="a small second network reads U_inf and the shape inputs, and scales and shifts each hidden neuron of the main network")
    ap.add_argument("--second-weight-decay", type=float, default=0.0, help="AdamW weight decay for the second network only")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay (0: same as Adam, as in the paper)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--nodes", type=int, default=32000, help="random nodes per case and step")
    ap.add_argument("--lr", type=float, default=1e-3, help="maximum learning rate of the one-cycle schedule")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/runs", help="folder for the run folders, for example a Google Drive folder")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint.pt if it exists (saved every 10 epochs)")
    a = ap.parse_args()
    if a.boundary_layer and not a.panel:
        ap.error("--boundary-layer needs --panel")

    t0 = time.time()
    splits = load_splits(a.task)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(a).items() if k not in ("out", "resume")}
    ckpt = torch.load(out / "checkpoint.pt", map_location=dev) if a.resume and (out / "checkpoint.pt").exists() else None
    if ckpt:
        if {"scale": "std", "log_dist": False, "shape": False, "weight_decay": 0.0, "width": 64, "activation": "relu",
            "second": False, "second_weight_decay": 0.0, "direction": False, "fourier": 0.0, "panel": False, "boundary_layer": False, **ckpt["config"]} != config:  # Old checkpoints do not have these options.
            ap.error(f"the checkpoint has a different configuration: {ckpt['config']}")
    else:
        (out / "config.json").write_text(json.dumps(config, indent=1))
        stats = json.loads((PROCESSED / f"stats_{a.task}.json").read_text())
        if a.scale == "uinf" or a.log_dist or a.shape or a.direction or a.panel:
            add_run_stats(stats, splits["train"], a.scale, a.log_dist, a.shape, a.direction, a.panel, a.boundary_layer)
        (out / "stats.json").write_text(json.dumps(stats, indent=1))  # The evaluation must use the same statistics.

    st = load_stats(out / "stats.json")
    train = load_normalized(splits["train"], st, dev, a.scale, a.log_dist, a.shape, a.direction, a.panel, a.boundary_layer)
    val = load_normalized(splits["val"], st, dev, a.scale, a.log_dist, a.shape, a.direction, a.panel, a.boundary_layer)

    gen = torch.Generator(dev)

    def random_nodes(n):
        return torch.randperm(n, generator=gen, device=dev)[:a.nodes]

    # The val loss uses a fixed node subset per case, so that the values of the epochs are comparable.
    gen.manual_seed(a.seed)
    val_idx = [random_nodes(len(x)) for x, _, _ in val]
    print(f"loaded {len(train)} training cases and {len(val)} validation cases on {dev} in {time.time() - t0:.0f} s", flush=True)

    torch.manual_seed(a.seed)
    model = build_model(vars(a), len(st["mean_in"])).to(dev)
    # Weight decay acts on the weight matrices only, not on the bias and the batch norm parameters.
    named = list(model.named_parameters())
    groups = [{"params": [q for n, q in named if q.ndim > 1 and not n.startswith("second.")], "weight_decay": a.weight_decay},
              {"params": [q for n, q in named if q.ndim <= 1], "weight_decay": 0.0}]
    if a.second:
        groups.append({"params": [q for n, q in named if q.ndim > 1 and n.startswith("second.")], "weight_decay": a.second_weight_decay})
    opt = torch.optim.AdamW(groups, lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(train))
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
            model.train()
            total = torch.zeros((), device=dev)
            for i in torch.randperm(len(train), generator=gen, device=dev).tolist():
                x, y, s = train[i]
                idx = random_nodes(len(x))
                opt.zero_grad()
                loss = loss_fn(model(x[idx]), y[idx], s[idx])
                loss.backward()
                opt.step()
                sched.step()
                total += loss.detach()
            train_loss = total.item() / len(train)

            model.eval()
            with torch.no_grad():
                val_loss = sum(loss_fn(model(x[i]), y[i], s[i]).item() for (x, y, s), i in zip(val, val_idx)) / len(val) if val else float("nan")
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
