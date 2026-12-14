"""Train the pointwise MLP on the training set. Log the train loss and the val loss for each epoch.

Usage: python src/train.py --run mlp_test --epochs 20 [--nodes 32000] [--seed 0]
Output: results/runs/<run>/ with config.json, log.csv, best.pt (lowest val loss), last.pt.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import PROCESSED, load_case, load_splits
from model import PointwiseMLP


def load_normalized(names, st):
    """Load the cases and normalize them with the statistics of the training set."""
    out = []
    for c in names:
        x, y, s = load_case(c)
        x = (x - st["mean_in"]) / st["std_in"]
        y = (y - st["mean_out"]) / st["std_out"]
        out.append((torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(s)))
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
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--nodes", type=int, default=32000, help="random nodes per case and step")
    ap.add_argument("--lr", type=float, default=1e-3, help="maximum learning rate of the one-cycle schedule")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path("results/runs") / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))

    st = {k: np.array(v, np.float32) for k, v in json.loads((PROCESSED / "stats.json").read_text()).items() if k != "nodes"}
    splits = load_splits()
    t0 = time.time()
    train = load_normalized(splits["train"], st)
    val = load_normalized(splits["val"], st)
    # The val loss uses a fixed node subset per case, so that the values of the epochs are comparable.
    val_idx = [torch.from_numpy(rng.choice(len(x), min(a.nodes, len(x)), replace=False)) for x, _, _ in val]
    print(f"loaded {len(train)} training cases and {len(val)} validation cases in {time.time() - t0:.0f} s", flush=True)

    model = PointwiseMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(train))
    best = float("inf")
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "val_loss", "lr", "epoch_time_s"])
        for ep in range(1, a.epochs + 1):
            t = time.time()
            model.train()
            total = 0.0
            for i in rng.permutation(len(train)):
                x, y, s = train[i]
                idx = torch.from_numpy(rng.choice(len(x), min(a.nodes, len(x)), replace=False))
                opt.zero_grad()
                loss = loss_fn(model(x[idx]), y[idx], s[idx])
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item()
            train_loss = total / len(train)

            model.eval()
            with torch.no_grad():
                val_loss = sum(loss_fn(model(x[i]), y[i], s[i]).item() for (x, y, s), i in zip(val, val_idx)) / len(val)
            dt = time.time() - t
            log.writerow([ep, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{sched.get_last_lr()[0]:.2e}", f"{dt:.1f}"])
            f.flush()
            if val_loss < best:
                best = val_loss
                torch.save(model.state_dict(), out / "best.pt")
            print(f"epoch {ep}/{a.epochs}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  {dt:.1f} s", flush=True)
    torch.save(model.state_dict(), out / "last.pt")
    print(f"done in {(time.time() - t0) / 60:.1f} min, best val loss {best:.4f}")


if __name__ == "__main__":
    main()
