"""Pack the training set and the validation set of one task in a .tar file for Google Colab.

Usage: python src/pack_data.py [--task scarce]
Output: data/<task>.tar. Extract it in the project folder. The archive does not contain the test set.
"""
import argparse
import tarfile

from data import PROCESSED, TASKS, load_splits

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="scarce", choices=TASKS)
a = ap.parse_args()
s = load_splits(a.task)
out = PROCESSED.parent / f"{a.task}.tar"
with tarfile.open(out, "w") as t:
    for n in ["splits.json"] + [f"{c}.npz" for c in s["train"] + s["val"]] + [f"stats_{a.task}.json"]:  # stats last: it shows a complete extraction.
        t.add(PROCESSED / n, arcname=(PROCESSED / n).as_posix())
print(f"{out}: {len(s['train']) + len(s['val'])} cases, {out.stat().st_size / 1e9:.2f} GB")
