"""Pack the data sets of one task in .tar files for Google Colab.

Usage: python src/pack_data.py [--task scarce] [--eval | --mario]
Output: data/<task>.tar (training set and validation set for src/train.py), or with --eval data/<task>_eval.tar for src/evaluate.py:
the fields of the test set, and for all cases the surface geometry, CD and CL of the reference solution.
With --mario data/mario.tar: the MARIO model files, the saved shape codes, and the complete mesh of each test case for src/mario.py (needs the raw data).
Extract the files in the project folder.
"""
import argparse
import io
import tarfile

import numpy as np

from data import PROCESSED, TASKS, load_splits

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="scarce", choices=TASKS)
mode = ap.add_mutually_exclusive_group()
mode.add_argument("--eval", action="store_true")
mode.add_argument("--mario", action="store_true")
a = ap.parse_args()
s = load_splits(a.task)
names = s["test"] if a.mario else s["train"] + s["val"] + (s["test"] if a.eval else [])
out = PROCESSED.parent / ("mario.tar" if a.mario else f"{a.task}{'_eval' * a.eval}.tar")
with tarfile.open(out, "w") as t:
    if a.mario:
        from mario import FOLDER, full_mesh
        root = "data/external/mario"
        for c in names:
            buffer = io.BytesIO()
            np.save(buffer, full_mesh(c).astype(np.float32))
            info = tarfile.TarInfo(f"{root}/mesh/{c}.npy")
            info.size = buffer.tell()
            buffer.seek(0)
            t.addfile(info, buffer)
        files = [*FOLDER.glob("codes/*.npy"), *(FOLDER / n for n in ("LICENSE", "COMMIT", "models.py", "conditioning.py", "best_inr.pt", "model.pt"))]
        for f in files:  # model.pt last: it shows a complete extraction.
            t.add(f, arcname=f"{root}/{f.relative_to(FOLDER).as_posix()}")
    elif a.eval:
        for c in names:
            f = PROCESSED / "surface" / f"{c}.npz"
            t.add(f, arcname=f.as_posix())
        for c in s["test"]:
            t.add(PROCESSED / f"{c}.npz", arcname=(PROCESSED / f"{c}.npz").as_posix())
        rows = (PROCESSED / "forces_ref.csv").read_text().splitlines()
        text = "\n".join(rows[:1] + [q for q in rows[1:] if q.split(",")[0] in set(names)]).encode()
        info = tarfile.TarInfo((PROCESSED / "forces_ref.csv").as_posix())  # Last: it shows a complete extraction.
        info.size = len(text)
        t.addfile(info, io.BytesIO(text))
    else:
        for n in ["splits.json"] + [f"{c}.npz" for c in names] + [f"stats_{a.task}.json"]:  # stats last: it shows a complete extraction.
            t.add(PROCESSED / n, arcname=(PROCESSED / n).as_posix())
print(f"{out}: {len(names)} cases, {out.stat().st_size / 1e6:.0f} MB")
