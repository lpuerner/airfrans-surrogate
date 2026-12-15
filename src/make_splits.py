"""Write the training set, the validation set and the test set of each AirfRANS task (seed 0).

The training sets and the test sets are the official sets of the paper:
- scarce: 200 training cases and 200 test cases (full_test).
- reynolds: training with Re 3 to 5 million, test with Re 2 to 3 and 5 to 6 million.
- aoa: training with AoA -2.5 to 12.5 deg, test with AoA -5 to -2.5 and 12.5 to 15 deg.
The paper gives no validation set. For scarce, the validation set has 200 of the 600 cases of full_train
that scarce_train does not use. For reynolds and aoa, no free cases are in the training range (empty validation set).
"""
import json

import numpy as np
from sklearn.model_selection import train_test_split

from data import NU, PROCESSED, RAW, TASKS, case_params

SEED = 0
manifest = json.loads((RAW / "manifest.json").read_text())
splits = {t: {"train": sorted(manifest[f"{t}_train"]), "val": [],
              "test": sorted(manifest["full_test" if t == "scarce" else f"{t}_test"])} for t in TASKS}

rest = sorted(set(manifest["full_train"]) - set(manifest["scarce_train"]))
p = [case_params(c) for c in rest]
# Strata: NACA family x 4 AoA bins x 4 Re bins (32 groups, about 19 cases each).
strata = [f"{q['family']}_{np.digitize(q['aoa'], [0, 5, 10])}_{np.digitize(q['U'] / NU, [3e6, 4e6, 5e6])}" for q in p]
splits["scarce"]["val"] = sorted(train_test_split(rest, test_size=200, random_state=SEED, stratify=strata)[1])

for t, s in splits.items():
    names = s["train"] + s["val"] + s["test"]
    assert len(names) == len(set(names)), f"{t}: the data sets overlap"
    print(t, {k: len(v) for k, v in s.items()})

PROCESSED.mkdir(parents=True, exist_ok=True)
(PROCESSED / "splits.json").write_text(json.dumps(splits, indent=1))
