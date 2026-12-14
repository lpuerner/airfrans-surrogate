"""Make the training set and the validation set from scarce_train (stratified, seed 0).

The test set is the official full_test. Do not use it for model selection.
"""
import json

import numpy as np
from sklearn.model_selection import train_test_split

from data import PROCESSED, RAW, case_params

SEED = 0
manifest = json.loads((RAW / "manifest.json").read_text())
cases = sorted(manifest["scarce_train"])
p = [case_params(c) for c in cases]
# Strata: NACA family x 3 AoA bins x 2 U bins (12 groups, about 17 cases each).
strata = [f"{q['family']}_{np.digitize(q['aoa'], [0, 7.5])}_{int(q['U'] > 62)}" for q in p]
train, val = train_test_split(cases, test_size=40, random_state=SEED, stratify=strata)
splits = {"train": sorted(train), "val": sorted(val), "test": sorted(manifest["full_test"])}
assert not set(splits["train"]) & set(splits["val"])
assert not (set(splits["train"]) | set(splits["val"])) & set(splits["test"])

PROCESSED.mkdir(parents=True, exist_ok=True)
(PROCESSED / "splits.json").write_text(json.dumps(splits, indent=1))
print({k: len(v) for k, v in splits.items()})
