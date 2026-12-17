"""Calculate CD and CL of the reference solution one time for each processed case and save the values.

Usage: python src/reference_forces.py   (run src/prepare_surface.py first)
Output: data/processed/forces_ref.csv. Load the values with data.load_reference_forces().
"""
import numpy as np

from data import PROCESSED, load_case
from forces import Surface


def main():
    names = sorted(f.stem for f in PROCESSED.glob("airFoil2D*.npz"))
    rows = []
    for i, c in enumerate(names, 1):
        rows.append(Surface(c).coefficients(load_case(c)[1]))
        if i % 100 == 0:
            print(f"{i} of {len(names)} cases", flush=True)
    assert names and np.isfinite(rows).all()
    with open(PROCESSED / "forces_ref.csv", "w", encoding="utf-8") as f:
        f.write("case,cd_pressure,cd_friction,cl\n")
        f.writelines(f"{c},{','.join(f'{v:.9g}' for v in r)}\n" for c, r in zip(names, rows))


if __name__ == "__main__":
    main()
