"""Show the contents of one AirfRANS case (mesh, fields, value ranges)."""
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

case_dir = Path(sys.argv[1])
name = case_dir.name
print("case:", name)
for suffix in ("internal.vtu", "aerofoil.vtp", "freestream.vtp"):
    f = case_dir / f"{name}_{suffix}"
    m = pv.read(f)
    print(f"\n== {suffix}  ({f.stat().st_size / 1e6:.1f} MB)")
    print(f"nodes: {m.n_points}  cells: {m.n_cells}  cell types: {np.unique(m.celltypes) if hasattr(m, 'celltypes') else 'polydata'}")
    print("bounds (xmin xmax ymin ymax zmin zmax):", np.round(m.bounds, 4))
    for k in m.point_data:
        v = m.point_data[k]
        print(f"point field {k:18s} shape {str(v.shape):12s} {v.dtype}  min {np.round(v.min(axis=0), 5)}  max {np.round(v.max(axis=0), 5)}")
    print("cell fields:", list(m.cell_data))
