"""Calculate CL, CD and the shape factor H of the boundary layer with NeuralFoil (an approximation of XFOIL) for all cases.

Usage: python src/neuralfoil_cases.py   (needs the packages neuralfoil and aerosandbox, and data/processed/surface/)
Output: results/neuralfoil.csv, and results/neuralfoil_layer.npz with the momentum thickness (m), H and the edge speed / U_inf at 32 positions of the lower and the upper side.
The files are in the repository, so that the training does not need NeuralFoil.
The inputs are only the shape of the surface, the angle of attack and the Reynolds number, not the reference solution.
The transition to turbulent flow is at 5 % of the chord on both sides. With 0 %, the confidence of NeuralFoil is low.
H is the value of the last position of NeuralFoil (near the trailing edge). A high H shows that the flow is near separation.
"""
import aerosandbox as asb
import neuralfoil
import numpy as np

from data import NEURALFOIL, NEURALFOIL_LAYER, NU, PROCESSED, case_params, surface_loop

rows, layers = [], []
for path in sorted((PROCESSED / "surface").glob("*.npz")):
    g, p = np.load(path), case_params(path.stem)
    xy = g["points"][g["to_sub"], :2].astype(float)
    loop = surface_loop(xy, g["lines"])[:-1][::-1]  # AeroSandbox needs: trailing edge, upper side, leading edge, lower side.
    te = int(xy[loop, 0].argmax())
    loop = loop[te:] + loop[:te + 1]
    shape = asb.Airfoil(coordinates=xy[loop]).to_kulfan_airfoil().kulfan_parameters
    r = neuralfoil.get_aero_from_kulfan_parameters(shape, alpha=p["aoa"], Re=p["U"] / NU, xtr_upper=0.05, xtr_lower=0.05)
    v = [float(np.ravel(r[k])[0]) for k in ("CL", "CD", "upper_bl_H_31", "lower_bl_H_31", "analysis_confidence")]
    layer = [[[np.ravel(r[f"{side}_bl_{k}_{i}"])[0] for i in range(32)] for k in ("theta", "H", "ue/vinf")] for side in ("lower", "upper")]
    assert np.isfinite(v).all() and np.isfinite(layer).all(), path.stem
    layers.append(layer)
    rows.append(path.stem + "," + ",".join(f"{q:.6g}" for q in v))
NEURALFOIL.write_text("case,cl,cd,h_upper,h_lower,confidence\n" + "\n".join(rows) + "\n")
np.savez_compressed(NEURALFOIL_LAYER, case=[r.split(",")[0] for r in rows], layer=np.array(layers, np.float32))
print(f"{NEURALFOIL}: {len(rows)} cases")
