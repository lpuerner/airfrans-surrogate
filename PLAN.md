# PLAN: ML surrogate model for CFD (status of the dialog)

## Context
This is a project to learn and to show in a portfolio: an ML surrogate model for CFD.
The user and Claude plan step by step in a dialog.
Limits:
- Laptop with Intel i5-7300U and 16 GB RAM. There is no CUDA GPU. The work uses the CPU only.
- Approximately 33 GB free SSD space, PyTorch 2.7 (CPU), Python 3.10.

## Decisions
1. **Approach:** a surrogate model that predicts the flow field.
   The physics is not important. The potential of the data set is important.
2. **No rasterized data.** The surrogate model must predict on the original CFD mesh.
   A raster (for example 128 × 128 in Thuerey 2018) loses the fine mesh near the wall.
3. **Data set: AirfRANS, start with the task `scarce`.**
   - Paper: https://arxiv.org/abs/2212.07564 (notes: `References/notes/bonnet2022-airfrans.md`)
   - Code: https://github.com/Extrality/AirfRANS
   - Documentation: https://airfrans.readthedocs.io
   - License: ODbL
   - 2D RANS (k-ω SST) around NACA airfoils. The input parameters are the shape, Re (2 to 6 million) and the angle of attack (−5° to 15°).
4. **The user downloads the data set** (`Dataset.zip`).
5. **Split by case (seed 0), `src/make_splits.py`:**
   - training set: 160 cases, validation set: 40 cases. Both come from `scarce_train`, stratified by NACA family, AoA and U∞.
   - test set: 200 cases (`full_test`, official). Use it only for the final result.
6. **Full parameter range.** Do not narrow the shapes, Re or AoA for the first models.
7. **First surrogate model: pointwise MLP** (paper layout, 20,004 parameters), with **layer norm instead of batch norm** (see results).
8. **Training setup:** 32k random nodes per case and step, one case per step, loss = MSE volume + MSE surface,
   AdamW with one-cycle LR (max 1e-3), seed 0. The main run is done at night (up to 10 h).

## Checked facts about AirfRANS
Source: the table of contents of `Dataset.zip`, read with HTTP range requests.
- `Dataset.zip`: 10.0 GB, 15.0 GB after unzip, 1000 cases.
- Each case has one folder with three files:
  - `*_internal.vtu` (approximately 15 MB, volume field)
  - `*_aerofoil.vtp` (surface)
  - `*_freestream.vtp` (far field)
- `Dataset/manifest.json` contains the tasks:
  - `full_train` 800 and `full_test` 200
  - `scarce_train` 200, with `full_test` as the test set
  - `reynolds_train` 504 and `reynolds_test` 496
  - `aoa_train` 804 and `aoa_test` 196
- `scarce_train` and `full_test` together have 400 cases: 4.0 GB zipped, approximately 6 GB after unzip.

## Done
- Data set unzipped in `data/raw/AirfRANS/` (1000 cases).
- One case examined: `analysis/inspect_case.py`, `analysis/plot_case.py` (PNG files and a pyvista window).
  - About 180,000 nodes and quad cells per case. The node count changes from case to case.
  - 29 % of the nodes are closer than 1 mm to the surface. 68 % are closer than 0.1 m.
  - The coordinates are float32 values already (round-off error 0 m). float32 is safe.
  - The `.vtp` normals point into the airfoil. `prepare_data.py` reverses them.
- Preprocessing: `src/prepare_data.py` writes 400 float32 `.npz` files (3.1 GB, 254 s) and `stats.json` (training set only).
- Bias check: `analysis/check_splits.py`, figures in `results/figures/splits/`.
  - U∞, AoA and thickness: no significant difference (Kolmogorov-Smirnov, all p > 0.39). The field distributions agree.
  - NACA 5-digit share: training set 55 %, validation set 57.5 %, test set 44.5 %.
  - The validation set has no case with an AoA from 5° to 6.6°.
- Test runs with 20 epochs (`src/train.py`, `src/evaluate.py`):
  - With batch norm, the val loss increased while the train loss decreased. Cause: one case per batch,
    so the model used the statistics of the case. Eval-mode loss on training cases 3.5 against 0.19 with batch statistics.
  - With layer norm: train loss 0.516, val loss 0.536 after 20 epochs. Both decrease together.
  - Time: 22.6 s per epoch. 1300 epochs ≈ 8.2 h, 1600 epochs ≈ 10 h.

| Field (normalized MSE, all nodes) | MLP, 20 epochs, validation set (40 cases) | Paper MLP, 1600 epochs, test set (200 cases) |
|---|---|---|
| ux | 0.246 | 0.023 |
| uy | 0.205 | 0.018 |
| p | 0.369 | 0.043 |
| νt | 0.206 | 0.062 |
| p on the surface | 1.16 | 0.121 |

## Next steps
1. Main run at night: `python src/train.py --run mlp_main --epochs 1300`, then `python src/evaluate.py --run mlp_main`.
2. Compare the validation result with the paper. Check if layer norm gives the same accuracy as batch norm: unknown.
3. Later: CL and CD from the surface, then more complex models (PointNet, GraphSAGE, Graph U-Net).
4. Use the test set only for the final result of each model.

## Open options for data reduction (not done)
- Crop the domain more, weighted sampling (more nodes near the wall), fewer cases (50 / 100).
