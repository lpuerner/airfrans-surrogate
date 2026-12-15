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
5. **Data sets (`src/make_splits.py`, seed 0):** the training sets and the test sets are the official sets of the paper.
   - `scarce`: 200 training, 200 validation and 200 test cases. The validation set comes from the 600 cases of `full_train` that `scarce_train` does not use.
   - `reynolds`: training with Re 3 to 5 million (504 cases), test with Re 2 to 3 and 5 to 6 million (496 cases). No validation set.
   - `aoa`: training with AoA −2.5° to 12.5° (804 cases), test with AoA −5° to −2.5° and 12.5° to 15° (196 cases). No validation set.
   - Use the test sets only for the final result.
6. **Full parameter range.** Do not narrow the shapes, Re or AoA for the first models.
7. **First surrogate model: pointwise MLP**, same layout as the public code of the authors (19,988 parameters).
   Batch norm uses the statistics of the case (`track_running_stats=False`), also in the evaluation.
8. **Training setup:** 32k random nodes per case and step, one case per step, loss = MSE volume + MSE surface,
   Adam with one-cycle LR (max 1e-3), seed 0.
9. **Crop:** [−2, 4] × [−1.5, 1.5] m. The raw files have this crop already (whole cells). The exact box removes about 0.8 % of the nodes.
10. **Long training runs on Google Colab** (`notebooks/colab_train.ipynb`). The code comes from GitHub, the data and the run folders are in Google Drive.
    The analysis runs on the PC.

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

The results above use the old split (160 training and 40 validation cases).

- Night run `mlp_main` (old split, layer norm, 1300 epochs, 504 min): best val loss 0.396 at epoch 908. After about epoch 1080, the val loss increased to about 1.0.
  Validation set (40 cases), normalized MSE: ux 0.157, uy 0.146, p 0.294, νt 0.141, p on the surface 0.882. A few cases with a high AoA make most of the error.
- New processed data: 1000 cases, 7.5 GB. Re and AoA of the `scarce` sets are even (KS test against a uniform distribution, all p > 0.26).
- Normalization experiment: 20 epochs, seed 0, `scarce` validation set (200 cases), all nodes, normalized MSE in the standard scale.
  "U∞ scale" = divide u and νt by U∞ and p by U∞², then normalize with mean and standard deviation. Use `train.py --scale uinf`.

| Norm layer | Targets | ux | uy | p | νt | p on the surface |
|---|---|---|---|---|---|---|
| layer | standard | 0.308 | 0.243 | 0.694 | 0.337 | 2.10 |
| batch | standard (paper) | 0.297 | 0.225 | 0.586 | 0.364 | 1.33 |
| layer | U∞ scale | 0.302 | 0.236 | 0.643 | 0.319 | 1.79 |
| batch | U∞ scale | 0.234 | 0.221 | 0.314 | 0.313 | 0.56 |

  These values are for seed 0. Batch norm with the standard scale and seed 1 gives 0.445 for p and 1.03 for p on the surface (validation set).
  Thus the variation between seeds is large for p.
- Colab test `mlp_bn_test20` (batch norm, standard scale, 20 epochs, seed 0): 2.1 s per epoch on the GPU, 36 s on the PC.
  Validation set (200 cases): ux 0.293, uy 0.226, p 0.547, νt 0.358, p on the surface 1.44. This agrees with the PC.

## Next steps
1. Long runs on Colab, 1600 epochs each (about 1 h per run): `mlp_bn_std_1600` (setup of the paper) and `mlp_bn_uinf_1600` (U∞ scale).
2. Compare both runs on the validation set. Select the model with the validation set only.
3. Calculate the final metrics on the test set one time. Only these values are directly comparable with the paper.
4. Tasks `reynolds` and `aoa`.
5. Later: CL and CD from the surface, then more complex models (PointNet, GraphSAGE, Graph U-Net).
6. Use the test set only for the final result of each model.

## Open options for data reduction (not done)
- Crop the domain more, weighted sampling (more nodes near the wall), fewer cases (50 / 100).
