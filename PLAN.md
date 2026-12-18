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

  These values are for seed 0. Seed 1 with batch norm (validation set, 200 cases):
  - standard scale: ux 0.306, uy 0.229, p 0.445, νt 0.367, p on the surface 1.03
  - U∞ scale: ux 0.219, uy 0.182, p 0.248, νt 0.331, p on the surface 0.504

  The U∞ scale is better for all fields with both seeds. The variation between seeds is large for p.
- Colab test `mlp_bn_test20` (batch norm, standard scale, 20 epochs, seed 0): 2.1 s per epoch on the GPU, 36 s on the PC.
  Validation set (200 cases): ux 0.293, uy 0.226, p 0.547, νt 0.358, p on the surface 1.44. This agrees with the PC.

- Long runs on Colab (batch norm, 1600 epochs, seed 0, 0.95 h each), compared with `analysis/compare_runs.py`.
  Figures: `results/figures/compare/mlp_bn_std_1600__mlp_bn_uinf_1600/`.

| Normalized MSE, all nodes | `mlp_bn_std_1600`, validation set (200 cases) | `mlp_bn_uinf_1600`, validation set (200 cases) | Paper MLP, test set (200 cases, mean of 5 runs) |
|---|---|---|---|
| ux | 0.027 | 0.011 | 0.023 |
| uy | 0.021 | 0.008 | 0.018 |
| p | 0.055 | 0.017 | 0.043 |
| νt | 0.065 | 0.044 | 0.062 |
| p on the surface | 0.139 | 0.050 | 0.121 |

  - The standard scale almost gives the errors of the paper. The U∞ scale is better in 194 of 200 validation cases.
  - The 10 worst validation cases make about 62 % of the error of both runs. They have a high AoA or a thin airfoil, and most have a high U∞.
  - The U∞ scale predicts a negative νt at 37 % of the nodes (standard scale: 20 %). This is not physical. The values are small (median 0.7 ν, the maximum νt of the reference solution is about 1000 ν).
    They are almost all at nodes where the reference νt is less than ν. To set them to 0 changes the MSE of νt by only 0.1 %.
- Values of the paper: we compare with Table 20 and Table 21 (task `scarce`, 200 training cases, loss = volume + surface).
  Table 2 and Table 3 are for the task `full` (800 training cases, plain MSE). Do not use them for `scarce`.
- Loss check: the surface mask is correct in all 400 training and validation cases, and `loss_fn` agrees with a manual calculation.
  One step has about 181 surface nodes of 32,000 (0.57 %).
- Drag and lift (`src/forces.py`, plots `results/runs/<run>/forces_val.png`). Check with the momentum balance on a box (14 cases):
  CL agrees within 0.05 %, CD within 1 to 3 %.

| Forces | `mlp_bn_std_1600`, validation set (200 cases) | `mlp_bn_uinf_1600`, validation set (200 cases) | Paper MLP, test set |
|---|---|---|---|
| CL mean relative error | 0.27 | 0.11 | 0.20 |
| CL Spearman | 0.987 | 0.996 | 0.993 |
| CD mean relative error | 7.9 | 4.0 | 4.5 |
| CD Spearman | 0.01 | 0.42 | 0.25 |

  - CL is good. CD is not usable: the prediction is about 5 times (U∞ scale) or 9 times (standard scale) too high.
  - Cause: the first nodes are about 2 µm from the surface. The mean speed there is 1.7 m/s in the reference solution, but 6.5 m/s (U∞ scale)
    and 12.7 m/s (standard scale) in the predictions. Thus the velocity gradient and the friction are too high.

- Cause of the high speed near the surface (`analysis/plot_near_wall.py`, `results/figures/inputs.png`): from 2 to 100 µm, the normalized distance
  changes by only 0.0002, and the normal is 0 at all nodes that are not on the surface. The model cannot separate these nodes.
- Test of log10(distance) as input 8 (`--log-dist`): U∞ scale, 20 epochs, seed 1, validation set (200 cases), normalized MSE.

| | ux | uy | p | νt | p on the surface | CD mean relative error | Speed / U∞ at 2 µm (reference 0.013) |
|---|---|---|---|---|---|---|---|
| without log10(distance) | 0.219 | 0.182 | 0.248 | 0.331 | 0.504 | 27.9 | 0.574 |
| with log10(distance) | 0.126 | 0.116 | 0.330 | 0.271 | 0.717 | 4.5 | 0.128 |

  The velocity and νt are better, but p is worse. One seed and 20 epochs only.

- Night run on Colab: six runs with the U∞ scale and log10(distance), 1600 epochs (`analysis/summarize_runs.py`, `analysis/plot_losses.py`,
  `analysis/plot_forces.py`; figures in `results/figures/compare/night_runs/`). Validation set (200 cases), normalized MSE of the volume nodes:

| Run | ux | uy | p | νt | p on the surface | CL relative error | CD relative error | CD Spearman | Best validation loss |
|---|---|---|---|---|---|---|---|---|---|
| no log10(distance) (`mlp_bn_uinf_1600`) | 0.0111 | 0.0082 | 0.0167 | 0.0439 | 0.0503 | 0.111 | 4.01 | 0.42 | 0.0229 |
| log10(distance), seed 0 | 0.0074 | 0.0063 | 0.0160 | 0.0414 | 0.0541 | 0.093 | 0.70 | -0.14 | 0.0215 |
| log10(distance), seed 1 | 0.0091 | 0.0076 | 0.0211 | 0.0487 | 0.0702 | 0.090 | 0.60 | 0.28 | 0.0237 |
| weight decay 0.01 | 0.0084 | 0.0066 | 0.0189 | 0.0445 | 0.0433 | 0.129 | 0.64 | 0.08 | 0.0230 |
| weight decay 0.1 | 0.0123 | 0.0106 | 0.0320 | 0.0538 | 0.0542 | 0.126 | 0.63 | 0.54 | 0.0297 |
| GELU | 0.0056 | 0.0050 | 0.0119 | 0.0369 | 0.0403 | 0.097 | 0.62 | 0.32 | 0.0171 |
| width 128 | 0.0053 | 0.0043 | 0.0185 | 0.0396 | 0.0497 | 0.075 | 0.56 | 0.45 | 0.0204 |

  - log10(distance) corrects the friction. GELU is better than both seeds for each field. Width 128 is best for ux, uy, CL and CD.
  - Weight decay does not help. Batch norm cancels a large part of its effect.
  - `src/predict.py` uses float64. With float32, batch norm gave large rounding errors for the run with weight decay 0.1 (MSE of p 0.222).
- Pattern of the CD errors (six runs with log10(distance), validation set, mean absolute CD error; the mean CD of the reference solution is 0.0126):
  - Thin airfoils (below 9 %) with an AoA above 10° (9 cases): 0.027. 4-digit airfoils with camber above 4 % at less than 25 % of the chord (13 cases): 0.017.
    All other cases (179): 0.0065. The two groups have 14 of the 20 worst cases. The training set has only 10 and 7 such cases.
  - 90 % of the variance of the CD error comes from the pressure. The first 0.5 % of the chord makes about 20 % of the pressure drag error.
  - A random forest predicts the mean CD error of the models from U∞, AoA and the NACA parameters (R² = 0.29, cross-validation), but not from U∞ and AoA only (R² = -0.16).
    Thus, the models do not get sufficient information about the shape.
- Physical limits after the prediction (Cp <= 1.002, νt >= 0, u = 0 and νt = 0 on the surface) have no measurable effect on the MSE, and change the CD error by 0.01 or less.
- CD and CL of the reference solution are saved for all 1000 cases in `data/processed/forces_ref.csv` (`src/reference_forces.py`).

- Second night run on Colab: GELU and width 128 together, with and without the shape inputs (`--shape`), two seeds each. Comparison with the trained MARIO model
  of the authors (`src/mario.py`, files in `data/external/mario/`). Figures in `results/figures/compare/mario/`.
  Validation set (200 cases), normalized MSE of the volume nodes. MARIO used the same training set (without 1 outlier) and never our validation set:

| Run | ux | uy | p | νt | p on the surface | CL relative error | CD relative error | CD Spearman | Best validation loss |
|---|---|---|---|---|---|---|---|---|---|
| GELU, width 64 | 0.0056 | 0.0050 | 0.0119 | 0.0369 | 0.0403 | 0.097 | 0.62 | 0.32 | 0.0171 |
| GELU, width 128, seed 0 | 0.0034 | 0.0030 | 0.0136 | 0.0342 | 0.0549 | 0.074 | 0.55 | 0.20 | 0.0182 |
| GELU, width 128, seed 1 | 0.0040 | 0.0030 | 0.0144 | 0.0350 | 0.0561 | 0.065 | 0.49 | 0.34 | 0.0174 |
| GELU, width 128, shape, seed 0 | 0.0060 | 0.0057 | 0.0236 | 0.0480 | 0.0624 | 0.100 | 0.44 | 0.31 | 0.0254 |
| GELU, width 128, shape, seed 1 | 0.0040 | 0.0034 | 0.0135 | 0.0509 | 0.0713 | 0.074 | 0.33 | 0.66 | 0.0248 |
| MARIO (about 830,000 parameters) | 0.0017 | 0.0019 | 0.0081 | 0.0198 | 0.0263 | 0.124 | 0.47 | 0.46 | - |

  - One case decides the mean of p: `airFoil2D_SST_87.75_14.191_0.722_3.837_1.0_6.198` (thin airfoil, AoA 14.2°). It makes 48 to 72 % of the MSE of p of each model.
    Its maximum νt (4351 ν) is the highest of the thin cases with a high AoA, so a separated flow is probable (not proved).
    Without this case, MARIO has 0.0023 for p. The paper gives 0.0024 (test set).
  - MARIO has lower field errors (median per case about half of ours), but not a better CD, and a worse CL.
  - Shape inputs: CD is better in both seeds (0.52 to 0.39), but the validation loss is worse. The difference is not certain (t-test with two seeds each: p = 0.17).
  - The mean CD of the four runs with width 128 has a relative error of 0.32 and a Spearman value of 0.46.
  - The code of MARIO uses the test set to select the checkpoint and to decrease the learning rate. Its values on the test set are not independent.
  - The code of MARIO scales and shifts each neuron: ReLU((1 + s) (W x + b) + s). The paper gives only the shift.
- Evaluation: `src/evaluate.py` calculates the fields, CD and CL with one prediction per case and saves the error of each case. The raw data is not necessary
  (`src/prepare_surface.py` saves the surface geometry). The results are identical to the old scripts (six runs). The Colab notebook starts it after each training run (not tested on Colab yet).

## Data sets for the results (decided on 2026-12-17)
- Training set: trains the model. Validation set: selects the best epoch and our options.
- Test set (`full_test`, 200 cases, the same as in the papers): final benchmark of each model, and each comparison with a paper.
- All evaluations for the benchmark are on Colab, also the trained MARIO model. `data/scarce_eval.tar` contains the test set, and `data/mario.tar` contains
  the MARIO files with the complete meshes of the test set (`src/pack_data.py --eval` and `--mario`). Not tested on Colab yet.
- All result tables above this section are on the validation set, if the table does not say "paper".

## Second network and fit check (2026-12-17)
Normalized MSE, GELU, width 128, seed 0, 200 cases per set:

| Run | Set | ux | uy | p | νt | p on the surface | CL relative error | CD relative error |
|---|---|---|---|---|---|---|---|---|
| Baseline | validation | 0.0034 | 0.0030 | 0.0136 | 0.0342 | 0.0549 | 0.074 | 0.55 |
| Second network | validation | 0.0056 | 0.0053 | 0.0122 | 0.0406 | 0.0397 | 0.126 | 0.82 |
| Second network, weight decay 0.1 | validation | 0.0035 | 0.0026 | 0.0060 | 0.0416 | 0.0614 | 0.069 | 0.45 |
| Baseline | test | 0.0030 | 0.0027 | 0.0079 | 0.0184 | 0.0395 | 0.071 | 0.51 |
| Second network | test | 0.0049 | 0.0050 | 0.0097 | 0.0226 | 0.0298 | 0.121 | 0.84 |
| Second network, weight decay 0.1 | test | 0.0032 | 0.0028 | 0.0044 | 0.0192 | 0.0225 | 0.096 | 0.43 |

- The second network without weight decay overfits (training loss 0.0003, best validation loss 0.0217; baseline 0.0010 and 0.0182).
- With weight decay 0.1, the mean error of p is lower, but the median error of p per case is about 2 times higher (validation set: 0.0012 and 0.0006).
  Thus, it is better for a few difficult cases and worse for the normal cases. One seed only.
- Fit check of the baseline (seed 0, 40 training cases and 40 validation cases): CD relative error 0.35 and 0.53, R² -1.2 and -2.6.
  The CD is also wrong for training cases, thus it is not only a generalization problem. The median MSE of p is 0.0004 and 0.0006, the mean is 0.0006 and 0.0052.

## Runs A, B, C and more seeds (2026-12-18)
Normalized MSE, GELU, width 128, 1600 epochs, 200 cases. The overfitting rate is validation loss / training loss, median of the last 25 epochs.

| Run | Set | ux | p | νt | p, median case | CL error | CD error | Overfitting rate |
|---|---|---|---|---|---|---|---|---|
| Baseline, seeds 0 / 1 / 2 | validation | 0.0034 / 0.0040 / 0.0036 | 0.0136 / 0.0144 / 0.0132 | 0.034 / 0.035 / 0.034 | 0.0006 / 0.0005 / 0.0005 | 0.074 / 0.065 / 0.066 | 0.55 / 0.49 / 0.47 | 19 / 17 / 18 |
| A: direction, seed 0 | validation | 0.0023 | 0.0165 | 0.026 | 0.0004 | 0.053 | 0.51 | 31 |
| B: Fourier, seed 0 | validation | 0.0033 | 0.0218 | 0.040 | 0.0008 | 0.084 | 0.68 | 31 |
| C: both, seed 0 | validation | 0.0021 | 0.0202 | 0.041 | 0.0005 | 0.044 | 0.51 | 39 |
| Second network, seeds 0 / 1 / 2 | validation | 0.0056 / 0.0015 / 0.0018 | 0.0122 / 0.0056 / 0.0102 | 0.041 / 0.036 / 0.030 | 0.0018 / 0.0002 / 0.0002 | 0.126 / 0.053 / 0.076 | 0.82 / 0.33 / 0.33 | 98 / 55 / 60 |
| Second network, seeds 1 / 2 | test | 0.0011 / 0.0015 | 0.0036 / 0.0073 | 0.008 / 0.008 | 0.0003 / 0.0002 | 0.067 / 0.089 | 0.32 / 0.33 | 55 / 60 |
| MARIO (trained by the authors) | test | 0.0014 | 0.0029 | 0.005 | 0.0003 | 0.127 | 0.52 | unknown |

- The second network (seed 1) is the best model. It is near MARIO for the velocity and p, and better for CL and CD.
- The direction input helps for most cases. The Fourier features do not help.
- Seed 0 of the second network: `best.pt` is from epoch 521, a lucky value of the validation loss. On 20 validation cases, the median error of p is 0.0019 with `best.pt` and 0.0003 with `last.pt`.
  This also has a possible effect on the run with weight decay 0.1 (best epoch 1025).

## Panel method (2026-12-18)
`src/panel.py` calculates the potential flow (Hess and Smith). `--panel` adds ux, uy and p of the potential flow at each node to the main network, and its CL to the second network.
- Check: CL of a Joukowski airfoil within 1 % of the exact solution, velocity around a cylinder within 0.002 U∞.
- Training set, 200 cases: correlation of CL 0.994 (the panel CL is about 18 % too high), R² of p on the surface 0.94.
  The potential flow explains 90 % of the variance of p, 80 % of uy and 26 % of ux (no boundary layer, no wake).
- The difference RANS - potential flow is not a good target: for ux nearer than 0.1 mm to the surface, it is about 11 times larger than the variance of ux.
- Time: about 7 s per case on the PC (one CPU thread). Not trained yet, the benefit is unknown.

## Next steps
1. `notebooks/colab_train.ipynb`, second network, seed 1: weight decay 0.05, and the panel method. Compare with the complete run of seed 1.
2. Decide: use `last.pt` for all models? Evaluate `last.pt` of the second network seed 0, of weight decay 0.1 and of Fourier.
3. Second network together with the direction input. If the panel method helps: more seeds, also with the direction input.
4. All surface nodes in each step (about 1000 instead of about 180), then the pressure drag in the loss. Not decided: the weight.
5. Gaussian process for CL and CD.
6. Use at least 3 seeds for each final comparison. Report also the median. Mean of several seeds as the final model.
7. Tasks `reynolds` and `aoa`.

## Open options for data reduction (not done)
- Crop the domain more, weighted sampling (more nodes near the wall), fewer cases (50 / 100).
