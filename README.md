# Surrogate model for airfoil flow (AirfRANS)

> **This project is work in progress.** The models, the results and the code can change.

A small neural network predicts the flow around an airfoil: the velocity (ux, uy), the pressure p and the turbulent viscosity νt at each node of the mesh.
It approximates a CFD solver (RANS, OpenFOAM). The drag coefficient CD and the lift coefficient CL come from the predicted fields. A Gaussian process can then correct them (CL and CD correction, see below).

- **Data set:** [AirfRANS](https://github.com/Extrality/AirfRANS), task `scarce`: 200 cases in the training set, 200 in the validation set and 200 in the test set.
- **Training set and test set:** the official case lists of the task, the same as in the papers. The test set gives the final results.
- **Validation set:** 200 other cases from the official list `full_train`. The model does not train on them. We use them to select the best model, so that the test set stays independent.
- **Goal:** good accuracy with few training cases and a small model.

## Results

Test set, 200 cases. The fields show the mean squared error, normalized with the statistics of the training set. CL and CD show the mean relative error. Lower is better.
All values are multiplied by 100: 0.010 (×10⁻²) means 0.00010. For CL and CD, this is the same as percent: 0.44 (×10⁻²) means 0.44 %. **Bold**: best value. <ins>Underlined</ins>: second best value.

### Our best model and the models of other authors

| Model | ux (×10⁻²) | uy (×10⁻²) | p (×10⁻²) | νt (×10⁻²) | p on the surface (×10⁻²) | CL (×10⁻²) | CD (×10⁻²) |
|---|---|---|---|---|---|---|---|
| **Our best model** (step 8 below) | **0.010** | **0.006** | **0.006** | <ins>0.983</ins> | **0.017** | **0.28** | **0.44** |
| [GLOBE](https://arxiv.org/abs/2511.15856) (values from the paper) | <ins>0.024</ins> | <ins>0.015</ins> | <ins>0.050</ins> | – | <ins>0.189</ins> | – | – |
| [MARIO](https://arxiv.org/abs/2505.14704) (trained model of the authors, our evaluation) | 0.139 | 0.124 | 0.288 | **0.525** | 1.89 | <ins>12.7</ins> | <ins>52</ins> |
| MLP of the [AirfRANS paper](https://arxiv.org/abs/2212.07564) (values from the paper) | 2.32 | 1.81 | 4.25 | 6.20 | 12.1 | 20.0 | 454 |

- Our model uses only the AirfRANS data, the panel method and boundary layer formulas from the literature.
- With the CL and CD correction, CL and CD come almost completely from the physics Gaussian process, not from the fields of the MLP. Without the correction, the errors of this model are 0.71 (CL) and 2.9 (CD) (×10⁻²).
- Our best model is better than MARIO for all values in the table except νt. The comparison is not fully equal: our model gets a potential flow solution as an input, MARIO does not.
- Our best model has a lower error than GLOBE for the velocity (about 2.4 times for ux and 2.3 times for uy) and for the pressure (about 8 times). The paper of GLOBE does not give νt, CL and CD.
- **Weakness:** a few cases with an angle of attack above 13° have large errors, mostly νt in the wake. Three of the 200 test cases make 60 % of the mean νt error.
  On the validation set, three cases make 99 % of the mean p error and 92 % of the mean νt error. The mean errors of uy, p and νt there are higher than for step 6 (see below), although the new model is better in 90 to 98 % of the cases for each field.
- We have only one training run (one seed) of the best model.
- All models in the table use the 200 training cases and the 200 test cases of the task `scarce`. The code of MARIO selects its checkpoint with the test set, our models do not use the test set for this.
- The training cost is very different: GLOBE used 32 H100 GPUs, our model uses one T4 GPU.

### The improvements over time

We improved the model in 8 steps. Each step keeps all changes of the steps before it.

| Step | Name | What is new in this step |
|---|---|---|
| 1 | First MLP | One network with 64 neurons per layer, as in the AirfRANS paper. It predicts each node by itself |
| 2 | Better inputs and size | Fields divided by the inlet speed, logarithm of the distance from the surface as an input, 128 neurons per layer, GELU activation |
| 3 | Second network | A small second network reads the airfoil shape and the inlet velocity. It adapts the main network to each case |
| 4 | Potential flow | The main network gets the potential flow of the panel method as an input. This is a first approximation of the flow |
| 5 | Weight decay | Weight decay in the second network, against overfitting |
| 6 | CL, CD and boundary layer | The second network also reads CL and CD of the physics Gaussian process and 4 boundary layer values |
| 7 | Mixed cases | Each training step uses nodes of all 200 training cases, not of one case. Layer normalization replaces batch normalization |
| 8 | CL and CD correction | The physics Gaussian process corrects CL and CD after the prediction. No new training. **This is our best model** |

Results on the test set (200 cases):

| Step | Name | ux (×10⁻²) | uy (×10⁻²) | p (×10⁻²) | νt (×10⁻²) | p on the surface (×10⁻²) | CL (×10⁻²) | CD (×10⁻²) |
|---|---|---|---|---|---|---|---|---|
| 1 | First MLP | 2.78 | 2.07 | 4.42 | 4.38 | 12.1 | 29.2 | 758 |
| 2 | Better inputs and size | 0.343 | 0.277 | 0.875 | 1.54 | 3.89 | 7.6 | 45 |
| 3 | Second network | 0.113 | 0.125 | 0.358 | 0.799 | 2.09 | 6.7 | 32 |
| 4 | Potential flow | 0.056 | 0.054 | 0.060 | <ins>0.451</ins> | 0.160 | 3.9 | 18 |
| 5 | Weight decay | <ins>0.037</ins> | 0.033 | 0.030 | 0.470 | 0.089 | 3.5 | 26 |
| 6 | CL, CD and boundary layer | 0.038 | <ins>0.032</ins> | <ins>0.029</ins> | **0.299** | 0.065 | 4.7 | 12.6 |
| 7 | Mixed cases | **0.010** | **0.006** | **0.006** | 0.983 | <ins>0.021</ins> | <ins>0.71</ins> | <ins>2.9</ins> |
| 8 | CL and CD correction (best model) | **0.010** | **0.006** | **0.006** | 0.983 | **0.017** | **0.28** | **0.44** |

All trainings have 1600 epochs. Each row shows one training run (step 1: seed 0, steps 2 to 8: seed 1).
Steps 1 to 6 use the epoch with the lowest validation loss. Steps 7 and 8 use the last epoch.

Notes on the steps:

- **Step 2:** the fields of cases with different speeds become similar: ux, uy and νt are divided by the inlet speed U∞, and p by U∞².
  The input log10(distance) lets the model separate the nodes very near the surface. This corrects the friction and thus CD.
- **Step 3:** the result depends on the seed: p is 0.97, 0.36 and 0.73 (×10⁻²) for the seeds 0, 1 and 2.
- **Step 4:** the result is similar for the seeds 0, 1 and 2: p is 0.067, 0.060 and 0.048 (×10⁻²), and CD is 19, 18 and 19 (×10⁻²).
- **Step 5:** the gain is small, and CD becomes worse. The validation loss is 0.00536 with weight decay and 0.00540 without it.
- **Step 6:** the 4 boundary layer values are the momentum thickness and the pressure rise near the trailing edge, on the upper and the lower side.
  The validation loss decreases from 0.0054 to 0.0033.
- **Step 7:** each training step uses 160 random nodes of each training case (32,000 nodes in total). Before, it used 32,000 nodes of one case.
  Batch normalization needs the nodes of one case only, thus layer normalization replaces it. We did not test the two changes separately.
  With the last epoch for both models, step 7 is better than step 6 in 90 to 98 % of the validation cases for each field. The last epoch of step 6 gives similar values as in the table (×10⁻²: ux 0.035, p 0.025, νt 0.307, CD 12.2).
  The mean νt error increases because of a few difficult cases (see "Weakness" above).
- **Step 8:** the next section explains the correction. It changes only the pressure on the surface.

## CL and CD correction with the physics Gaussian process

CD is very sensitive to small errors of the predicted fields. A Gaussian process predicts CL and CD much more accurately, but it does not give the flow field.
The CL and CD correction combines the two: it changes the predicted pressure on the surface until the fields give the corrected CL and CD.

**1. The physics Gaussian process** (`src/correct_forces.py --gp physics`) predicts CL and CD of each case.
- It starts with the CL of the panel method and a CD from the Squire-Young formula. It learns only the difference between these values and the reference solution, for CL and for ln CD.
- It has 14 inputs: the angle of attack, ln U∞, 6 shape values and 6 values of the panel method and the boundary layer formula (`src/physics_features.py`).
- It is trained on the 200 cases of the training set only.
- It also gives a standard deviation s_gp for each case.

**2. The target values** are a weighted mean of the Gaussian process and the fields of the MLP:

λ = s_field² / (s_field² + s_gp²)

CL = λ · CL_gp + (1 − λ) · CL_field,  ln CD = λ · ln CD_gp + (1 − λ) · ln CD_field

s_field is the RMS error of CL or ln CD from the fields of the MLP on the validation set. An uncertain Gaussian process gets a smaller weight.
In practice, λ is near 1: its mean on the test set is 0.982 for CD and 0.934 for CL.

**3. The pressure on the surface** changes by Δp = ½ U∞² (a · n_drag + b · n_lift). n_drag and n_lift are the components of the surface normal in the drag and lift direction.
CL and CD are linear in p, so two equations give a and b. The velocity, νt and the pressure away from the surface do not change.

Mean relative error of CL and CD for the model of step 7 (mixed cases):

| Data set (200 cases each) | CL without correction (×10⁻²) | CL with correction (×10⁻²) | CD without correction (×10⁻²) | CD with correction (×10⁻²) |
|---|---|---|---|---|
| Validation set | 0.62 | **0.19** | 3.5 | **0.49** |
| Test set | 0.71 | **0.28** | 2.9 | **0.44** |

**Limits**
- The correction improves CL and CD, but not the pressure field: the pressure on the surface gets better in only 49 % of the validation cases and 49 % of the test cases.
- The correction puts the complete CD error into the pressure, also the part that comes from the friction. If the model also predicts the wall shear stress (`--extra-targets`), the correction takes the friction drag from it.
- The accuracy of the corrected CL and CD is the accuracy of the Gaussian process. Thus these values do not show which MLP is better.

## The best model

(Placeholder: the best model changes often at the moment. The description follows later.)

## Use

```
python src/prepare_data.py                   # convert the AirfRANS data in data/raw/AirfRANS/
python src/prepare_surface.py                # geometry of the surface for CD and CL
python src/reference_forces.py               # CD and CL of the reference solution
python src/panel.py                          # potential flow and boundary layer of each case
python src/first_field.py --gp physics        # fixed-lift potential flow, only for the option --first-field lift_physics of train.py
python src/train.py --run my_run --epochs 1600 --scale uinf --log-dist --activation gelu --width 128 --shape --second --second-weight-decay 0.05 --panel --first-field layer_physics --norm layer --mix-cases --seed 1
python src/evaluate.py --run my_run --split val --plots 0 --last    # necessary before the CL and CD correction
python src/evaluate.py --run my_run --split test --plots 0 --last
python src/evaluate.py --run my_run --split test --plots 0 --last --f1 physics   # CL and CD correction with the surface pressure
python src/correct_forces.py --split test --gp physics     # CD and CL without the flow field (needs scikit-learn)
```

`results/forces_corrected_physics.csv` contains CL and CD of the physics Gaussian process: it corrects the panel CL and a Squire-Young CD (`python src/physics_features.py`, then `python src/correct_forces.py --save --gp physics`).
`notebooks/colab_train.ipynb` does the training on Google Colab. `notebooks/colab_first_field.ipynb` trains the models with the physical first field. `notebooks/colab_four_methods.ipynb` trains the best model (mixed cases) and three other methods.
