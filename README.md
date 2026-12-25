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
| **Our best model** (step 10 below) | **0.007** | **0.004** | **0.006** | **0.352** | **0.016** | **0.29** | **0.45** |
| [GLOBE](https://arxiv.org/abs/2511.15856) (values from the paper) | <ins>0.024</ins> | <ins>0.015</ins> | <ins>0.050</ins> | – | <ins>0.189</ins> | – | – |
| [MARIO](https://arxiv.org/abs/2505.14704) (trained model of the authors, our evaluation) | 0.139 | 0.124 | 0.288 | <ins>0.525</ins> | 1.89 | <ins>12.7</ins> | <ins>52</ins> |
| MLP of the [AirfRANS paper](https://arxiv.org/abs/2212.07564) (values from the paper) | 2.32 | 1.81 | 4.25 | 6.20 | 12.1 | 20.0 | 454 |

- Our best model is an ensemble of 5 trained networks (see "The ensemble" below).
- Our model uses only the AirfRANS data, the panel method and boundary layer formulas from the literature.
- With the CL and CD correction, CL and CD come almost completely from the physics Gaussian process, not from the fields of the MLP. Without the correction, the errors of this model are 0.55 (CL) and 1.5 (CD) (×10⁻²).
- Our best model is better than MARIO for all values in the table. The comparison is not fully equal: our model gets a potential flow solution as an input, MARIO does not.
- Our best model has a lower error than GLOBE for the velocity (about 3.4 times for ux and 3.8 times for uy) and for the pressure (about 8 times). The paper of GLOBE does not give νt, CL and CD.
- **Weakness:** νt in the wake at an angle of attack above 13°. On the test set, the mean νt error of these 18 cases is 2.8 (×10⁻²), and 0.11 for the other 182 cases.
  Three of the 200 test cases make 53 % of the mean νt error.
- We have only one training run (one seed) of each network in the ensemble.
- All models in the table use the 200 training cases and the 200 test cases of the task `scarce`. The code of MARIO selects its checkpoint with the test set, our models do not use the test set for this.
- The training cost is very different: GLOBE used 32 H100 GPUs, our models use one T4 GPU.

### The improvements over time

We improved the model in 10 steps. Each step keeps the changes of the steps before it. Only one network of the ensemble (step 9) does not use the panel pressure.

| Step | Name | What is new in this step |
|---|---|---|
| 1 | First MLP | One network with 64 neurons per layer, as in the AirfRANS paper. It predicts each node by itself |
| 2 | Better inputs and size | Fields divided by the inlet speed, logarithm of the distance from the surface as an input, 128 neurons per layer, GELU activation |
| 3 | Second network | A small second network reads the airfoil shape and the inlet velocity. It adapts the main network to each case |
| 4 | Potential flow | The main network gets the potential flow of the panel method as an input. This is a first approximation of the flow |
| 5 | Weight decay | Weight decay in the second network, against overfitting |
| 6 | CL, CD and boundary layer | The second network also reads CL and CD of the physics Gaussian process and 4 boundary layer values |
| 7 | Mixed cases | Each training step uses nodes of all 200 training cases, not of one case. Layer normalization replaces batch normalization |
| 8 | Panel pressure | The network does not predict p from zero. It predicts how much of the panel method pressure to use at each node, and a correction |
| 9 | Ensemble | 5 trained networks together: the mean of 4 long trainings, and a short training for unusual cases |
| 10 | CL and CD correction | The physics Gaussian process corrects CL and CD after the prediction. No new training. **This is our best model** |

Results on the test set (200 cases):

| Step | Name | ux (×10⁻²) | uy (×10⁻²) | p (×10⁻²) | νt (×10⁻²) | p on the surface (×10⁻²) | CL (×10⁻²) | CD (×10⁻²) |
|---|---|---|---|---|---|---|---|---|
| 1 | First MLP | 2.78 | 2.07 | 4.42 | 4.38 | 12.1 | 29.2 | 758 |
| 2 | Better inputs and size | 0.343 | 0.277 | 0.875 | 1.54 | 3.89 | 7.6 | 45 |
| 3 | Second network | 0.113 | 0.125 | 0.358 | 0.799 | 2.09 | 6.7 | 32 |
| 4 | Potential flow | 0.056 | 0.054 | 0.060 | 0.451 | 0.160 | 3.9 | 18 |
| 5 | Weight decay | 0.037 | 0.033 | 0.030 | 0.470 | 0.089 | 3.5 | 26 |
| 6 | CL, CD and boundary layer | 0.038 | 0.032 | 0.029 | **0.299** | 0.065 | 4.7 | 12.6 |
| 7 | Mixed cases | 0.0099 | 0.0064 | **0.0059** | 0.983 | 0.0205 | 0.71 | 2.9 |
| 8 | Panel pressure | <ins>0.0075</ins> | <ins>0.0048</ins> | 0.0071 | 0.731 | 0.0220 | 0.60 | 2.4 |
| 9 | Ensemble | **0.0070** | **0.0039** | <ins>0.0062</ins> | <ins>0.352</ins> | <ins>0.0194</ins> | <ins>0.55</ins> | <ins>1.5</ins> |
| 10 | CL and CD correction (best model) | **0.0070** | **0.0039** | <ins>0.0062</ins> | <ins>0.352</ins> | **0.0155** | **0.29** | **0.45** |

All trainings have 1600 epochs, only the short training in the ensemble has 400. The rows 1 to 8 show one training run each. Step 1 uses seed 0, all other trainings use seed 1.
Steps 1 to 6 use the epoch with the lowest validation loss. Steps 7 to 10 use the last epoch.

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
  The mean νt error increases because of a few difficult cases with an angle of attack above 13°.
- **Step 8:** p = r + g · (p of the panel method). The network predicts r and g (between 0 and 1) at each node.
  Step 8 is better than step 7 in 80 to 93 % of the validation cases for ux, uy and p. The mean p error on the test set is a little higher.
- **Step 9:** see the next section. The ensemble is better than step 8 in 87 to 92 % of the test cases for ux, uy and p, and in 66 % for νt.
- **Step 10:** see "CL and CD correction" below. It changes only the pressure on the surface.

## The ensemble

A long training (1600 epochs) is more exact in most cases, but it has very large errors in a few cases above 13°, mostly νt in the wake.
A short training (400 epochs) is less exact, but its errors in these cases are much smaller. The ensemble combines the two.

| Network | Epochs | Difference from step 8 |
|---|---|---|
| Long 1 | 1600 | none (this is step 8) |
| Long 2 | 1600 | weight decay also in the main network |
| Long 3 | 1600 | 192 neurons per layer and 4 residual blocks |
| Long 4 | 1600 | without the panel pressure (this is step 7) |
| Safe | 400 | short training |

The rule works for each node and each field (normalized values):

d = mean of the 4 long networks − safe network,  w = d² / (d² + 0.4²)

prediction = mean of the 4 long networks − w · d

If the networks agree, d is small and the prediction is the mean of the long networks. If they are very different, the prediction moves to the safe network.
The rule does not need the reference solution, so it also works for a new airfoil.

Validation set, 200 cases, 16,000 random nodes for each case. The loss is the mean of the four field errors, ×10⁻⁴. The parameter of each rule comes from a 5-fold cross-validation:

| Model or rule | Mean loss | Median loss |
|---|---|---|
| Step 8 alone (1600 epochs) | 76.6 | 0.19 |
| Safe network alone (400 epochs) | 13.9 | 0.38 |
| Mean of all 5 networks | 60.5 | 0.13 |
| Step 8, or the safe network if the two are very different in a case | 14.3 | 0.19 |
| **Mean of the 4 long networks, moved to the safe network at each node (selected)** | **13.0** | **0.12** |

We selected the rule and the value 0.4 on the validation set, and evaluated only this rule on the test set. We had already evaluated the single networks on the test set.

**Limits**
- The prediction needs 5 networks (about 1 million parameters in total) in place of one.
- A case that is difficult for all networks stays bad.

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
For the ensemble, the mean of λ on the test set is 0.954 for CD and 0.895 for CL.

**3. The pressure on the surface** changes by Δp = ½ U∞² (a · n_drag + b · n_lift). n_drag and n_lift are the components of the surface normal in the drag and lift direction.
CL and CD are linear in p, so two equations give a and b. The velocity, νt and the pressure away from the surface do not change.

Mean relative error of CL and CD for the ensemble (step 9 without and step 10 with the correction):

| Data set (200 cases each) | CL without correction (×10⁻²) | CL with correction (×10⁻²) | CD without correction (×10⁻²) | CD with correction (×10⁻²) |
|---|---|---|---|---|
| Validation set | 0.39 | **0.18** | 1.5 | **0.44** |
| Test set | 0.55 | **0.29** | 1.5 | **0.45** |

**Limits**
- The correction improves CL and CD, but not the pressure field: the pressure on the surface gets better in only 45 % of the validation cases and 47 % of the test cases.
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
python src/train.py --run my_run --epochs 1600 --scale uinf --log-dist --activation gelu --width 128 --shape --second --second-weight-decay 0.05 --panel --first-field layer_physics --norm layer --mix-cases --panel-p --seed 1
python src/evaluate.py --run my_run --split val --plots 0 --last    # necessary before the CL and CD correction
python src/evaluate.py --run my_run --split test --plots 0 --last
python src/evaluate.py --run my_run --split test --plots 0 --last --f1 physics   # CL and CD correction with the surface pressure
python src/correct_forces.py --split test --gp physics     # CD and CL without the flow field (needs scikit-learn)
```

The training command above gives the network of step 8. For the other networks of the ensemble, change these options: `--weight-decay 0.05` (long 2), `--width 192 --residual` (long 3), no `--panel-p` (long 4), `--epochs 400` (safe).
For the ensemble, make a new folder in `results/runs/` with a copy of `stats.json` of one network and this `config.json`. Then use `src/evaluate.py` with the name of the folder:

```
{"model": "ensemble", "task": "scarce", "runs": ["long_1", "long_2", "long_3", "long_4"], "safe": "short", "limit": 0.4}
```

`results/forces_corrected_physics.csv` contains CL and CD of the physics Gaussian process: it corrects the panel CL and a Squire-Young CD (`python src/physics_features.py`, then `python src/correct_forces.py --save --gp physics`).
`notebooks/colab_train.ipynb` does the training on Google Colab. `notebooks/colab_first_field.ipynb` trains the models with the physical first field. `notebooks/colab_four_methods.ipynb` trains the mixed cases model and three other methods. `notebooks/colab_mixed_cases.ipynb` trains the other networks of the ensemble.
