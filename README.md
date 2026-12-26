# Surrogate model for airfoil flow (AirfRANS)

> **This project is work in progress.** The models, the results and the code can change.

A small neural network predicts the flow around an airfoil: the velocity (ux, uy), the pressure p and the turbulent viscosity νt at each node of the mesh.
It approximates a CFD solver (RANS, OpenFOAM). The drag coefficient CD and the lift coefficient CL come from the predicted fields. A Gaussian process can then correct them (CL and CD correction, step 10 below).

- **Data set:** [AirfRANS](https://github.com/Extrality/AirfRANS), task `scarce`: 200 cases in the training set, 200 in the validation set and 200 in the test set.
- **Training set and test set:** the official case lists of the task, the same as in the papers. The test set gives the final results.
- **Validation set:** 200 other cases from the official list `full_train`. The model does not train on them. We use them to select the best model, so that the test set stays independent.
- **Goal:** good accuracy with few training cases and a small model.

## Results

Test set, 200 cases. The fields show the mean squared error, normalized with the statistics of the training set. CL and CD show the mean relative error. Lower is better.
All values are multiplied by 100: 0.010 (×10⁻²) means 0.00010. For CL and CD, this is the same as percent: 0.44 (×10⁻²) means 0.44 %. The wall shear stress is in percent and is not multiplied by 100. **Bold**: best value. <ins>Underlined</ins>: second best value.

**Wall shear stress:** the friction force per area on the surface. It comes from the slope of the predicted velocity at the surface.
The table shows the mean relative L2 error of the 200 cases. Each surface node counts with the length of the surface around it.

### Our best model and the models of other authors

| Model | ux (×10⁻²) | uy (×10⁻²) | p (×10⁻²) | νt (×10⁻²) | p on the surface (×10⁻²) | CL (×10⁻²) | CD (×10⁻²) | Wall shear stress (%) |
|---|---|---|---|---|---|---|---|---|
| **Our best model** (step 10 below) | **0.007** | **0.004** | **0.006** | **0.352** | **0.016** | **0.29** | **0.45** | **5.3** |
| [GLOBE](https://arxiv.org/abs/2511.15856) (values from the paper) | <ins>0.024</ins> | <ins>0.015</ins> | <ins>0.050</ins> | – | <ins>0.189</ins> | – | – | – |
| [MARIO](https://arxiv.org/abs/2505.14704) (trained model of the authors, our evaluation) | 0.139 | 0.124 | 0.288 | <ins>0.525</ins> | 1.89 | <ins>12.7</ins> | <ins>52</ins> | <ins>141</ins> |
| MLP of the [AirfRANS paper](https://arxiv.org/abs/2212.07564) (values from the paper) | 2.32 | 1.81 | 4.25 | 6.20 | 12.1 | 20.0 | 454 | – |

- Our best model is an ensemble of 5 trained networks (step 9 below).
- Our model uses only the AirfRANS data, the panel method and boundary layer formulas from the literature.
- With the CL and CD correction, CL and CD come almost completely from the physics Gaussian process, not from the fields of the MLP. Without the correction, the errors of this model are 0.55 (CL) and 1.5 (CD) (×10⁻²).
- Our best model is better than MARIO for all values in the table. The comparison is not fully equal: our model gets a potential flow solution as an input, MARIO does not.
- Our best model has a lower error than GLOBE for the velocity (about 3.4 times for ux and 3.8 times for uy) and for the pressure (about 8 times). The paper of GLOBE does not give νt, CL and CD.
- **Weakness:** the wall shear stress has a mean error of 5.3 % (median 4.7 %). It depends only on the velocity very near the surface, where the velocity is almost 0.
  A small velocity error there has almost no effect on the ux and uy errors, but a large effect on the wall shear stress.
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

| Step | Name | ux (×10⁻²) | uy (×10⁻²) | p (×10⁻²) | νt (×10⁻²) | p on the surface (×10⁻²) | CL (×10⁻²) | CD (×10⁻²) | Wall shear stress (%) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | First MLP | 2.78 | 2.07 | 4.42 | 4.38 | 12.1 | 29.2 | 758 | 1213 |
| 2 | Better inputs and size | 0.343 | 0.277 | 0.875 | 1.54 | 3.89 | 7.6 | 45 | 98 |
| 3 | Second network | 0.113 | 0.125 | 0.358 | 0.799 | 2.09 | 6.7 | 32 | 74 |
| 4 | Potential flow | 0.056 | 0.054 | 0.060 | 0.451 | 0.160 | 3.9 | 18 | 55 |
| 5 | Weight decay | 0.037 | 0.033 | 0.030 | 0.470 | 0.089 | 3.5 | 26 | 56 |
| 6 | CL, CD and boundary layer | 0.038 | 0.032 | 0.029 | **0.299** | 0.065 | 4.7 | 12.6 | 49 |
| 7 | Mixed cases | 0.0099 | 0.0064 | **0.0059** | 0.983 | 0.0205 | 0.71 | 2.9 | 11.8 |
| 8 | Panel pressure | <ins>0.0075</ins> | <ins>0.0048</ins> | 0.0071 | 0.731 | 0.0220 | 0.60 | 2.4 | <ins>9.4</ins> |
| 9 | Ensemble | **0.0070** | **0.0039** | <ins>0.0062</ins> | <ins>0.352</ins> | <ins>0.0194</ins> | <ins>0.55</ins> | <ins>1.5</ins> | **5.3** |
| 10 | CL and CD correction (best model) | **0.0070** | **0.0039** | <ins>0.0062</ins> | <ins>0.352</ins> | **0.0155** | **0.29** | **0.45** | **5.3** |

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
- **Step 9:** the prediction is the mean of the 4 long trainings. Where the short training is very different, the prediction moves to the short training. This decreases the large errors in the difficult cases.
  The ensemble is better than step 8 in 87 to 92 % of the test cases for ux, uy and p, and in 66 % for νt.
- **Step 10:** a Gaussian process, trained on the 200 training cases, predicts CL and CD from the panel method and boundary layer formulas. The pressure on the surface then changes so that CL and CD agree almost exactly with these values.
  It changes only the pressure on the surface, thus the wall shear stress stays the same.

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
