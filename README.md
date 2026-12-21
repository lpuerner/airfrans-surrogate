# Surrogate model for airfoil flow (AirfRANS)

> **This project is work in progress.** The models, the results and the code can change.

A small neural network predicts the flow around an airfoil: the velocity (ux, uy), the pressure p and the turbulent viscosity νt at each node of the mesh.
It approximates a CFD solver (RANS, OpenFOAM). The drag coefficient CD and the lift coefficient CL come from the predicted fields.

- **Data set:** [AirfRANS](https://github.com/Extrality/AirfRANS), task `scarce`: 200 cases in the training set, 200 in the validation set and 200 in the test set.
- **Training set and test set:** the official case lists of the task, the same as in the papers. The test set gives the final results.
- **Validation set:** 200 other cases from the official list `full_train`. The model does not train on them. We use them to select the best epoch and the best model, so that the test set stays independent.
- **Goal:** good accuracy with few training cases and a small model.

## Results

Test set, 200 cases. The fields show the mean squared error, normalized with the statistics of the training set. CL and CD show the mean relative error. Lower is better.
The values of the fields are multiplied by 100: 0.036 (×10⁻²) means 0.00036. **Bold**: best value. <ins>Underlined</ins>: second best value.

### Our best model and the models of other authors

| Model | ux (×10⁻²) | uy (×10⁻²) | p (×10⁻²) | νt (×10⁻²) | p on the surface (×10⁻²) | CL | CD |
|---|---|---|---|---|---|---|---|
| **Our best model** (MLP with second network, panel method, weight decay and NeuralFoil inputs) | <ins>0.036</ins> | <ins>0.035</ins> | **0.026** | **0.255** | **0.061** | **0.024** | **0.092** |
| [GLOBE](https://arxiv.org/abs/2511.15856) (values from the paper) | **0.024** | **0.015** | <ins>0.050</ins> | – | <ins>0.189</ins> | – | – |
| [MARIO](https://arxiv.org/abs/2505.14704) (trained model of the authors, our evaluation) | 0.139 | 0.124 | 0.288 | <ins>0.525</ins> | 1.89 | <ins>0.127</ins> | <ins>0.52</ins> |
| MLP of the [AirfRANS paper](https://arxiv.org/abs/2212.07564) (values from the paper) | 2.32 | 1.81 | 4.25 | 6.20 | 12.1 | 0.200 | 4.54 |

- Our best model is better than MARIO for all values in the table. The comparison is not fully equal: our model gets a potential flow solution and 4 values of [NeuralFoil](https://github.com/peterdsharpe/NeuralFoil) as inputs, MARIO does not.
- NeuralFoil adds outside knowledge: its authors trained it with about 8 million XFOIL calculations. Its paper does not name AirfRANS as training data.
- Our best model has a lower error than GLOBE for the pressure (field and surface). For the velocity, the error of GLOBE is 1.5 times (ux) and 2.4 times (uy) lower. Its paper does not give νt, CL and CD.
- All models in the table use the 200 training cases and the 200 test cases of the task `scarce`. The code of MARIO selects its checkpoint with the test set, our models do not use the test set for this.
- The training cost is very different: GLOBE used 32 H100 GPUs, our model uses one T4 GPU.

### The improvements over time

Each row adds its changes to the model of the row above. All rows show one training run with 1600 epochs (step 1: seed 0, steps 2 to 6: seed 1).

| Step | Model | ux (×10⁻²) | uy (×10⁻²) | p (×10⁻²) | νt (×10⁻²) | p on the surface (×10⁻²) | CL | CD |
|---|---|---|---|---|---|---|---|---|
| 1 | Our first MLP (layout of the AirfRANS paper) | 2.78 | 2.07 | 4.42 | 4.38 | 12.1 | 0.292 | 7.58 |
| 2 | + U∞ normalization, log10(distance), GELU and width 128 (our baseline) | 0.343 | 0.277 | 0.875 | 1.54 | 3.89 | 0.076 | 0.45 |
| 3 | + second network | 0.113 | 0.125 | 0.358 | 0.799 | 2.09 | 0.067 | 0.32 |
| 4 | + panel method | 0.056 | 0.054 | 0.060 | <ins>0.451</ins> | 0.160 | 0.039 | <ins>0.18</ins> |
| 5 | + weight decay in the second network | <ins>0.037</ins> | **0.033** | <ins>0.030</ins> | 0.470 | <ins>0.089</ins> | <ins>0.035</ins> | 0.26 |
| 6 | + NeuralFoil values as inputs of the second network (our best model) | **0.036** | <ins>0.035</ins> | **0.026** | **0.255** | **0.061** | **0.024** | **0.092** |

- **Step 1:** the targets have only the standard normalization (mean and standard deviation), and the model has 64 neurons per layer and the ReLU activation. The errors are similar to the MLP of the paper.
- **Step 2:** the velocity and νt are divided by the inlet speed U∞, and p by U∞². Thus, cases with different speeds become similar.
  The input log10(distance) lets the model separate the nodes very near the surface. This corrects the friction. With all changes of this step, the CD error decreases from 7.58 to 0.45.
- **Step 3:** the second network adapts the main network to the shape and the inlet velocity of each case. The result depends on the seed: p is 0.97, 0.36 and 0.73 (×10⁻²) for the seeds 0, 1 and 2.
- **Step 4:** the potential flow is a first approximation of the flow. The result is similar for the seeds 0, 1 and 2: p is 0.067, 0.060 and 0.048 (×10⁻²), and CD is 0.19, 0.18 and 0.19.
  The models with the panel method are the first with a positive R² of CD: 0.39, 0.29 and 0.52 for the three seeds, and 0.24 with weight decay.
- **Step 5:** the weight decay (0.05) gives a little lower validation loss (0.00536, without weight decay 0.00540) and less overfitting.
  This difference is small, and we have only one seed with weight decay. CD is worse than in step 4. On the validation set, p and νt are also worse.
- **Step 6:** the second network also reads CL, CD and two shape factors of the boundary layer from NeuralFoil. The validation loss decreases from 0.0054 to 0.0038, and the CD error from 0.26 to 0.092.
  We have only one seed of this model.

## The best model

(Placeholder: the best model changes often at the moment. The description follows later.)

## Use

```
python src/prepare_data.py                   # convert the AirfRANS data in data/raw/AirfRANS/
python src/prepare_surface.py                # geometry of the surface for CD and CL
python src/reference_forces.py               # CD and CL of the reference solution
python src/panel.py                          # potential flow and boundary layer of each case
python src/gp_field.py                       # Gaussian process fields, only for the option --gp of train.py (needs scikit-learn)
python src/first_field.py                    # physical first field, only for the option --first-field of train.py
python src/train.py --run my_run --epochs 1600 --scale uinf --log-dist --activation gelu --width 128 --shape --second --second-weight-decay 0.05 --panel --neuralfoil --seed 1
python src/evaluate.py --run my_run --split test --plots 0
python src/correct_forces.py --split test     # CD and CL without the flow field (needs scikit-learn)
python src/evaluate.py --run my_run --split test --f1 neuralfoil   # F1: correct CD and CL with the surface pressure (run --split val first)
```

`results/neuralfoil.csv` and `results/neuralfoil_layer.npz` contain the NeuralFoil values of all cases (`src/neuralfoil_cases.py` makes these files).
`results/forces_corrected.csv` contains CL and CD after the correction (`python src/correct_forces.py --save` makes this file).
`results/forces_corrected_physics.csv` contains CL and CD without NeuralFoil: the Gaussian process corrects the panel CL and a Squire-Young CD (`python src/physics_features.py`, then `python src/correct_forces.py --save --gp physics`). F1 without NeuralFoil: `--f1 physics`.
`notebooks/colab_train.ipynb` does the training on Google Colab. `notebooks/colab_first_field.ipynb` trains the models with the physical first field.
