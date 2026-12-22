# Surrogate model for airfoil flow (AirfRANS)

> **This project is work in progress.** The models, the results and the code can change.

A small neural network predicts the flow around an airfoil: the velocity (ux, uy), the pressure p and the turbulent viscosity νt at each node of the mesh.
It approximates a CFD solver (RANS, OpenFOAM). The drag coefficient CD and the lift coefficient CL come from the predicted fields. A Gaussian process can then correct them (F1, see below).

- **Data set:** [AirfRANS](https://github.com/Extrality/AirfRANS), task `scarce`: 200 cases in the training set, 200 in the validation set and 200 in the test set.
- **Training set and test set:** the official case lists of the task, the same as in the papers. The test set gives the final results.
- **Validation set:** 200 other cases from the official list `full_train`. The model does not train on them. We use them to select the best epoch and the best model, so that the test set stays independent.
- **Goal:** good accuracy with few training cases and a small model.

## Results

Test set, 200 cases. The fields show the mean squared error, normalized with the statistics of the training set. CL and CD show the mean relative error. Lower is better.
The values of the fields are multiplied by 100: 0.036 (×10⁻²) means 0.00036. **Bold**: best value. <ins>Underlined</ins>: second best value.

### Our models and the models of other authors

| Model | ux (×10⁻²) | uy (×10⁻²) | p (×10⁻²) | νt (×10⁻²) | p on the surface (×10⁻²) | CL | CD |
|---|---|---|---|---|---|---|---|
| **Our model without NeuralFoil**, with F1 (MLP with second network, panel method, weight decay and values of the physics Gaussian process) | 0.038 | <ins>0.032</ins> | <ins>0.029</ins> | <ins>0.299</ins> | <ins>0.065</ins> | **0.0026** | **0.0045** |
| **Our model with NeuralFoil**, without F1 (the same MLP with NeuralFoil inputs) | <ins>0.036</ins> | 0.035 | **0.026** | **0.255** | **0.061** | <ins>0.024</ins> | <ins>0.092</ins> |
| [GLOBE](https://arxiv.org/abs/2511.15856) (values from the paper) | **0.024** | **0.015** | 0.050 | – | 0.189 | – | – |
| [MARIO](https://arxiv.org/abs/2505.14704) (trained model of the authors, our evaluation) | 0.139 | 0.124 | 0.288 | 0.525 | 1.89 | 0.127 | 0.52 |
| MLP of the [AirfRANS paper](https://arxiv.org/abs/2212.07564) (values from the paper) | 2.32 | 1.81 | 4.25 | 6.20 | 12.1 | 0.200 | 4.54 |

- We now develop only the model without NeuralFoil. It uses only the AirfRANS data, the panel method and boundary layer formulas from the literature.
- With F1, CL and CD come almost completely from the physics Gaussian process, not from the fields of the MLP. Without F1, the errors of this model are 0.047 (CL) and 0.126 (CD).
- Both our models are better than MARIO for all values in the table. The comparison is not fully equal: our models get a potential flow solution as an input, MARIO does not. One of our models also gets 4 values of [NeuralFoil](https://github.com/peterdsharpe/NeuralFoil).
- NeuralFoil adds outside knowledge: its authors trained it with about 8 million XFOIL calculations. Its paper does not name AirfRANS as training data.
- Both our models have a lower error than GLOBE for the pressure (field and surface). For the velocity, the error of GLOBE is about 1.5 to 1.6 times (ux) and 2.1 to 2.4 times (uy) lower. Its paper does not give νt, CL and CD.
- All models in the table use the 200 training cases and the 200 test cases of the task `scarce`. The code of MARIO selects its checkpoint with the test set, our models do not use the test set for this.
- The training cost is very different: GLOBE used 32 H100 GPUs, our model uses one T4 GPU.

### The improvements over time

Each row adds its changes to the model of the row above. Step 7 is different: it starts from step 5. All rows show one training run with 1600 epochs (step 1: seed 0, steps 2 to 8: seed 1). Step 8 needs no training.

| Step | Model | ux (×10⁻²) | uy (×10⁻²) | p (×10⁻²) | νt (×10⁻²) | p on the surface (×10⁻²) | CL | CD |
|---|---|---|---|---|---|---|---|---|
| 1 | Our first MLP (layout of the AirfRANS paper) | 2.78 | 2.07 | 4.42 | 4.38 | 12.1 | 0.292 | 7.58 |
| 2 | + U∞ normalization, log10(distance), GELU and width 128 (our baseline) | 0.343 | 0.277 | 0.875 | 1.54 | 3.89 | 0.076 | 0.45 |
| 3 | + second network | 0.113 | 0.125 | 0.358 | 0.799 | 2.09 | 0.067 | 0.32 |
| 4 | + panel method | 0.056 | 0.054 | 0.060 | 0.451 | 0.160 | 0.039 | 0.18 |
| 5 | + weight decay in the second network | <ins>0.037</ins> | <ins>0.033</ins> | 0.030 | 0.470 | 0.089 | 0.035 | 0.26 |
| 6 | + NeuralFoil values as inputs of the second network | **0.036** | 0.035 | **0.026** | **0.255** | **0.061** | <ins>0.024</ins> | <ins>0.092</ins> |
| 7 | Step 5 + values of the physics Gaussian process and of the boundary layer as inputs of the second network (no NeuralFoil) | 0.038 | **0.032** | <ins>0.029</ins> | <ins>0.299</ins> | <ins>0.065</ins> | 0.047 | 0.126 |
| 8 | + F1 with the physics Gaussian process | 0.038 | **0.032** | <ins>0.029</ins> | <ins>0.299</ins> | <ins>0.065</ins> | **0.0026** | **0.0045** |

- **Step 1:** the targets have only the standard normalization (mean and standard deviation), and the model has 64 neurons per layer and the ReLU activation. The errors are similar to the MLP of the paper.
- **Step 2:** the velocity and νt are divided by the inlet speed U∞, and p by U∞². Thus, cases with different speeds become similar.
  The input log10(distance) lets the model separate the nodes very near the surface. This corrects the friction. With all changes of this step, the CD error decreases from 7.58 to 0.45.
- **Step 3:** the second network adapts the main network to the shape and the inlet velocity of each case. The result depends on the seed: p is 0.97, 0.36 and 0.73 (×10⁻²) for the seeds 0, 1 and 2.
- **Step 4:** the potential flow is a first approximation of the flow. The result is similar for the seeds 0, 1 and 2: p is 0.067, 0.060 and 0.048 (×10⁻²), and CD is 0.19, 0.18 and 0.19.
  The models with the panel method are the first with a positive R² of CD: 0.39, 0.29 and 0.52 for the three seeds, and 0.24 with weight decay.
- **Step 5:** the weight decay (0.05) gives a little lower validation loss (0.00536, without weight decay 0.00540) and less overfitting.
  This difference is small, and we have only one seed with weight decay. CD is worse than in step 4. On the validation set, p and νt are also worse.
- **Step 6:** the second network also reads CL, CD and two shape factors of the boundary layer from NeuralFoil. The validation loss decreases from 0.0054 to 0.0038, and the CD error from 0.26 to 0.092.
  The table shows seed 1. On the test set, the seeds 0, 1 and 2 give a CD error of 0.136, 0.092 and 0.098.
- **Step 7:** the second network reads CL and CD of the physics Gaussian process and 4 boundary layer values (momentum thickness and pressure rise near the trailing edge, upper and lower side).
  The validation loss decreases from 0.0054 (step 5) to 0.0033, and the CD error from 0.26 to 0.126. We have only one seed of this model.
- **Step 8:** F1 corrects CL and CD after the prediction, see the next section. Only the pressure on the surface changes.

## F1: correction of CL and CD with the physics Gaussian process

CD is very sensitive to small errors of the predicted fields. A Gaussian process predicts CL and CD much more accurately, but it does not give the flow field.
F1 combines the two: it changes the predicted pressure on the surface until the fields give the corrected CL and CD.

**1. The physics Gaussian process** (`src/correct_forces.py --gp physics`) predicts CL and CD of each case.
- It starts with the CL of the panel method and a CD from the Squire-Young formula. It learns only the difference between these values and the reference solution, for CL and for ln CD.
- It has 14 inputs: the angle of attack, ln U∞, 6 shape values and 6 values of the panel method and the boundary layer formula (`src/physics_features.py`).
- It is trained on the 200 cases of the training set only. It does not use NeuralFoil.
- It also gives a standard deviation s_gp for each case.

**2. The target values** are a weighted mean of the Gaussian process and the fields of the MLP:

λ = s_field² / (s_field² + s_gp²)

CL = λ · CL_gp + (1 − λ) · CL_field,  ln CD = λ · ln CD_gp + (1 − λ) · ln CD_field

s_field is the RMS error of CL or ln CD from the fields of the MLP on the validation set. An uncertain Gaussian process gets a smaller weight.
In practice, λ is almost 1: its mean on the test set is 0.998 for CD and 0.988 for CL.

**3. The pressure on the surface** changes by Δp = ½ U∞² (a · n_drag + b · n_lift). n_drag and n_lift are the components of the surface normal in the drag and lift direction.
CL and CD are linear in p, so two equations give a and b. The velocity, νt and the pressure away from the surface do not change.

Mean relative error of CL and CD for the model of step 7:

| Data set (200 cases each) | CL without F1 | CL with F1 | CD without F1 | CD with F1 |
|---|---|---|---|---|
| Validation set | 0.035 | **0.0017** | 0.138 | **0.0043** |
| Test set | 0.047 | **0.0026** | 0.126 | **0.0045** |

**Limits**
- F1 corrects CL and CD. It is not an improvement of the pressure field: the pressure on the surface gets better in only 42 % of the validation cases and 47 % of the test cases.
- F1 puts the complete CD error into the pressure, also the part that comes from the friction. If the model also predicts the wall shear stress (`--extra-targets`), F1 takes the friction drag from it.
- The accuracy of CL and CD with F1 is the accuracy of the Gaussian process. Thus these values do not show which MLP is better.

## The best model

(Placeholder: the best model changes often at the moment. The description follows later.)

## Use

```
python src/prepare_data.py                   # convert the AirfRANS data in data/raw/AirfRANS/
python src/prepare_surface.py                # geometry of the surface for CD and CL
python src/reference_forces.py               # CD and CL of the reference solution
python src/panel.py                          # potential flow and boundary layer of each case
python src/gp_field.py                       # Gaussian process fields, only for the option --gp of train.py (needs scikit-learn)
python src/first_field.py                    # physical first field, only for the versions lift and complete of --first-field
python src/train.py --run my_run --epochs 1600 --scale uinf --log-dist --activation gelu --width 128 --shape --second --second-weight-decay 0.05 --panel --first-field layer_physics --seed 1
python src/evaluate.py --run my_run --split val --plots 0    # necessary before F1
python src/evaluate.py --run my_run --split test --plots 0
python src/evaluate.py --run my_run --split test --plots 0 --f1 physics   # F1: correct CD and CL with the surface pressure
python src/correct_forces.py --split test --gp physics     # CD and CL without the flow field (needs scikit-learn)
```

`results/neuralfoil.csv` and `results/neuralfoil_layer.npz` contain the NeuralFoil values of all cases (`src/neuralfoil_cases.py` makes these files).
`results/forces_corrected.csv` contains CL and CD of the NeuralFoil Gaussian process (`python src/correct_forces.py --save` makes this file).
`results/forces_corrected_physics.csv` contains CL and CD without NeuralFoil: the Gaussian process corrects the panel CL and a Squire-Young CD (`python src/physics_features.py`, then `python src/correct_forces.py --save --gp physics`). For a model with NeuralFoil inputs, use `--neuralfoil` in the training and `--f1 neuralfoil`.
`notebooks/colab_train.ipynb` does the training on Google Colab. `notebooks/colab_first_field.ipynb` trains the models with the physical first field.
