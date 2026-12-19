# Surrogate model for airfoil flow (AirfRANS)

> **This project is work in progress.** The models, the results and the code can change.

A small neural network predicts the flow around an airfoil: the velocity (ux, uy), the pressure p and the turbulent viscosity νt at each node of the mesh.
It approximates a CFD solver (RANS, OpenFOAM). The drag coefficient CD and the lift coefficient CL come from the predicted fields.

- **Data set:** [AirfRANS](https://github.com/Extrality/AirfRANS), task `scarce`: 200 cases in the training set, 200 in the validation set and 200 in the test set.
- **Goal:** good accuracy with few training cases and a small model.

## Results

Test set, 200 cases. The fields show the mean squared error, normalized with the statistics of the training set. CL and CD show the mean relative error. Lower is better.
The values of the fields are multiplied by 100: 0.056 (×10⁻²) means 0.00056. **Bold**: best value. <ins>Underlined</ins>: second best value.

| Model | ux (×10⁻²) | uy (×10⁻²) | p (×10⁻²) | νt (×10⁻²) | p on the surface (×10⁻²) | CL | CD |
|---|---|---|---|---|---|---|---|
| MLP with second network, panel method and weight decay (our best model) | <ins>0.037</ins> | <ins>0.033</ins> | **0.030** | <ins>0.470</ins> | **0.089** | <ins>0.035</ins> | 0.26 |
| MLP with second network and panel method | 0.056 | 0.054 | 0.060 | **0.451** | <ins>0.160</ins> | 0.039 | <ins>0.18</ins> |
| NeuralFoil with our correction (only CD and CL, no flow field) | – | – | – | – | – | **0.004** | **0.003** |
| MLP with second network | 0.113 | 0.125 | 0.358 | 0.799 | 2.09 | 0.067 | 0.32 |
| MLP (our baseline) | 0.343 | 0.277 | 0.875 | 1.54 | 3.89 | 0.076 | 0.45 |
| [MARIO](https://arxiv.org/abs/2505.14704) (trained model of the authors, our evaluation) | 0.139 | 0.124 | 0.288 | 0.525 | 1.89 | 0.127 | 0.52 |
| [GLOBE](https://arxiv.org/abs/2511.15856) (values from the paper) | **0.024** | **0.015** | <ins>0.050</ins> | – | 0.189 | – | – |
| MLP of the [AirfRANS paper](https://arxiv.org/abs/2212.07564) (values from the paper) | 2.32 | 1.81 | 4.25 | 6.20 | 12.1 | 0.200 | 4.54 |

- Our best model is better than MARIO for all values in the table. The comparison is not fully equal: our model gets a potential flow solution as an input, MARIO does not.
- Our best model has a lower error than GLOBE for the pressure (field and surface). GLOBE is about 2 times better for the velocity. Its paper does not give νt, CL and CD.
- The weight decay acts on the second network only (0.05). It gives the lowest validation loss of all our models (0.00536, without weight decay 0.00540) and less overfitting.
  This difference is small, and we have only one seed with weight decay. CD is worse with weight decay (0.26 instead of 0.18). On the validation set, p and νt are also worse.
- All models in the table use the 200 training cases of the task `scarce`. The training cost is very different: GLOBE used 32 H100 GPUs, our model uses one T4 GPU.
- For our models, the table shows one training run (seed 1). We selected it with the validation set.
  The model with the panel method and without weight decay gives similar results for three seeds (0, 1, 2): ux 0.065, 0.056, 0.049, p 0.067, 0.060, 0.048 (×10⁻²), and CD 0.19, 0.18, 0.19.
  Without the panel method, the result depends much more on the seed: p is 0.97, 0.36 and 0.73 (×10⁻²).
- CD from the predicted field is the most difficult value. The models with the panel method are the first with a positive R² of CD: 0.24 with weight decay, and 0.39, 0.29 and 0.52 for the three seeds without it. The R² is negative for our other models and for MARIO.
- If only CD and CL are necessary, the corrected NeuralFoil values are much better (R² of CD: 0.998), see below.

## The best model

Before the training, a panel method (`src/panel.py`) calculates the potential flow of each case: the flow without viscosity, from the surface and the inlet velocity only.
This is a fast first approximation. The model gets it as an input and learns the remaining part, for example the boundary layer and the wake.

The model calculates each node separately. It has about 138,000 parameters and two parts:

1. **Main network** (77,000 parameters): reads the position, the distance to the surface (also as log10) and the surface normal of one node, and the velocity and the pressure of the potential flow at this node. It gives ux, uy, p and νt.
   It has 7 hidden layers with 128 neurons and the GELU activation, and 2 layers with 16 neurons between them.
2. **Second network** (60,000 parameters): reads the values that are the same for the complete case: the inlet velocity, the camber at 5 positions, the thickness of the airfoil and the CL of the potential flow.
   It gives one scale and one shift for each neuron of the 7 hidden layers. Thus, it adapts the main network to the case. The idea comes from MARIO.

The targets are divided by the inlet speed U∞ (p by U∞²). One training run has 1600 epochs and takes about 2.3 h on a T4 GPU.

## CD and CL without the flow field

[NeuralFoil](https://github.com/peterdsharpe/NeuralFoil) is a small neural network that approximates XFOIL. Its authors trained it with about 8 million XFOIL calculations.
It needs only the shape, the angle of attack and the Reynolds number. `src/correct_forces.py` corrects its CD and CL with a Gaussian process and the 200 training cases.

| Test set, 200 cases | CD, mean relative error | CL, mean relative error |
|---|---|---|
| NeuralFoil without a correction | 8.0 % | 12.3 % |
| NeuralFoil with our correction | **0.30 %** | **0.44 %** |

The largest CD error of a test case is 5.2 %. This comparison is not equal to the other models, because NeuralFoil has the knowledge of many XFOIL calculations.

## Current work

We tested boundary layer inputs (momentum thickness). They gave no clear improvement. The next training runs are ready, each with one change of the model with the panel method and without weight decay:

- Body-fitted coordinates: the position along the surface and the distance from the wake line.
- Additional targets: the total pressure and the wall shear stress.
- NeuralFoil values as inputs of the second network.
- Learned correction of the panel method: a third network predicts extra sources and vortices on the surface and in the wake.

## Use

```
python src/prepare_data.py                   # convert the AirfRANS data in data/raw/AirfRANS/
python src/prepare_surface.py                # geometry of the surface for CD and CL
python src/reference_forces.py               # CD and CL of the reference solution
python src/panel.py                          # potential flow and boundary layer of each case
python src/train.py --run my_run --epochs 1600 --scale uinf --log-dist --activation gelu --width 128 --shape --second --second-weight-decay 0.05 --panel --seed 1
python src/evaluate.py --run my_run --split test --plots 0
python src/correct_forces.py --split test     # CD and CL without the flow field (needs scikit-learn)
```

`results/neuralfoil.csv` contains the NeuralFoil values of all cases (`src/neuralfoil_cases.py` makes this file).
`notebooks/colab_train.ipynb` does the training on Google Colab.
