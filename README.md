# Surrogate model for airfoil flow (AirfRANS)

> **This project is work in progress.** The models, the results and the code can change.

A small neural network predicts the flow around an airfoil: the velocity (ux, uy), the pressure p and the turbulent viscosity νt at each node of the mesh.
It approximates a CFD solver (RANS, OpenFOAM). The drag coefficient CD and the lift coefficient CL come from the predicted fields.

- **Data set:** [AirfRANS](https://github.com/Extrality/AirfRANS), task `scarce`: 200 cases in the training set, 200 in the validation set and 200 in the test set.
- **Goal:** good accuracy with few training cases and a small model.

## Results

Test set, 200 cases. The fields show the mean squared error, normalized with the statistics of the training set. CL and CD show the mean relative error. Lower is better.

| Model | ux | uy | p | νt | p on the surface | CL | CD |
|---|---|---|---|---|---|---|---|
| **MLP with second network (our best model)** | 0.0011 | 0.0012 | 0.0036 | 0.0080 | 0.021 | 0.067 | 0.32 |
| MLP without second network (our baseline) | 0.0034 | 0.0028 | 0.0088 | 0.0154 | 0.039 | 0.076 | 0.45 |
| [MARIO](https://arxiv.org/abs/2505.14704) (trained model of the authors, our evaluation) | 0.0014 | 0.0012 | 0.0029 | 0.0053 | 0.019 | 0.127 | 0.52 |
| [GLOBE](https://arxiv.org/abs/2511.15856) (values from the paper) | 0.0002 | 0.0001 | 0.0005 | – | 0.002 | – | – |
| MLP of the [AirfRANS paper](https://arxiv.org/abs/2212.07564) (values from the paper) | 0.0232 | 0.0181 | 0.0425 | 0.0620 | 0.121 | 0.200 | 4.54 |

- Our best model is near MARIO for the velocity and the pressure. MARIO is better for νt, and our model is better for CL and CD. GLOBE is much better for all fields that its paper gives.
- All models in the table use the 200 training cases of the task `scarce`. The training cost is very different: GLOBE used 32 H100 GPUs, our model uses one T4 GPU.
- For our models, the table shows one training run (seed 1). We selected it with the validation set. The result depends on the seed: the error of p is 0.0097, 0.0036 and 0.0073 for the seeds 0, 1 and 2.
- **No model in our evaluation predicts CD well.** The R² of CD is negative for our models and for MARIO.

## The best model

The model calculates each node separately. It has about 137,000 parameters and two parts:

1. **Main network** (77,000 parameters): reads the position, the distance to the surface (also as log10) and the surface normal of one node. It gives ux, uy, p and νt.
   It has 7 hidden layers with 128 neurons and the GELU activation, and 2 layers with 16 neurons between them.
2. **Second network** (60,000 parameters): reads the values that are the same for the complete case: the inlet velocity, the camber at 5 positions and the thickness of the airfoil.
   It gives one scale and one shift for each neuron of the 7 hidden layers. Thus, it adapts the main network to the case. The idea comes from MARIO.

The targets are divided by the inlet speed U∞ (p by U∞²). One training run has 1600 epochs and takes about 2.3 h on a T4 GPU.

## Current work

- Inputs from a panel method (`src/panel.py`): a fast potential flow solution gives a first approximation of the flow. The code is ready, the training run is not done.
- Weight decay for the second network, to decrease the overfitting.
- A better prediction of CD.

## Use

```
python src/prepare_data.py                   # convert the AirfRANS data in data/raw/AirfRANS/
python src/prepare_surface.py                # geometry of the surface for CD and CL
python src/reference_forces.py               # CD and CL of the reference solution
python src/train.py --run my_run --epochs 1600 --scale uinf --log-dist --activation gelu --width 128 --shape --second --seed 1
python src/evaluate.py --run my_run --split test --plots 0
```

`notebooks/colab_train.ipynb` does the training on Google Colab. `PLAN.md` contains all decisions and results.
