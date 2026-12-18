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
| **MLP with second network and panel method (our best model)** | 0.0006 | 0.0005 | 0.0006 | 0.0045 | 0.002 | 0.039 | 0.18 |
| MLP with second network | 0.0011 | 0.0012 | 0.0036 | 0.0080 | 0.021 | 0.067 | 0.32 |
| MLP (our baseline) | 0.0034 | 0.0028 | 0.0088 | 0.0154 | 0.039 | 0.076 | 0.45 |
| [MARIO](https://arxiv.org/abs/2505.14704) (trained model of the authors, our evaluation) | 0.0014 | 0.0012 | 0.0029 | 0.0053 | 0.019 | 0.127 | 0.52 |
| [GLOBE](https://arxiv.org/abs/2511.15856) (values from the paper) | 0.0002 | 0.0001 | 0.0005 | – | 0.002 | – | – |
| MLP of the [AirfRANS paper](https://arxiv.org/abs/2212.07564) (values from the paper) | 0.0232 | 0.0181 | 0.0425 | 0.0620 | 0.121 | 0.200 | 4.54 |

- Our best model is better than MARIO for all values in the table. The comparison is not fully equal: our model gets a potential flow solution as an input, MARIO does not.
- Our best model is near GLOBE for the pressure. GLOBE is 2 to 4 times better for the velocity. Its paper does not give νt, CL and CD.
- All models in the table use the 200 training cases of the task `scarce`. The training cost is very different: GLOBE used 32 H100 GPUs, our model uses one T4 GPU.
- For our models, the table shows one training run (seed 1). We selected the best model with the validation set. The runs of the best model with other seeds are not done.
  The result of the model without the panel method depends on the seed: the error of p is 0.0097, 0.0036 and 0.0073 for the seeds 0, 1 and 2.
- CD is the most difficult value. Our best model is the first with a positive R² of CD (0.29). The R² is negative for our other models and for MARIO.

## The best model

Before the training, a panel method (`src/panel.py`) calculates the potential flow of each case: the flow without viscosity, from the surface and the inlet velocity only.
This is a fast first approximation. The model gets it as an input and learns the remaining part, for example the boundary layer and the wake.

The model calculates each node separately. It has about 138,000 parameters and two parts:

1. **Main network** (77,000 parameters): reads the position, the distance to the surface (also as log10) and the surface normal of one node, and the velocity and the pressure of the potential flow at this node. It gives ux, uy, p and νt.
   It has 7 hidden layers with 128 neurons and the GELU activation, and 2 layers with 16 neurons between them.
2. **Second network** (60,000 parameters): reads the values that are the same for the complete case: the inlet velocity, the camber at 5 positions, the thickness of the airfoil and the CL of the potential flow.
   It gives one scale and one shift for each neuron of the 7 hidden layers. Thus, it adapts the main network to the case. The idea comes from MARIO.

The targets are divided by the inlet speed U∞ (p by U∞²). One training run has 1600 epochs and takes about 2.3 h on a T4 GPU.

## Current work

- Boundary layer inputs: an integral method calculates the momentum thickness of the boundary layer from the potential flow. The code is ready, the training run is not done.
- Weight decay for the second network together with the panel method.
- More seeds for the best model.
- A better prediction of CD.

## Use

```
python src/prepare_data.py                   # convert the AirfRANS data in data/raw/AirfRANS/
python src/prepare_surface.py                # geometry of the surface for CD and CL
python src/reference_forces.py               # CD and CL of the reference solution
python src/panel.py                          # potential flow and boundary layer of each case
python src/train.py --run my_run --epochs 1600 --scale uinf --log-dist --activation gelu --width 128 --shape --second --panel --seed 1
python src/evaluate.py --run my_run --split test --plots 0
```

`notebooks/colab_train.ipynb` does the training on Google Colab.
