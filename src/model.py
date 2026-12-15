"""Pointwise MLP surrogate model (default: same layout as the MLP in the code of the AirfRANS authors, about 20k parameters)."""
import torch.nn as nn

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}


def norm_layer(kind, n):
    # The authors use track_running_stats=False: the layer uses the statistics of the nodes of the case in training and in evaluation.
    return nn.BatchNorm1d(n, track_running_stats=False) if kind == "batch" else nn.LayerNorm(n)


def mlp(sizes, act, norm=None):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b)] + ([norm_layer(norm, b)] if norm else []) + [act()]
    return layers + [nn.Linear(sizes[-2], sizes[-1])]  # No normalization and no activation after the last layer.


class PointwiseMLP(nn.Module):
    """Encoder 7-w-w-w/8, MLP w/8-w-w-w-w/8 with normalization, decoder w/8-w-w-4. The paper uses w = 64 and ReLU.

    norm="batch" (paper): the statistics come from the nodes of the case. Give the nodes of one case only per call.
    The prediction of a node then depends on the other nodes of the case.
    norm="layer": each node is independent.
    """

    def __init__(self, n_in=7, n_out=4, norm="batch", width=64, activation="relu"):
        super().__init__()
        w, z, act = width, width // 8, ACTIVATIONS[activation]
        self.net = nn.Sequential(
            *mlp([n_in, w, w, z], act),
            *mlp([z, w, w, w, z], act, norm=norm),
            *mlp([z, w, w, n_out], act),
        )

    def forward(self, x):
        return self.net(x)
