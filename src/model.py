"""Pointwise MLP surrogate model (same layout as the MLP in the code of the AirfRANS authors, about 20k parameters)."""
import torch.nn as nn


def norm_layer(kind, n):
    # The authors use track_running_stats=False: the layer uses the statistics of the nodes of the case in training and in evaluation.
    return nn.BatchNorm1d(n, track_running_stats=False) if kind == "batch" else nn.LayerNorm(n)


def mlp(sizes, norm=None):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b)] + ([norm_layer(norm, b)] if norm else []) + [nn.ReLU()]
    return layers + [nn.Linear(sizes[-2], sizes[-1])]  # No normalization and no activation after the last layer.


class PointwiseMLP(nn.Module):
    """Encoder 7-64-64-8, MLP 8-64-64-64-8 with normalization, decoder 8-64-64-4.

    norm="batch" (paper): the statistics come from the nodes of the case. Give the nodes of one case only per call.
    The prediction of a node then depends on the other nodes of the case.
    norm="layer": each node is independent.
    """

    def __init__(self, n_in=7, n_out=4, norm="batch"):
        super().__init__()
        self.net = nn.Sequential(
            *mlp([n_in, 64, 64, 8]),
            *mlp([8, 64, 64, 64, 8], norm=norm),
            *mlp([8, 64, 64, n_out]),
        )

    def forward(self, x):
        return self.net(x)
