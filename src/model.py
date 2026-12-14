"""Pointwise MLP surrogate model (layout of the MLP baseline in the AirfRANS paper, about 20k parameters)."""
import torch.nn as nn


def mlp(sizes, norm=False):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b)] + ([nn.LayerNorm(b)] if norm else []) + [nn.ReLU()]
    return layers[:-1]  # No activation after the last layer.


class PointwiseMLP(nn.Module):
    """Encoder 7-64-64-8, MLP 8-64-64-64-8 with layer norm, decoder 8-64-64-4. Each node is independent.

    The paper uses batch norm. With one case per batch, batch norm makes the prediction of a node depend on
    the statistics of the other nodes of the case, and eval mode then gives a much larger error.
    Layer norm normalizes each node by itself.
    """

    def __init__(self, n_in=7, n_out=4):
        super().__init__()
        self.net = nn.Sequential(
            *mlp([n_in, 64, 64, 8]), nn.ReLU(),
            *mlp([8, 64, 64, 64, 8], norm=True), nn.ReLU(),
            *mlp([8, 64, 64, n_out]),
        )

    def forward(self, x):
        return self.net(x)
