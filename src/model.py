"""Pointwise MLP surrogate model (default: same layout as the MLP in the code of the AirfRANS authors, about 20k parameters)."""
import torch
import torch.nn as nn

from data import case_columns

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

    case_cols: columns of the inputs that are constant in one case (idea of MARIO, Catalani et al. 2025).
    The main network does not read them. A small second network reads them and gives one scale and one shift for each hidden neuron:
    act((1 + scale) * h + shift). This is after the normalization, because batch norm removes a constant value per case.
    All scales and shifts are 0 at the start. Give the nodes of one case only per call.

    fourier_cols, fourier_sigma: add sin(2 pi B v) and cos(2 pi B v) of these normalized inputs v to the inputs (idea of MARIO).
    B: 64 random frequency vectors (normal distribution with the standard deviation fourier_sigma). The training does not change them.
    """

    def __init__(self, n_in=7, n_out=4, norm="batch", width=64, activation="relu", case_cols=None, second_width=32,
                 fourier_cols=None, fourier_sigma=1.0):
        super().__init__()
        w, z, act = width, width // 8, ACTIVATIONS[activation]
        self.case_cols = case_cols
        self.node_cols = [i for i in range(n_in) if i not in (case_cols or [])]
        self.fourier_cols = fourier_cols
        if fourier_cols:
            self.register_buffer("frequencies", fourier_sigma * torch.randn(len(fourier_cols), 64))
        n_in = len(self.node_cols) + (128 if fourier_cols else 0)
        self.net = nn.Sequential(
            *mlp([n_in, w, w, z], act),
            *mlp([z, w, w, w, z], act, norm=norm),
            *mlp([z, w, w, n_out], act),
        )

        if case_cols:
            self.hidden = sum(isinstance(m, act) for m in self.net)
            self.second = nn.Sequential(*mlp([len(case_cols), second_width, second_width, 2 * w * self.hidden], act))
            nn.init.zeros_(self.second[-1].weight)
            nn.init.zeros_(self.second[-1].bias)

    def forward(self, x):
        h = x[:, self.node_cols]
        if self.fourier_cols:
            angle = 2 * torch.pi * x[:, self.fourier_cols] @ self.frequencies
            h = torch.cat([h, angle.sin(), angle.cos()], 1)
        if not self.case_cols:
            return self.net(h)
        mod = iter(self.second(x[0, self.case_cols]).view(self.hidden, 2, -1))
        for m in self.net:
            if not isinstance(m, (nn.Linear, nn.BatchNorm1d, nn.LayerNorm)):  # Before each activation function.
                scale, shift = next(mod)
                h = (1 + scale) * h + shift
            h = m(h)
        return h


def build_model(cfg, n_in):
    """Make the model from the config of a run. Old configs do not have all options."""
    cols = case_columns(n_in, cfg.get("shape", False), cfg.get("panel", False), cfg.get("boundary_layer", False))
    sigma = cfg.get("fourier", 0.0)
    return PointwiseMLP(n_in=n_in, norm=cfg["norm"], width=cfg.get("width", 64), activation=cfg.get("activation", "relu"),
                        case_cols=cols if cfg.get("second") else None,
                        fourier_cols=[i for i in range(n_in) if i not in cols] if sigma else None, fourier_sigma=sigma)


if __name__ == "__main__":  # Self-check of the second network and of the Fourier features.
    torch.manual_seed(0)
    x = torch.randn(50, 14)
    cols = [2, 3, 8, 9, 10, 11, 12, 13]
    x[:, cols] = x[0, cols]
    model = PointwiseMLP(n_in=14, width=128, activation="gelu", case_cols=cols)
    assert torch.allclose(model(x), model.net(x[:, model.node_cols]))  # No effect at the start.
    nn.init.normal_(model.second[-1].weight, std=0.01)
    x2 = x.clone()
    x2[:, 13] += 1
    assert (model(x) - model(x2)).abs().max() > 1e-4  # The shape has an effect, batch norm does not remove it.
    f = build_model({"norm": "batch", "width": 128, "activation": "gelu", "fourier": 0.25}, 8)
    assert f.fourier_cols == [0, 1, 4, 5, 6, 7] and f.net[0].in_features == 8 + 128 and f(x[:, :8]).shape == (50, 4)
    p = build_model({"norm": "batch", "width": 128, "activation": "gelu", "shape": True, "second": True, "panel": True}, 18)
    assert p.node_cols == [0, 1, 4, 5, 6, 7, 8, 9, 10] and p.case_cols == [2, 3, *range(11, 18)]
    b = build_model({"norm": "batch", "width": 128, "activation": "gelu", "shape": True, "second": True, "panel": True, "boundary_layer": True}, 22)
    assert b.node_cols == [0, 1, *range(4, 13)] and b.case_cols == [2, 3, *range(13, 22)]
    assert "frequencies" in f.state_dict() and not f.frequencies.requires_grad
    print("ok,", sum(p.numel() for p in model.parameters()), "parameters with the second network,", sum(p.numel() for p in f.parameters()), "with Fourier features")
