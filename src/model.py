"""Pointwise MLP surrogate model (default: same layout as the MLP in the code of the AirfRANS authors, about 20k parameters)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import NU, case_columns

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}


def norm_layer(kind, n):
    # The authors use track_running_stats=False: the layer uses the statistics of the nodes of the case in training and in evaluation.
    return nn.BatchNorm1d(n, track_running_stats=False) if kind == "batch" else nn.LayerNorm(n)


def mlp(sizes, act, norm=None, dropout=0.0):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b)] + ([norm_layer(norm, b)] if norm else []) + [act()] + ([nn.Dropout(dropout)] if dropout else [])
    return layers + [nn.Linear(sizes[-2], sizes[-1])]  # No normalization and no activation after the last layer.


def part_influence(xy, parts):
    """Return the velocity at the points xy from each part with the source strength 1, along the part and normal to it: two (n, parts) tensors.

    These are the formulas of src/panel.py (influence) with two changes for long parts with different strengths:
    the velocity has a limit at the ends of a part, and the normal velocity changes smoothly across the wake.
    """
    a, d, wake = parts[:, :2], parts[:, 2:4] - parts[:, :2], parts[:, 4] > 0
    length = d.norm(dim=1)
    t = d / length[:, None]
    n = torch.stack([-t[:, 1], t[:, 0]], 1)
    along, up = xy @ t.T - (a * t).sum(1), xy @ n.T - (a * n).sum(1)
    # All nodes are outside of the airfoil, but a straight part can be a little outside of a concave surface.
    near = ~wake & (along > 0) & (along < length) & (up.abs() < 0.02 * length)
    up = torch.where(near, up.abs() + 1e-9, up)
    e = (0.1 * length) ** 2
    u = torch.log((along ** 2 + up ** 2 + e) / ((along - length) ** 2 + up ** 2 + e)) / (4 * torch.pi)
    w = (torch.atan2(up, along - length) - torch.atan2(up, along)) / (2 * torch.pi)
    return u, torch.where(wake, w * up.abs() / (up ** 2 + 0.01 ** 2).sqrt(), w)


class ResidualBlock(nn.Module):
    """h + linear(act(film(norm(linear(h))))). film: the scale and the shift of the second network."""

    def __init__(self, w, act, norm):
        super().__init__()
        self.first, self.norm, self.act, self.last = nn.Linear(w, w), norm_layer(norm, w), act(), nn.Linear(w, w)

    def forward(self, h, film):
        return h + self.last(self.act(film(self.norm(self.first(h)))))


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

    correction: column of the potential flow (ux, uy, p) in the inputs, only with case_cols. A third network reads the values of each part of the surface
    and of the wake (parts of src/panel.py) and the values of the case. It gives one source strength and one vortex strength for each part.
    The formulas of the panel method give the extra velocity and the change of p at each node: 3 more inputs of the main network. They are 0 at the start.
    Set in_mean and in_std (statistics of the inputs), because the formulas need the position in m.

    surface: surface encoder, only with case_cols. Give the 10 values of data.surface_tokens of each part as the second argument of forward.
    The parts and the values of the case go through 2 attention layers: each part gets information from all other parts.
    Then each node reads all parts with attention (4 heads). A term -beta * log(distance + 1 mm) per head prefers the near parts,
    as the influence of a source decreases with the distance. This gives 16 more inputs of the main network,
    and the mean of the parts is an additional input of the second network. Both are 0 at the start.
    Set in_mean and in_std, because the distance needs the position in m.

    residual: only with case_cols. The encoder and the middle part become n_in-w and 4 residual blocks of the width w.
    There is no layer with w/8 values. The decoder is w-w-w-4.
    nut_first: only with case_cols. A decoder of its own predicts nut first. The decoder of the other outputs reads this nut as one more input.
    gate: column of p of the potential flow in the inputs. The output p is r + sigmoid(g) * p of the potential flow. The model predicts r and g
    at each node. Set gate_scale and gate_shift: they change the normalized input to the normalization of the target.
    rule: column of log10(CD) in the inputs. The model predicts r, and nut / U_inf = r * (CD / typical CD of the training set) ^ n for each case.
    CD sets the momentum thickness of the wake, theta = CD / 2, and thus the level of nut. Set rule_power and rule_shift for the normalized values.
    nut_log: the model predicts ln(1 + nut / nu) with the mean 0 and the standard deviation 1, as GLOBE (Sharpe 2025). A very high nut then has less weight in the loss.
    With rule, the model predicts the logarithm of r / nu, and forward changes it to the logarithm of nut / nu.
    CAUTION: In the training mode, forward returns this logarithm. In the evaluation mode, forward returns the usual normalized nut.
    Set log_stats (mean and standard deviation of nut / U_inf, then of the logarithm) and u_stats (mean, then standard deviation of the 2 inputs of U_inf).
    second_dropout: part of the hidden values of the second network that is 0 in a training step. Each case gets its own random selection.
    """

    def __init__(self, n_in=7, n_out=4, norm="batch", width=64, activation="relu", case_cols=None, second_width=32,
                 fourier_cols=None, fourier_sigma=1.0, correction=None, surface=False, residual=False, nut_first=False, gate=None, rule=None, nut_log=False, second_dropout=0.0):
        super().__init__()
        w, z, act = width, width // 8, ACTIVATIONS[activation]
        self.case_cols = case_cols
        self.node_cols = [i for i in range(n_in) if i not in (case_cols or [])]
        self.fourier_cols = fourier_cols
        if fourier_cols:
            self.register_buffer("frequencies", fourier_sigma * torch.randn(len(fourier_cols), 64))
        self.correction, self.surface = correction, surface
        if correction or surface:
            self.register_buffer("in_mean", torch.zeros(n_in))
            self.register_buffer("in_std", torch.ones(n_in))
        n_in = len(self.node_cols) + (128 if fourier_cols else 0) + (3 if correction else 0) + (16 if surface else 0)
        assert case_cols or not (residual or nut_first), "residual and nut_first need the second network"
        self.nut_first, self.gate, self.rule = nut_first, gate, rule
        if rule is not None:
            self.register_buffer("rule_power", torch.zeros(()))
            self.register_buffer("rule_shift", torch.zeros(()))
        self.nut_log = nut_log
        if nut_log:
            self.register_buffer("log_stats", torch.tensor([0.0, 1.0, 0.0, 1.0]))
            self.register_buffer("u_stats", torch.zeros(2, 2))
        if gate is not None:
            self.register_buffer("gate_scale", torch.ones(()))
            self.register_buffer("gate_shift", torch.zeros(()))
        if residual:
            z, trunk = w, [nn.Linear(n_in, w), act(), *(ResidualBlock(w, act, norm) for _ in range(4))]
        else:
            trunk = [*mlp([n_in, w, w, z], act), *mlp([z, w, w, w, z], act, norm=norm)]
        self.trunk = len(trunk)  # Number of layers before the decoder.
        self.net = nn.Sequential(*trunk, *mlp([z + nut_first, w, w, n_out - nut_first + (gate is not None)], act))
        if nut_first:
            self.nut = nn.Sequential(*mlp([z, w, w, 1], act))

        if case_cols:
            self.hidden = sum(isinstance(m, (act, ResidualBlock)) for m in [*self.net, *(self.nut if nut_first else [])])
            self.second = nn.Sequential(*mlp([len(case_cols) + (64 if surface else 0), second_width, second_width, 2 * w * self.hidden], act, dropout=second_dropout))
            nn.init.zeros_(self.second[-1].weight)
            nn.init.zeros_(self.second[-1].bias)
        if correction:
            self.strength = nn.Sequential(*mlp([7 + len(case_cols), 64, 64, 2], act))
            nn.init.zeros_(self.strength[-1].weight)
            nn.init.zeros_(self.strength[-1].bias)
        if surface:
            d = 64
            self.token_in = nn.Linear(10 + len(case_cols), d)
            self.panel_layers = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True),
                                                      2, enable_nested_tensor=False)
            self.query, self.key, self.value = nn.Linear(len(self.node_cols), d), nn.Linear(d, d), nn.Linear(d, d)
            self.decay = nn.Parameter(torch.full((4,), 0.5413))  # softplus(0.5413) = 1: the weight decreases with 1 / distance at the start.
            self.read = nn.Linear(d, 16)
            nn.init.zeros_(self.read.weight)
            nn.init.zeros_(self.read.bias)

    def strengths(self, x, parts):
        """Return the source strength and the vortex strength of each part, divided by U_inf.

        The limit is 0.1: the displacement of a boundary layer needs about 0.05. Without a limit, the training gave values above 1.
        """
        return 0.1 * torch.tanh(self.strength(torch.cat([parts[:, 5:], x[:1, self.case_cols].expand(len(parts), -1)], 1)))

    def extra_flow(self, x, parts):
        """Return the normalized change of ux, uy and p of the potential flow from the learned strengths."""
        with torch.no_grad():
            u, w = part_influence(x[:, :2] * self.in_std[:2] + self.in_mean[:2], parts)
        source, vortex = self.strengths(x, parts).T
        t = F.normalize(parts[:, 2:4] - parts[:, :2], dim=1)
        n = torch.stack([-t[:, 1], t[:, 0]], 1)
        dv = u @ (source[:, None] * t - vortex[:, None] * n) + w @ (vortex[:, None] * t + source[:, None] * n)
        c = slice(self.correction, self.correction + 2)
        v = x[:, c] * self.in_std[c] + self.in_mean[c]
        dp = -(v * dv).sum(1, keepdim=True) - 0.5 * (dv ** 2).sum(1, keepdim=True)  # Bernoulli equation.
        return torch.cat([dv, dp], 1) / self.in_std[self.correction:self.correction + 3]

    def read_surface(self, x, tokens):
        """Return the information of the surface for each node (n, 16) and the mean of the parts after the attention layers (64)."""
        t = self.token_in(torch.cat([tokens, x[:1, self.case_cols].expand(len(tokens), -1)], 1))
        t = self.panel_layers(t.unsqueeze(0))[0]
        k, v = self.key(t).view(len(t), 4, -1), self.value(t).view(len(t), 4, -1)
        xy, beta = x[:, :2] * self.in_std[:2] + self.in_mean[:2], F.softplus(self.decay)[:, None]
        out = []
        for i in range(0, len(x), 32768):  # Chunks limit the memory in the evaluation with all nodes of a case.
            q = self.query(x[i:i + 32768, self.node_cols]).view(-1, 4, k.shape[2])
            logit = torch.einsum("nhd,phd->nhp", q, k) / k.shape[2] ** 0.5 - beta * torch.log(torch.cdist(xy[i:i + 32768], tokens[:, :2]) + 1e-3)[:, None]
            out.append(torch.einsum("nhp,phd->nhd", logit.softmax(-1), v).reshape(len(q), -1))
        return self.read(torch.cat(out)), t.mean(0)

    def add_panel_p(self, x, out):
        """Return ux, uy, p, ... with p = r + sigmoid(g) * p of the potential flow. g is the last column of out. The gate is 0.95 at the start (g = 0)."""
        if self.gate is None:
            return out
        p = out[:, 2] + torch.sigmoid(out[:, -1] + 3) * (self.gate_scale * x[:, self.gate] + self.gate_shift)
        return torch.cat([out[:, :2], p[:, None], out[:, 3:-1]], 1)

    def add_nut_rule(self, x, out):
        """Return the outputs with nut = f * r in physical units. f is 1 for a case with the mean log10(CD) of the training set."""
        if self.rule is None:
            return out
        f = torch.exp(self.rule_power * x[:, self.rule])
        if self.nut_log:  # ln(1 + f * r / nu) from ln(1 + r / nu). A value below 0 has no meaning: use a straight line there, so that the result is finite.
            log_m, log_s = self.log_stats[2:]
            r = out[:, 3] * log_s + log_m
            r = torch.where(r > 0, torch.log1p(f * torch.expm1(r.clamp(min=0))), f * r)
            return torch.cat([out[:, :3], ((r - log_m) / log_s)[:, None], out[:, 4:]], 1)
        return torch.cat([out[:, :3], (f * out[:, 3] + (f - 1) * self.rule_shift)[:, None], out[:, 4:]], 1)

    def speed(self, x):
        """Return U_inf in m/s of each node from the normalized inputs 2 and 3."""
        return (x[:, 2:4] * self.u_stats[1] + self.u_stats[0]).norm(dim=1)

    def to_log(self, x, nut):
        """Return the normalized ln(1 + nut / nu). nut: normalized nut / U_inf."""
        m, s, log_m, log_s = self.log_stats
        return (torch.log1p(((nut * s + m) * self.speed(x) / NU).clamp(min=0)) - log_m) / log_s

    def from_log(self, x, log):
        """Return the normalized nut / U_inf. This is the inverse of to_log."""
        m, s, log_m, log_s = self.log_stats
        return (torch.expm1(log * log_s + log_m) * NU / self.speed(x) - m) / s

    def forward(self, x, parts=None, cases=1):
        """Return the normalized outputs, see predict_raw for the arguments."""
        out = self.add_nut_rule(x, self.add_panel_p(x, self.predict_raw(x, parts, cases)))
        if self.nut_log and not self.training:
            out = torch.cat([out[:, :3], self.from_log(x, out[:, 3])[:, None], out[:, 4:]], 1)
        return out

    def predict_raw(self, x, parts, cases):
        """cases: number of cases in x. Each case has the same number of nodes, and the nodes of one case are together. More than 1 only with case_cols."""
        h = x[:, self.node_cols]
        if self.correction:
            h = torch.cat([h, self.extra_flow(x, parts)], 1)
        pooled = None
        if self.surface:
            s, pooled = self.read_surface(x, parts)
            h = torch.cat([h, s], 1)
        if self.fourier_cols:
            angle = 2 * torch.pi * x[:, self.fourier_cols] @ self.frequencies
            h = torch.cat([h, angle.sin(), angle.cos()], 1)
        if not self.case_cols:
            return self.net(h)
        c = x[::len(x) // cases, self.case_cols] if pooled is None else torch.cat([x[0, self.case_cols], pooled])[None]
        mod = iter(self.second(c).view(cases, self.hidden, 2, -1).unbind(1))

        def film(h):
            scale, shift = next(mod).unbind(1)  # (cases, w) each.
            return ((1 + scale[:, None]) * h.view(cases, -1, h.shape[1]) + shift[:, None]).flatten(0, 1)

        def run(layers, h):
            for m in layers:
                if isinstance(m, ResidualBlock):
                    h = m(h, film)
                else:  # Scale and shift before each activation function.
                    h = m(h if isinstance(m, (nn.Linear, nn.BatchNorm1d, nn.LayerNorm)) else film(h))
            return h

        h = run(self.net[:self.trunk], h)
        if not self.nut_first:
            return run(self.net[self.trunk:], h)
        nut = run(self.nut, h)
        out = run(self.net[self.trunk:], torch.cat([h, nut], 1))
        return torch.cat([out[:, :3], nut, out[:, 3:]], 1)


def build_model(cfg, n_in):
    """Make the model from the config of a run. Old configs do not have all options."""
    cols = case_columns(n_in, cfg.get("shape", False), cfg.get("panel", False), cfg.get("boundary_layer", False), cfg.get("neuralfoil", False), cfg.get("first_field", ""))
    sigma = cfg.get("fourier", 0.0)
    return PointwiseMLP(n_in=n_in, n_out=7 if cfg.get("extra_targets") else 4, norm=cfg["norm"], width=cfg.get("width", 64), activation=cfg.get("activation", "relu"),
                        case_cols=cols if cfg.get("second") else None,
                        fourier_cols=[i for i in range(n_in) if i not in cols] if sigma else None, fourier_sigma=sigma,
                        correction=7 + cfg.get("log_dist", False) if cfg.get("panel_correction") else None, surface=cfg.get("surface", False),
                        residual=cfg.get("residual", False), nut_first=cfg.get("nut_first", False),
                        gate=9 + cfg.get("log_dist", False) if cfg.get("panel_p") else None,
                        rule=n_in - (5 if cfg["first_field"].startswith("layer") else 1) if cfg.get("nut_rule") else None, nut_log=cfg.get("nut_log", False), second_dropout=cfg.get("second_dropout", 0.0))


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
    c = build_model({"norm": "batch", "width": 128, "activation": "gelu", "shape": True, "second": True, "panel": True, "body": True}, 22)
    assert c.node_cols == [0, 1, *range(4, 15)] and c.case_cols == [2, 3, *range(15, 22)]
    e = build_model({"norm": "batch", "width": 128, "activation": "gelu", "shape": True, "second": True, "panel": True, "neuralfoil": True}, 22)
    assert e.node_cols == [0, 1, *range(4, 11)] and e.case_cols == [2, 3, *range(11, 22)]
    d = build_model({"norm": "batch", "width": 128, "activation": "gelu", "shape": True, "second": True, "panel": True, "neuralfoil": True, "first_field": "lift"}, 27)
    assert d.node_cols == [0, 1, *range(4, 14)] and d.case_cols == [2, 3, *range(14, 27)]
    # A circle of parts with the source strength 1 gives the velocity 1 / r outside (radius 1). With the vortex strength 1 it turns clockwise. The check uses 0.05.
    g = build_model({"norm": "batch", "width": 128, "activation": "gelu", "log_dist": True, "shape": True, "second": True, "panel": True, "panel_correction": True}, 18)
    z = -torch.linspace(0, 2 * torch.pi, 201)
    z = torch.stack([z.cos(), z.sin()], 1)
    parts = torch.cat([z[:-1], z[1:], torch.zeros(200, 8)], 1)
    q = torch.zeros(3, 18)
    q[:, :2], q[:, 8] = torch.tensor([[2.0, 0], [0, 3], [-1.5, 0]]), 1.0
    assert (g.extra_flow(q, parts) == 0).all()
    for k, exact in ((0, [[0.5, 0], [0, 1 / 3], [-1 / 1.5, 0]]), (1, [[0, -0.5], [1 / 3, 0], [0, 1 / 1.5]])):
        g.strength[-1].bias.data = torch.atanh(torch.tensor(0.5)) * torch.eye(2)[k]  # Strength 0.05.
        dv, exact = g.extra_flow(q, parts), 0.05 * torch.tensor(exact)
        assert (dv[:, :2] - exact).abs().max() < 1e-4 and (dv[:, 2] + exact[:, 0] + 0.5 * (exact ** 2).sum(1)).abs().max() < 2e-4, (k, dv)
    assert "frequencies" in f.state_dict() and not f.frequencies.requires_grad
    # Surface encoder: no effect at the start; after a change of the read layer, the nodes depend on the parts; chunks give the same values.
    m = build_model({"norm": "layer", "width": 128, "activation": "gelu", "log_dist": True, "shape": True, "second": True, "panel": True, "surface": True}, 18)
    tok, xs = torch.randn(88, 10), torch.randn(40000, 18)
    xs[:, m.case_cols] = xs[0, m.case_cols]
    base = m.net(torch.cat([xs[:, m.node_cols], torch.zeros(40000, 16)], 1))
    assert torch.allclose(m(xs, tok), base)
    nn.init.normal_(m.read.weight, std=0.1)
    tok2 = tok.clone()
    tok2[5, 4] += 1
    assert (m(xs, tok) - m(xs, tok2)).abs().max() > 1e-5
    with torch.no_grad():
        assert torch.allclose(m.read_surface(xs, tok)[0][32768:], m.read_surface(xs[32768:], tok)[0], atol=1e-5)
    # Mixed cases, residual blocks, nut first and the gate: the nodes of 3 cases together give the same values as each case alone.
    new = {"norm": "layer", "width": 64, "activation": "gelu", "log_dist": True, "shape": True, "second": True, "panel": True}
    xc = torch.randn(3, 20, 18)
    for o in ({}, {"residual": True}, {"panel_p": True}, {"nut_first": True}, {"residual": True, "panel_p": True, "nut_first": True, "extra_targets": 0.25}):
        k = build_model({**new, **o}, 18)
        xc[:, :, k.case_cols] = xc[:, :1, k.case_cols]
        nn.init.normal_(k.second[-1].weight, std=0.05)
        together, alone = k(xc.flatten(0, 1), cases=3), torch.cat([k(v) for v in xc])
        assert together.shape == (60, 7 if "extra_targets" in o else 4) and torch.allclose(together, alone, atol=1e-5), o
        assert (k(xc[0]) - k(torch.where(torch.arange(18) == 17, xc[0] + 1, xc[0]))).abs().max() > 1e-4  # The values of the case have an effect.
    # Dropout: it changes the prediction in the training only, and the cases get different selections.
    k = build_model({**new, "second_dropout": 0.5}, 18)
    nn.init.normal_(k.second[-1].weight, std=0.05)
    two = xc[:1].expand(2, -1, -1).flatten(0, 1)
    a, b = k(two, cases=2).chunk(2)
    assert (a - b).abs().max() > 1e-4
    k.eval()
    a, b = k(two, cases=2).chunk(2)
    assert torch.allclose(a, b, atol=1e-6)
    k = build_model({**new, "panel_p": True}, 18)
    nn.init.zeros_(k.net[-1].weight)
    nn.init.zeros_(k.net[-1].bias)
    k.gate_scale.fill_(2.0)
    k.gate_shift.fill_(1.0)
    assert k.gate == 10 and torch.allclose(k(xc[0])[:, 2], torch.sigmoid(torch.tensor(3.0)) * (2 * xc[0, :, 10] + 1))  # r = g = 0: p of the potential flow.
    # nut rule: the column of CD, no effect at the mean CD, and the same result as the formula in physical units.
    assert build_model({**new, "first_field": "numbers_physics", "nut_rule": 1.7}, 20).rule == 19
    k = build_model({**new, "first_field": "layer_physics", "nut_rule": 1.7, "panel_p": True}, 24)
    xr, (m, s, sc) = torch.randn(20, 24), (2e-4, 5e-4, 0.15)  # Mean and standard deviation of nut / U_inf, standard deviation of log10(CD).
    k.rule_power.fill_(1.7 * math.log(10) * sc)
    k.rule_shift.fill_(m / s)
    xr[:, k.case_cols] = xr[0, k.case_cols]
    for z in (0.0, 2.0):
        xr[:, 19] = z
        ruled, rule, k.rule = k(xr), k.rule, None
        free, k.rule = k(xr), rule
        assert rule == 19 and torch.equal(ruled[:, :3], free[:, :3])
        assert torch.allclose(ruled[:, 3] * s + m, (free[:, 3] * s + m) * 10 ** (1.7 * z * sc), rtol=1e-4, atol=1e-8)
    # Logarithm of nut: the evaluation mode gives the inverse of to_log, and the values agree with the formula in physical units.
    k = build_model({**new, "nut_log": True}, 18)
    k.log_stats.copy_(torch.tensor([m, s, 2.0, 1.5]))
    k.u_stats.copy_(torch.tensor([[60.0, 0.0], [15.0, 5.0]]))
    xl, nut = xc[0].double(), torch.rand(20).double() * 1e-3  # nut / U_inf in m.
    k.double()
    log, speed = k.to_log(xl, (nut - m) / s), torch.hypot(60 + 15 * xl[:, 2], 5 * xl[:, 3])
    assert torch.allclose(log * 1.5 + 2, torch.log(1 + nut * speed / NU), rtol=1e-4) and torch.allclose(k.from_log(xl, log), (nut - m) / s, atol=1e-6)
    a, b = k.train()(xl), k.eval()(xl)
    assert torch.equal(a[:, :3], b[:, :3]) and torch.allclose(k.from_log(xl, a[:, 3]), b[:, 3])
    # nut rule + logarithm of nut: nut / nu changes by the factor of the rule, also in the training mode.
    k = build_model({**new, "first_field": "layer_physics", "nut_rule": 1.7, "nut_log": True}, 24)
    k.log_stats.copy_(torch.tensor([m, s, 2.0, 1.5]))
    k.u_stats.copy_(torch.tensor([[60.0, 0.0], [15.0, 5.0]]))
    k.rule_power.fill_(1.7 * math.log(10) * sc)
    k.double()
    for z in (-2.0, 0.0, 2.0):
        xr[:, 19] = z
        for mode in (k.train(), k.eval()):
            ruled, rule, k.rule = mode(xr.double()), k.rule, None
            free, k.rule = mode(xr.double()), rule
            a, b = ((torch.expm1(v[:, 3] * 1.5 + 2) if k.training else v[:, 3] * s + m) for v in (ruled, free))
            assert (b > 0).all() and torch.allclose(a, b * 10 ** (1.7 * z * sc), rtol=1e-4) and torch.equal(ruled[:, :3], free[:, :3])
    print("ok,", sum(p.numel() for p in model.parameters()), "parameters with the second network,", sum(p.numel() for p in f.parameters()), "with Fourier features")
