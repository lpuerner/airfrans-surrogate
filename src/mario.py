"""Predict with the trained MARIO models of the authors (Catalani et al. 2025, https://github.com/giovannicatalani/MARIO).

Necessary files in data/external/mario/: models.py and conditioning.py (folder src/ of the MARIO repository),
model.pt (airfrans_task/asset/flow/) and best_inr.pt (airfrans_task/asset/sdf/).
For Google Colab, python src/pack_data.py --mario packs these files and the complete meshes of the test set.
The run folder needs a config.json with {"model": "mario", "task": "scarce"} and the stats.json of one of our runs.
The authors used the official training set of the task scarce (without 1 outlier) to train, and the test set to select the checkpoint.
CAUTION: Their result on the test set is thus not independent and can be too good. The result on our validation set is independent.
"""
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
import torch

from data import RAW

FOLDER = Path(__file__).resolve().parent.parent / "data/external/mario"
FIELDS = ["Velocity-x", "Velocity-y", "Pressure", "Turbulent-viscosity"]


def load_file(path):
    """Read a checkpoint in the safe mode of PyTorch. Empty classes replace the classes of the config (omegaconf), which we do not use."""
    stub = [(type(n.split(".")[-1], (), {}), n) for n in
            ("omegaconf.dictconfig.DictConfig", "omegaconf.listconfig.ListConfig", "omegaconf.base.ContainerMetadata",
             "omegaconf.base.Metadata", "omegaconf.nodes.AnyNode")]
    multi = np._core.multiarray
    # New versions of PyTorch fill only a normal dict in the safe mode. Make a normal dict for each defaultdict.
    safe = [dict, list, int, (lambda *_: {}, "collections.defaultdict"), (Any, "typing.Any"),
            np.ndarray, np.dtype, (multi._reconstruct, "numpy.core.multiarray._reconstruct"), (multi.scalar, "numpy.core.multiarray.scalar"),
            type(np.dtype(np.float32)), type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(stub + safe):
        return torch.load(path, map_location="cpu", weights_only=True)


def full_mesh(name):
    """Return x, y and the distance to the surface of the complete mesh. MARIO uses it, our processed files contain a cropped mesh."""
    file = FOLDER / "mesh" / f"{name}.npy"  # From src/pack_data.py --mario. The raw data is not on Google Colab.
    if file.exists():
        return np.load(file)
    m = pv.read(RAW / name / f"{name}_internal.vtu")
    return np.column_stack([m.points[:, :2], np.abs(m.point_data["implicit_distance"])])


def scaled(v, lo, width):
    return 2 * (v - lo) / width - 1


def load_mario(folder=FOLDER):
    """Return predict(name, inputs). It gives ux, uy, p, nut of all nodes of one case in physical units."""
    sys.path.insert(0, str(folder))
    from models import ModulatedFourierFeatures, MultiScaleModulatedFourierFeatures

    sdf, flow = load_file(folder / "best_inr.pt"), load_file(folder / "model.pt")
    shape_net = ModulatedFourierFeatures(input_dim=2, output_dim=1, num_frequencies=32, latent_dim=8, width=256, depth=5, depth_hnn=1,
                                         frequency_embedding="gaussian", scale=0.5)
    shape_net.load_state_dict(sdf["inr_in"])
    net = MultiScaleModulatedFourierFeatures(input_dim=6, output_dim=4, num_frequencies=64, latent_dim=10, width=256, depth=6, depth_hnn=4,
                                             scales=[0.5], scalar_out_dim=0)
    net.load_state_dict(flow["inr_in"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for m in (shape_net, net):
        m.eval().requires_grad_(False).to(dev)
    cs, c = sdf["coef_norm"], flow["coef_norm"]
    mean, std = (np.array([c["output"][k][f] for f in FIELDS]) for k in ("mean", "std"))

    def shape_code(x, d):
        """Find the 8 numbers that describe the shape: 3 gradient steps from 0 on the error of the distance field."""
        lo, hi = cs["pos_norm"]["min"], cs["pos_norm"]["max"]
        xy = torch.tensor(scaled(x, lo, hi - lo), dtype=torch.float32, device=dev)
        d = torch.tensor((d[:, None] - cs["mean"]) / cs["std"], dtype=torch.float32, device=dev)
        z = torch.zeros(1, 8, device=dev)
        for _ in range(3):
            z.requires_grad_(True)
            loss = ((shape_net.modulated_forward(xy, z) - d) ** 2).mean()
            z = (z - sdf["alpha_in"].to(dev) * torch.autograd.grad(loss, z)[0]).detach()
        return z.cpu().numpy()[0]

    def case_data(name):
        """Return the shape code and the largest distance of one case. Save them, because the calculation needs about 15 s."""
        file = folder / "codes" / f"{name}.npy"
        if not file.exists():
            mesh = full_mesh(name).astype(float)
            d = mesh[:, 2]
            file.parent.mkdir(exist_ok=True)
            np.save(file, np.r_[shape_code(mesh[:, :2], d), d.max()])
        v = np.load(file)
        return v[:8], v[8]

    def predict(name, x):
        code, d_max = case_data(name)
        near = 1 - x[:, 4] / d_max
        mask = np.maximum(0, (near - 0.97) / 0.03) ** 2  # Boundary layer mask. The code uses 3 %, the paper gives 2 %.
        # The normals of the airfrans package point into the airfoil. Our normals point into the fluid.
        xn = np.column_stack([scaled(v, c[k]["min"], c[k]["range"]) for k, v in
                              (("pos", x[:, :2]), ("sdf", x[:, 4]), ("normal", -x[:, 5:7]), ("bl", mask))])
        z = (np.r_[code, x[0, 2:4]] - c["cond"]["mean"]) / c["cond"]["std"]
        with torch.no_grad():
            raw = net.modulated_forward(torch.tensor(xn, dtype=torch.float32, device=dev), torch.tensor(z, dtype=torch.float32, device=dev)[None]).cpu().numpy()
        return raw * std + mean
    predict.norm = c, cs  # For the check of the normalization.
    return predict, f"model.pt of the MARIO authors, epoch {flow['epoch']}"
