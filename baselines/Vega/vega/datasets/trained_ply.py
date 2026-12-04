"""Read a world-space Graphdeco PLY with the trained degree-three SH appearance."""
from pathlib import Path

import numpy as np
import torch

from baselines.Vega.vega.gaussians import GaussianSet


def load_frame(path: Path, device: str) -> GaussianSet:
    from plyfile import PlyData

    vertex = PlyData.read(str(path))["vertex"].data

    def columns(names):
        values = np.stack([vertex[name] for name in names], axis=1)
        return torch.from_numpy(values.astype(np.float32, copy=False)).to(device)

    # Graphdeco flattens the higher SH coefficients in channel-major order.
    rest = columns(f"f_rest_{i}" for i in range(45)).reshape(-1, 3, 15)
    return GaussianSet(
        xyz=columns(("x", "y", "z")),
        scale_raw=columns(f"scale_{i}" for i in range(3)),
        rot_raw=columns(f"rot_{i}" for i in range(4)),
        opacity_raw=columns(("opacity",)),
        sh_dc=columns(f"f_dc_{i}" for i in range(3)).reshape(-1, 1, 3),
        sh_rest=rest.transpose(1, 2).contiguous(),
        object_id=torch.zeros(len(vertex), dtype=torch.long, device=device),
        sh_degree=3,
    )
