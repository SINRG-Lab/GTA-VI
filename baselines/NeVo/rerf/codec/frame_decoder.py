"""Decode one ReRF frame, retaining the previous reconstruction for P-frames."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .compress_utils import unproject_pca_mmap
from .encoder_jpeg import decode_jpeg_huffman, recover_misc, recover_misc_deform
from .encoder_motion import decode_entropy_motion_npy


def _read_mask(path, count):
    packed = np.fromfile(path, dtype=np.uint8)
    if packed.size != (count + 7) // 8:
        raise ValueError(f"Invalid packed mask size in {path}")
    return np.unpackbits(packed)[:count].astype(bool)


@torch.no_grad()
def decode_frame(directory, index, previous, model_kwargs, device, voxel_size=8):
    """Return the absolute grid, decoded feature residual, and dense motion field."""
    directory = Path(directory)
    with (directory / f"header_{index}.json").open() as handle:
        headers = json.load(handle)["headers"]
    header = headers[0]
    count = header["mask_size"]
    mask = torch.from_numpy(_read_mask(directory / f"mask_{index}.rerf", count)).to(device)
    parts = []
    for part in headers:
        prefix = directory / f"feature_{index}_{part['quality']}.rerf"
        for channel in range(part["size"][1]):
            path = Path(str(prefix) + str(channel))
            if not path.is_file():
                raise FileNotFoundError(path)
        parts.append(decode_jpeg_huffman(str(prefix), part, device))
    if len(parts) == 1:
        blocks = parts[0]
    elif len(parts) == 2:
        blocks = unproject_pca_mmap(parts, directory, index, device, voxel_size)
    else:
        raise ValueError(f"Unexpected channel groups in frame {index}: {len(parts)}")
    channels = blocks.shape[1]
    motion_path = directory / f"deform_{index}.npy"
    motion_mask_path = directory / f"deform_mask_{index}.rerf"
    if not motion_path.exists() and not motion_mask_path.exists() and len(parts) == 1:
        base = blocks.new_zeros(count, channels, voxel_size**3)
        base[:, 0] = -4.1
        return recover_misc(blocks, base, header, mask, channels, voxel_size, device), None, None
    if previous is None:
        raise ValueError(f"Frame {index} requires its decoded predecessor")
    motion_mask = _read_mask(motion_mask_path, count)
    motion = decode_entropy_motion_npy(np.load(motion_path, allow_pickle=False), motion_mask, device)
    return recover_misc_deform(blocks, previous, header, mask, motion, model_kwargs,
                               channels, voxel_size, device, return_fields=True)


@torch.no_grad()
def install_decoded_frame(model, received, model_kwargs):
    model.density = torch.nn.Parameter(received[:, :1], requires_grad=False)
    model.k0.k0 = torch.nn.Parameter(received[:, 1:], requires_grad=False)
    density = F.max_pool3d(model.density, kernel_size=3, padding=1, stride=1)
    alpha = 1 - torch.exp(
        -F.softplus(density + model_kwargs['act_shift']) * model_kwargs['voxel_size_ratio'])
    mask = (alpha >= model.mask_cache_thres).squeeze(0).squeeze(0)
    xyz_min = torch.Tensor(model_kwargs['xyz_min'])
    xyz_max = torch.Tensor(model_kwargs['xyz_max'])
    model.mask_cache.mask = mask
    xyz_len = xyz_max - xyz_min
    model.mask_cache.xyz2ijk_scale = (torch.Tensor(list(mask.shape)) - 1) / xyz_len
    model.mask_cache.xyz2ijk_shift = -xyz_min * model.mask_cache.xyz2ijk_scale
