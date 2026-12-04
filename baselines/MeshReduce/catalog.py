"""Shared corpus paths and atomic JSON publication."""

import json
import os
from pathlib import Path
import tempfile

from vstream import config


def media(spec, start, setting):
    width, crf, qp = setting
    geometry = [spec.corpus_drc(frame, qp) for frame in range(start, start + config.N_FRAMES)]
    textures = spec.corpus_texture_groups(start, config.N_FRAMES, width, crf, config.FPS)
    return geometry, textures


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        try:
            json.dump(value, f, allow_nan=False)
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
