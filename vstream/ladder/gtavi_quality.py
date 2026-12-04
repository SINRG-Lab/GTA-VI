"""Interpolate measured foreground SSIM on the GTAVI encoding grid."""
import json

import numpy as np
from scipy.interpolate import RegularGridInterpolator


class GtaviForegroundQuality:
    features = ["resolution", "crf", "qp"]

    def __init__(self, path):
        table = json.loads(path.read_text())
        values = np.asarray(table["ssim_percent"], dtype=float)
        if not np.isfinite(values).all() or np.any(np.abs(values) > 100):
            raise ValueError(f"Invalid SSIM measurements in {path}")
        self.surface = RegularGridInterpolator(
            (np.log2(table["widths"]), table["crfs"], table["qps"]), values,
            bounds_error=True,
        )

    def predict(self, features):
        points = features[self.features].to_numpy(dtype=float, copy=True)
        points[:, 0] = np.log2(points[:, 0])
        return self.surface(points)
