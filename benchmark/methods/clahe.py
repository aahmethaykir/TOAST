"""CLAHE-based haze removal.

CLAHE on the L channel of LAB is the canonical contrast-enhancement baseline
used in the 2025 dehazing/OD literature (e.g. ``From Fog to Failure``,
arXiv:2502.02027). It is not a physics-based dehazer, but it is widely cited
as a fast, training-free comparison.
"""
from __future__ import annotations

import cv2
import numpy as np


def build(device=None, clip_limit: float = 3.0, tile_grid: int = 8):
    clahe = cv2.createCLAHE(clipLimit=clip_limit,
                            tileGridSize=(tile_grid, tile_grid))

    def dehaze(img_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l2 = clahe.apply(l)
        out = cv2.merge((l2, a, b))
        return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)

    dehaze.method_name = "CLAHE"
    dehaze.uses_gpu = False
    return dehaze
