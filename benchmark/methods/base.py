"""Common helpers shared by dehazing methods."""
from __future__ import annotations

import numpy as np
import torch


def bgr_uint8_to_tensor(img_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    """BGR HxWx3 uint8 -> RGB 1x3xHxW float32 in [0,1] on device."""
    rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    t = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
    return t.to(device, non_blocking=True)


def tensor_to_bgr_uint8(t: torch.Tensor) -> np.ndarray:
    """1x3xHxW or 3xHxW float in [0,1] (RGB) -> HxWx3 uint8 BGR on CPU."""
    if t.dim() == 4:
        t = t[0]
    t = t.detach().clamp(0.0, 1.0).cpu().numpy()
    rgb = (t.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
    return rgb[:, :, ::-1].copy()
