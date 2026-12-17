"""AOD-Net dehazer (Li et al., ICCV 2017).

Architecture is reproduced from the original Caffe reference / the widely-used
PyTorch port `MayankSingal/PyTorch-Image-Dehazing`. AOD-Net is consistently
used as a *lightweight learnable baseline* in 2025 dehazing papers
(`From Fog to Failure`, `Z-DCE-DNet`, etc.), so it is included here for the
same purpose.

Weights are loaded from ``benchmark/weights/aod_net.pth`` (official release).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import bgr_uint8_to_tensor, tensor_to_bgr_uint8


class AODNet(nn.Module):
    """K-estimation module from "An All-in-One Network for Dehazing".

    Layer names match the released ``dehazer.pth`` checkpoint
    (``e_conv1`` ... ``e_conv5``) so ``strict=True`` loading works.
    """

    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = nn.Conv2d(3, 3, 1, 1, 0, bias=True)
        self.e_conv2 = nn.Conv2d(3, 3, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(6, 3, 5, 1, 2, bias=True)
        self.e_conv4 = nn.Conv2d(6, 3, 7, 1, 3, bias=True)
        self.e_conv5 = nn.Conv2d(12, 3, 3, 1, 1, bias=True)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        concat1 = torch.cat((x1, x2), 1)
        x3 = self.relu(self.e_conv3(concat1))
        concat2 = torch.cat((x2, x3), 1)
        x4 = self.relu(self.e_conv4(concat2))
        concat3 = torch.cat((x1, x2, x3, x4), 1)
        k = self.relu(self.e_conv5(concat3))
        clean = self.relu(k * x - k + 1)
        return clean.clamp(0.0, 1.0)


def build(device, weights_path: str | None = None):
    device = torch.device(device)
    model = AODNet().to(device).eval()

    if weights_path is None:
        weights_path = str(Path(__file__).resolve().parents[1] / "weights" / "aod_net.pth")
    p = Path(weights_path)
    if p.exists():
        state = torch.load(p, map_location=device, weights_only=True)
        # Several public checkpoints save the inner module under ``module.``
        # or use slightly different key names; we strip that prefix.
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)   # keys match the official checkpoint exactly
        loaded = True
    else:
        loaded = False

    @torch.inference_mode()
    def dehaze(img_bgr: np.ndarray) -> np.ndarray:
        t = bgr_uint8_to_tensor(img_bgr, device)
        out = model(t)
        return tensor_to_bgr_uint8(out)

    dehaze.method_name = "AOD-Net" + (" (untrained!)" if not loaded else "")
    dehaze.uses_gpu = device.type == "cuda"
    dehaze.weights_loaded = loaded
    return dehaze
