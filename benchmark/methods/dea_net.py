"""DEA-Net dehazer (Chen et al., IEEE TIP 2024).

We re-use the official ``Backbone`` model definition from the cloned repo
``DEA-Net`` (kept under ``~/dehaze_bench/DEA-Net``) so the key names of the
released checkpoints (``PSNR4131_SSIM9945.pth`` etc.) match exactly. The
reparameterised inference model is a plain conv U-Net with CGA attention,
which is what ``eval.py`` in the repo uses.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from .base import bgr_uint8_to_tensor, tensor_to_bgr_uint8


def _import_backbone():
    repo_root = Path.home() / "dehaze_bench" / "DEA-Net" / "code"
    if not repo_root.exists():
        raise FileNotFoundError(
            f"DEA-Net repo not found at {repo_root}; clone it with:\n"
            "  git clone https://github.com/cecret3350/DEA-Net.git"
        )
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from model.backbone import Backbone  # noqa: E402
    return Backbone


def _pad_to_multiple(x: torch.Tensor, m: int = 4):
    _, _, h, w = x.shape
    ph = (m - h % m) % m
    pw = (m - w % m) % m
    if ph == 0 and pw == 0:
        return x, h, w
    x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


def build(device, dataset: str = "OTS", weights_path: str | None = None):
    """``dataset`` ∈ {``OTS``, ``ITS``, ``HAZE4K``} selects which official
    checkpoint to load. ``OTS`` (outdoor) is the right pick for foggy
    Cityscapes."""
    device = torch.device(device)
    Backbone = _import_backbone()
    model = Backbone().to(device).eval()

    if weights_path is None:
        weights_root = Path.home() / "dehaze_bench" / "DEA-Net" / "trained_models" / dataset
        weights_path = next(iter(weights_root.glob("PSNR*.pth")), None) if weights_root.exists() else None
    loaded = False
    if weights_path is not None and Path(weights_path).exists():
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)   # keys match the official checkpoint exactly
        loaded = True

    @torch.inference_mode()
    def dehaze(img_bgr: np.ndarray) -> np.ndarray:
        t = bgr_uint8_to_tensor(img_bgr, device)
        t, h, w = _pad_to_multiple(t, m=4)
        out = model(t).clamp(0.0, 1.0)
        out = out[:, :, :h, :w]
        return tensor_to_bgr_uint8(out)

    dehaze.method_name = f"DEA-Net ({dataset})" + (" (untrained!)" if not loaded else "")
    dehaze.uses_gpu = device.type == "cuda"
    dehaze.weights_loaded = loaded
    return dehaze
