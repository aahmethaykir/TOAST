"""PyTorch port of the CUDA DCP pipeline.

Implements the same algorithm as the PyCUDA pipeline (dark-channel prior with
soft-matting replaced by a downsampled guided filter), so we can fairly
compare it against modern PyTorch-based dehazers on the same hardware path.

The hand-tuned PyCUDA kernels in ``cuda_dehazing_kernels.cu`` will still be
faster than this port; the PyCUDA pipeline (methods/dcp_cuda.py) is benchmarked
separately.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .base import bgr_uint8_to_tensor, tensor_to_bgr_uint8


def _box_filter(x: torch.Tensor, r: int) -> torch.Tensor:
    k = 2 * r + 1
    pad = (r, r, r, r)
    x = F.pad(x, pad, mode="replicate")
    kx = torch.ones(1, 1, 1, k, device=x.device, dtype=x.dtype) / k
    ky = torch.ones(1, 1, k, 1, device=x.device, dtype=x.dtype) / k
    c = x.shape[1]
    x = F.conv2d(x, kx.expand(c, 1, 1, k), groups=c)
    x = F.conv2d(x, ky.expand(c, 1, k, 1), groups=c)
    return x


def _guided_filter(I: torch.Tensor, p: torch.Tensor, r: int, eps: float) -> torch.Tensor:
    mean_I = _box_filter(I, r)
    mean_p = _box_filter(p, r)
    mean_Ip = _box_filter(I * p, r)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = _box_filter(I * I, r)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = _box_filter(a, r)
    mean_b = _box_filter(b, r)
    return mean_a * I + mean_b


def build(device, patch_radius: int = 7, omega: float = 0.95, t0: float = 0.1,
          gf_radius: int = 30, gf_eps: float = 1e-4, gamma: float | None = None):
    """``gamma`` (optional): standard DCP post-processing -- the recovered
    radiance ``J`` is raised to ``J ** (1 / gamma)`` in [0, 1] before being
    written back to uint8. The dehazed output of plain DCP often looks
    too dark in mid-tones (He et al. note this in §5 of their PAMI 2011
    paper); a ``gamma = 2.2`` lift restores perceptual mid-tones. Leave ``None`` for the original CUDA-DCP behaviour."""
    device = torch.device(device)

    @torch.inference_mode()
    def dehaze(img_bgr: np.ndarray) -> np.ndarray:
        # We keep BGR ordering for atmospheric light to mirror the
        # CUDA pipeline (the kernel reads I[idx*3+0] = B).
        h, w = img_bgr.shape[:2]
        bgr = torch.from_numpy(np.ascontiguousarray(img_bgr.transpose(2, 0, 1)))
        bgr = bgr.to(device, non_blocking=True).float().unsqueeze(0) / 255.0

        # 1. Min over RGB channels.
        min_rgb, _ = bgr.min(dim=1, keepdim=True)
        # 2. Dark channel = min filter (erode) of patch (2r+1).
        k = 2 * patch_radius + 1
        dark = -F.max_pool2d(-min_rgb, kernel_size=k, stride=1, padding=patch_radius)

        # 3. Atmospheric light: take brightest 0.1% pixels in dark channel.
        flat_dark = dark.flatten()
        n_top = max(1, int(flat_dark.numel() * 0.001))
        top_idx = torch.topk(flat_dark, n_top).indices
        rows = top_idx // w
        cols = top_idx % w
        candidates = bgr[0, :, rows, cols]  # 3 x n_top
        intensities = candidates.sum(dim=0)
        best = int(torch.argmax(intensities).item())
        A = candidates[:, best].clamp(1.0 / 255.0, 250.0 / 255.0).view(1, 3, 1, 1)

        # 4. Raw transmission.
        A_mean = A.mean()
        raw_t = 1.0 - omega * (dark / (A_mean + 1e-6))

        # 5. Guided filter on a half-resolution guidance (matches the CUDA
        # pipeline's downsample-then-upsample optimisation).
        gray = (0.299 * bgr[:, 2:3] + 0.587 * bgr[:, 1:2] + 0.114 * bgr[:, 0:1])
        h2, w2 = h // 2, w // 2
        guide_ds = F.avg_pool2d(gray, kernel_size=2, stride=2)
        rt_ds = F.avg_pool2d(raw_t, kernel_size=2, stride=2)
        refined_ds = _guided_filter(guide_ds, rt_ds, gf_radius, gf_eps)
        refined = F.interpolate(refined_ds, size=(h, w), mode="bilinear",
                                align_corners=False)

        t = refined.clamp_min(t0)
        J = (bgr - A) / t + A
        J = J.clamp(0.0, 1.0)

        if gamma is not None and gamma != 1.0:
            J = J.pow(1.0 / float(gamma))

        out = (J[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return out

    suffix = f" + γ={gamma}" if gamma is not None and gamma != 1.0 else ""
    dehaze.method_name = "DCP-PyTorch" + suffix
    dehaze.uses_gpu = device.type == "cuda"
    return dehaze
