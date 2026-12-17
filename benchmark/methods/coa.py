"""CoA: Compression-and-Adaptation dehazer (Ma et al., CVPR 2025).

We re-use the official ``Student_x`` (the EMA inference student) and load
the released ``EMA_r.pth`` checkpoint, which is the smaller / faster of the
two EMA variants. The training pipeline is teacher -> student (KD) -> EMA,
so the EMA student is the model the authors recommend for evaluation.

Reference: https://github.com/YanZhang-zy/CoA  (CVPR 2025)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from .base import bgr_uint8_to_tensor, tensor_to_bgr_uint8

# CLIP-style normalisation CoA applies to its INPUT only (official Eval.py / data_loader.py);
# the training targets are plain ToTensor(), so the network outputs a [0,1] image directly.
_CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
_CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def _import_student_x():
    repo_root = Path.home() / "dehaze_bench" / "CoA"
    if not repo_root.exists():
        raise FileNotFoundError(
            f"CoA repo not found at {repo_root}; clone it with:\n"
            "  git clone https://github.com/YanZhang-zy/CoA.git"
        )
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    # Import the module rather than the package re-export to avoid pulling in
    # ``model/__init__.py`` which also imports the Teacher (heavier deps).
    import importlib
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "coa_student_x", repo_root / "model" / "Student_x.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["coa_student_x"] = mod
    spec.loader.exec_module(mod)
    return mod.Student_x


def build(device, variant: str = "EMA_r", weights_path: str | None = None):
    """``variant`` ∈ {``EMA_r``, ``EMA``, ``Student``, ``Teacher``}.

    The teacher checkpoint uses a different (larger) architecture; only
    Student / EMA / EMA_r are compatible with ``Student_x``."""
    device = torch.device(device)
    StudentX = _import_student_x()
    model = StudentX().to(device).eval()

    if weights_path is None:
        weights_root = Path.home() / "dehaze_bench" / "CoA" / "model"
        candidates = {
            "EMA_r": weights_root / "EMA_model" / "EMA_r.pth",
            "EMA": weights_root / "EMA_model" / "EMA.pth",
            "Student": weights_root / "Student_model" / "Student.pth",
        }
        weights_path = candidates.get(variant)
    loaded = False
    if weights_path is not None and Path(weights_path).exists():
        try:
            state = torch.load(weights_path, map_location=device, weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            state = {k.replace("module.", ""): v for k, v in state.items()}
            model.load_state_dict(state, strict=True)   # fail loudly on any architecture/checkpoint mismatch
            loaded = True
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"CoA checkpoint failed to load strictly from {weights_path}: {e}") from e

    mean = _CLIP_MEAN.to(device)
    std = _CLIP_STD.to(device)
    bicubic = dict(interpolation=InterpolationMode.BICUBIC, antialias=True)

    @torch.inference_mode()
    def dehaze(img_bgr: np.ndarray) -> np.ndarray:
        # Mirrors the official Eval.py: CLIP-normalise the input, bicubic-resize to a multiple of 16,
        # run the student, resize back, and save the output AS IS (clamped to [0,1]). No out*std+mean
        # here: that would squeeze the output into ~[0.46, 0.73] (a washed-out look).
        t = (bgr_uint8_to_tensor(img_bgr, device) - mean) / std
        h, w = t.shape[2:]
        t = TF.resize(t, [h // 16 * 16, w // 16 * 16], **bicubic)
        out = model(t)[0]
        out = TF.resize(out, [h, w], **bicubic)
        return tensor_to_bgr_uint8(out)

    dehaze.method_name = f"CoA ({variant})" + (" (untrained!)" if not loaded else "")
    dehaze.uses_gpu = device.type == "cuda"
    dehaze.weights_loaded = loaded
    return dehaze
