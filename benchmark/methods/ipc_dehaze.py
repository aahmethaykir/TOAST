"""IPC-Dehaze: Iterative Predictor-Critic Code Decoding (Fu et al., CVPR 2025).

This dehazer relies on a pretrained VQGAN codebook + a transformer
predictor that fills in haze-free codes iteratively, scored by a critic
network. We faithfully reproduce ``inference.py`` from the official repo.

Repo:    https://github.com/Jiayi-Fu/IPC-Dehaze
Weights: predictor.pth + critic.pth + vqgan.pth (downloaded under
         ``benchmark/weights/_gdrive_ipc/pretrained_models/``).

The model is iterative (default 8 steps) and runs the heavy VQGAN
encoder/decoder, so it is the slowest method in the benchmark; we keep
it because it is the most recent CVPR 2025 method with public weights.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import torch

from .base import bgr_uint8_to_tensor, tensor_to_bgr_uint8

_REPO = Path.home() / "dehaze_bench" / "IPC-Dehaze"


def _import_arch():
    if not _REPO.exists():
        raise FileNotFoundError(
            f"IPC-Dehaze repo not found at {_REPO}; clone it with:\n"
            "  git clone https://github.com/Jiayi-Fu/IPC-Dehaze.git"
        )
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    # If a different `basicsr` is already imported (e.g. the pip one),
    # drop it so the repo-local one wins.
    for mod in list(sys.modules):
        if mod == "basicsr" or mod.startswith("basicsr."):
            del sys.modules[mod]
    arch_mod = importlib.import_module("basicsr.archs.dehazeToken_arch")
    pd_mod = importlib.import_module("basicsr.utils.parallel_decode")
    return arch_mod, pd_mod


def build(device, num_iterations: int = 4, max_size: int = 1024,
          predictor_path: str | None = None, critic_path: str | None = None):
    """``num_iterations`` controls the speed/quality trade-off.

    The paper uses 8; we drop to 4 by default to keep the method in
    reach of a real-time comparison. Pass ``num_iterations=8`` to ``build()``
    for the full setting.
    """
    device = torch.device(device)
    arch_mod, pd_mod = _import_arch()

    weight_root = Path(__file__).resolve().parents[1] / "weights" / "_gdrive_ipc" / "pretrained_models"
    predictor_path = Path(predictor_path) if predictor_path else weight_root / "predictor.pth"
    critic_path = Path(critic_path) if critic_path else weight_root / "critic.pth"

    if not predictor_path.exists() or not critic_path.exists():
        raise FileNotFoundError(
            f"IPC-Dehaze weights missing: {predictor_path} / {critic_path}"
        )

    net_g = arch_mod.DehazeTokenNet(codebook_params=[64, 1024, 256], blk_depth=16,
                                    LQ_stage=True, predictor_name="swinLayer").to(device)
    net_g.load_state_dict(torch.load(predictor_path, map_location=device,
                                     weights_only=False)["params"], strict=True)
    net_g.eval()

    net_critic = arch_mod.Critic().to(device)
    net_critic.load_state_dict(torch.load(critic_path, map_location=device,
                                          weights_only=False)["params"], strict=True)
    net_critic.eval()

    def tokens_to_logits(seq, h=0, w=0, critic=False):
        if critic:
            return net_critic(seq, h, w)
        return net_g.transformer(seq, critic)

    def tokens_to_feats(seq):
        return net_g.vqgan.quantize.get_codebook_entry(seq.long())

    @torch.inference_mode()
    def dehaze(img_bgr: np.ndarray) -> np.ndarray:
        # Match the official inference: BGR->float in [0,1] -> CxHxW.
        img = (img_bgr.astype(np.float32) / 255.0)
        # img2tensor expects HxWxC and returns CxHxW; we do it directly.
        img = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).to(device)

        origin_h, origin_w = img.shape[2:]
        if origin_h * origin_w >= max_size ** 2:
            scale = max_size / max(origin_h, origin_w)
            img = torch.nn.functional.interpolate(img, scale_factor=scale,
                                                  mode="bilinear", align_corners=False)

        wsz = 32
        _, _, h_old, w_old = img.shape
        h_pad = (h_old // wsz + 1) * wsz - h_old
        w_pad = (w_old // wsz + 1) * wsz - w_old
        img = torch.cat([img, torch.flip(img, [2])], 2)[:, :, :h_old + h_pad, :]
        img = torch.cat([img, torch.flip(img, [3])], 3)[:, :, :, :w_old + w_pad]

        enc_feats = net_g.vqgan.multiscale_encoder(img.detach())
        enc_feats = enc_feats[::-1]
        x = enc_feats[0]
        b, c, h, w = x.shape

        feat_to_quant = net_g.vqgan.before_quant(x)
        mask_tokens = -1 * torch.ones(b, h * w, device=device, dtype=torch.long)
        output_tokens, _ = pd_mod.decode_critic(
            mask_tokens, feat_to_quant, tokens_to_logits, tokens_to_feats,
            num_iter=num_iterations,
        )

        quant_feats = tokens_to_feats(output_tokens[:, -1, :].reshape(b, 1, h, w))
        after_quant_feat = net_g.vqgan.after_quant(quant_feats)
        x = after_quant_feat
        for i in range(net_g.max_depth):
            cur_res = net_g.gt_res // 2 ** net_g.max_depth * 2 ** i
            x = net_g.fuse_convs_dict[str(cur_res)](enc_feats[i].detach(), x, 1)
            x = net_g.vqgan.decoder_group[i](x)
        output_img = net_g.vqgan.out_conv(x)
        output_img = output_img[..., :h_old, :w_old]
        if origin_h * origin_w >= max_size ** 2:
            output_img = torch.nn.functional.interpolate(output_img, size=(origin_h, origin_w),
                                                         mode="bilinear", align_corners=False)
        out_np = output_img.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        out_np = (out_np * 255).round().astype(np.uint8)
        # tensor2img(rgb2bgr=True) flips channels; match that.
        return out_np[:, :, ::-1].copy()

    dehaze.method_name = f"IPC-Dehaze ({num_iterations} iters)"
    dehaze.uses_gpu = device.type == "cuda"
    dehaze.weights_loaded = True
    return dehaze
