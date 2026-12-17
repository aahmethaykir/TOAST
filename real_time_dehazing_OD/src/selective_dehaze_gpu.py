"""GPU (PyTorch) real-time version of the paper's selective dehazer.

It implements the SAME transform as ``selective_dehaze.py`` (the combined CAP x transmission
cue, sky-aware blend, local gamma -- i.e. abc_prep.py's "C" arm), but on CUDA so it runs in
a few milliseconds instead of ~230 ms. Numerically it matches the NumPy reference to within
a couple of 8-bit levels (the only differences are box-filter edge handling and float order);
use ``selective_dehaze.py`` when you need the bit-exact reference output.

Public API
----------
    TorchSelectiveDehazer(device="cuda")(bgr_u8, return_haze=False) -> bgr_u8
"""
import numpy as np
import torch
import torch.nn.functional as F


def _box(x, r):
    # cv2.boxFilter with BORDER_REFLECT. A 2-D box mean is separable, so do it as a
    # horizontal then a vertical 1-D average -> O(k) instead of O(k^2) (real-time for big r).
    k = 2 * r + 1
    x = F.avg_pool2d(F.pad(x, (r, r, 0, 0), mode="reflect"), (1, k), stride=1)
    x = F.avg_pool2d(F.pad(x, (0, 0, r, r), mode="reflect"), (k, 1), stride=1)
    return x


def _guided(guide, src, r, eps, s=2):
    # Fast guided filter (He et al., 2015): estimate the linear coefficients (a, b) on an
    # s-times subsampled image, then upsample them and apply at full resolution. The guided
    # filter is designed to be subsample-robust, so the output is ~unchanged while the box
    # work drops by ~s^2 -- this is what makes the selective transform real-time.
    H, W = guide.shape[-2:]
    g = F.interpolate(guide, scale_factor=1.0 / s, mode="area")
    p = F.interpolate(src, scale_factor=1.0 / s, mode="area")
    rs = max(1, r // s)
    mI, mp = _box(g, rs), _box(p, rs)
    a = (_box(g * p, rs) - mI * mp) / (_box(g * g, rs) - mI * mI + eps)
    b = mp - a * mI
    a = F.interpolate(a, size=(H, W), mode="bilinear", align_corners=False)
    b = F.interpolate(b, size=(H, W), mode="bilinear", align_corners=False)
    return a * guide + b


def _ss(e0, e1, x):
    t = ((x - e0) / (e1 - e0 + 1e-9)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _erode_min(x, w):
    # cv2.erode(min over channels, w x w ones) == min filter == -maxpool(-x)
    mn = x.min(dim=1, keepdim=True).values
    return -F.max_pool2d(-mn, w, stride=1, padding=w // 2)


class TorchSelectiveDehazer:
    def __init__(self, device="cuda", w=15, omega=0.97, t0=0.08, gamma0=2.2):
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.w, self.omega, self.t0, self.gamma0 = w, omega, t0, gamma0
        # cv2 BGR2GRAY weights for a BGR tensor [B,G,R]: 0.114 B + 0.587 G + 0.299 R
        self._gw = torch.tensor([0.114, 0.587, 0.299], device=self.device).view(1, 3, 1, 1)

    def _gray(self, im):
        return (im * self._gw).sum(1, keepdim=True)

    @torch.inference_mode()
    def __call__(self, bgr_u8, return_haze=False):
        dev = self.device
        im = torch.from_numpy(np.ascontiguousarray(bgr_u8)).to(dev).float().div_(255.0)
        im = im.permute(2, 0, 1).unsqueeze(0)                 # 1x3xHxW (BGR)

        # ---- DCP (J, t) : matches selective_dehaze.dcp ----
        dark = _erode_min(im, self.w)
        # atmospheric light A: brightest among the top-0.1% dark-channel pixels
        flat = dark.reshape(-1)
        k = max(1, int(flat.numel() * 0.001))
        idx = torch.topk(flat, k).indices
        pix = im.reshape(3, -1)[:, idx]
        A = pix[:, pix.sum(0).argmax()].clamp(0.1, 1.0).view(1, 3, 1, 1)
        t = 1 - self.omega * _erode_min(im / A, self.w)
        gray = self._gray(im)
        t = _guided(gray, t, 40, 1e-3).clamp(self.t0, 1.0)
        J = ((im - A) / t + A).clamp(0, 1)

        # ---- combined alpha (CAP x transmission, sky-suppressed) ----
        V = im.max(dim=1, keepdim=True).values
        mn = im.min(dim=1, keepdim=True).values
        S = torch.where(V > 0, (V - mn) / V.clamp_min(1e-12), torch.zeros_like(V))
        m = _box(gray, 7)
        std = (_box(gray * gray, 7) - m * m).clamp_min(0).sqrt()
        sky = _ss(0.55, 0.78, V) * (1 - _ss(0.012, 0.045, std))
        cap = _ss(0.05, 0.45, V - S)
        tr = _ss(0.15, 0.75, 1 - t)
        comb = (cap.clamp(0, 1) * tr.clamp(0, 1)).sqrt()
        a = _guided(gray, (comb * (1 - sky)).clamp(0, 1), 30, 1e-3).clamp(0, 1).pow(0.6)

        # ---- blend + local gamma ----
        blended = a * J + (1 - a) * im
        out = blended.clamp(1e-6, 1).pow(1.0 / (1 + (self.gamma0 - 1) * a))

        out_u8 = (out[0].permute(1, 2, 0).clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        if return_haze:
            return out_u8, float((1 - t).mean().item())
        return out_u8
