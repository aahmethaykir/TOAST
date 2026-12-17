"""Real-time GPU implementation of the FADE fog-density metric (Choi et al., 2015).

It matches the reference Python port of the official MATLAB FADE to within 0.09% mean
relative error (Pearson r = 1.000, Spearman 0.9999) over 300 mixed real/synthetic/chamber-fog
images; agreement and latency are measured by paper_scripts/fade/fade_provenance.py.
The heavy pixel work runs in float32; only the cancellation-sensitive
local-variance moments and the small 12-dim Mahalanobis distance run in float64.

Public API
----------
    fade_gpu(img_u8) -> float        # img_u8: RGB uint8 HxWx3; higher = foggier

Requires the `pyfade` package, which provides the natural-scene-statistics reference
models and the image I/O helpers used below.
"""
import numpy as np, torch
import torch.nn.functional as F
import pyfade
from pyfade.core import (_mscn_window, _ce_kernels, _constant_window_lookup,
                         _load_models, _trim_to_patch_grid, _ensure_rgb_image)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
F32 = torch.float32; F64 = torch.float64; PS = 8
torch.backends.cudnn.benchmark = True

W2 = _mscn_window(); K1D = torch.tensor(W2[W2.shape[0] // 2] / W2[W2.shape[0] // 2].sum(), dtype=F32, device=DEV)
K1D64 = K1D.double()
GX_ROW = torch.tensor(_ce_kernels()[0], dtype=F32, device=DEV)
GX_COL = torch.tensor(_ce_kernels()[1], dtype=F32, device=DEV)
MU_OFF, M2_OFF = (torch.tensor(a, dtype=F32, device=DEV) for a in _constant_window_lookup())
GW = torch.tensor([0.298936021293775, 0.587043074451121, 0.114020904255103], dtype=F32, device=DEV)
_ff, _fg = _load_models(None)
def _ref(m):
    return (torch.tensor(m.mu, dtype=F64, device=DEV),
            torch.linalg.inv(torch.tensor(m.half_cov, dtype=F64, device=DEV)),
            torch.tensor(m.half_cov_solve_ones, dtype=F64, device=DEV), float(m.half_cov_ones_quad))
FOGFREE, FOGGY = _ref(_ff), _ref(_fg)

def _mround(x): return torch.clamp(torch.floor(torch.abs(x) + 0.5) * torch.sign(x), 0, 255)
def _rep(x, p): return F.pad(x[None, None], (p, p, p, p), mode="replicate")
def _sep(img, k):
    p = (k.numel() - 1) // 2; x = _rep(img, p)
    x = F.conv2d(x, k.view(1, 1, 1, -1)); x = F.conv2d(x, k.view(1, 1, -1, 1)); return x[0, 0]
def _bm(x): return F.avg_pool2d(x[None, None], PS, PS)[0, 0]           # block mean
def _bvar(x):                                                         # sample var ddof=1, two-pass (f32-stable)
    mpx = _bm(x).repeat_interleave(PS, 0).repeat_interleave(PS, 1)
    d = x[:mpx.shape[0], :mpx.shape[1]] - mpx
    return torch.clamp(_bm(d * d) * (PS * PS / (PS * PS - 1.0)), min=0)
def _nanvar(x):                                                      # ddof=1, nan=excluded
    fin = torch.isfinite(x).to(F32); xf = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    cnt = _bm(fin) * (PS * PS); sx = _bm(xf) * (PS * PS); sx2 = _bm(xf * xf) * (PS * PS)
    ss = sx2 - sx * sx / cnt.clamp(min=1); var = ss / (cnt - 1).clamp(min=1)
    var = torch.where(cnt == 1, torch.zeros_like(var), var)
    return torch.where(cnt < 1, torch.full_like(var, float("nan")), var)
def _conv_same0(img, k):
    if k.shape[0] == 1: K = k.shape[1]; x = F.pad(img[None, None], (K // 2, K - 1 - K // 2, 0, 0)); return F.conv2d(x, k.view(1, 1, 1, -1))[0, 0]
    K = k.shape[0]; x = F.pad(img[None, None], (0, 0, K // 2, K - 1 - K // 2)); return F.conv2d(x, k.view(1, 1, -1, 1))[0, 0]
def _bin(x, ps):
    uc = ps // 2; dc = (ps // 2 - 1) if ps % 2 == 0 else ps // 2
    x = torch.cat([x[:uc], x, x[x.shape[0] - (dc + 1):]], 0); x = torch.cat([x[:, :uc], x, x[:, x.shape[1] - (dc + 1):]], 1)
    return x, uc, dc
def _ce_batch(chs, thrs):  # chs:(3,H,W); contrast-energy, 6 conv launches -> 2 grouped
    bs = 20; uc = bs // 2; dc = bs // 2 - 1
    x = torch.cat([chs[:, :uc], chs, chs[:, chs.shape[1] - (dc + 1):]], 1)
    x = torch.cat([x[:, :, :uc], x, x[:, :, x.shape[2] - (dc + 1):]], 2)[:, None]   # (3,1,H',W')
    K = GX_ROW.shape[1]
    xr = F.pad(x, (K // 2, K - 1 - K // 2, 0, 0)); cx = F.conv2d(xr, GX_ROW.view(1, 1, 1, -1))
    xc = F.pad(x, (0, 0, K // 2, K - 1 - K // 2)); cy = F.conv2d(xc, GX_COL.view(1, 1, -1, 1))
    con = torch.sqrt(cx * cx + cy * cy)[:, 0]
    con = con[:, uc:con.shape[1] - (dc + 1), uc:con.shape[2] - (dc + 1)]
    cmax = con.amax(dim=(1, 2), keepdim=True); resp = (con * cmax) / (con + cmax * 0.1) - thrs.view(-1, 1, 1)
    return torch.where(resp > 1e-7, resp, torch.zeros_like(resp))
def _entropy(ig):
    H, W = ig.shape; b = ig[:H // PS * PS, :W // PS * PS].reshape(H // PS, PS, W // PS, PS).permute(0, 2, 1, 3).reshape(-1, PS * PS).long()
    oh = torch.zeros(b.shape[0], 256, device=DEV, dtype=F32); oh.scatter_add_(1, b, torch.ones_like(b, dtype=F32))
    p = oh / (PS * PS); return -(torch.where(p > 0, p * torch.log2(p.clamp(min=1e-12)), torch.zeros_like(p))).sum(1).reshape(H // PS, W // PS)

@torch.inference_mode()
def extract(img_u8):
    """12 FADE perceptual-fog features per 8x8 patch, returned as log1p feature matrix."""
    img = _trim_to_patch_grid(_ensure_rgb_image(img_u8), PS)
    t = torch.from_numpy(np.ascontiguousarray(img)).to(DEV, F32)
    r, g, b = t[:, :, 0], t[:, :, 1], t[:, :, 2]
    ig = _mround((t * GW).sum(2))
    idark = torch.minimum(torch.minimum(r, g), b) / 255
    mx = torch.maximum(torch.maximum(r, g), b); mn = torch.minimum(torch.minimum(r, g), b)
    isat = torch.where(mx > 0, (mx - mn) / mx.clamp(min=1e-12), torch.zeros_like(mx))
    ig64 = ig.double()                                              # MSCN moments in f64 (avoids E[x^2]-E[x]^2 cancellation)
    mu = _sep(ig64, K1D64); sm = _sep(ig64 * ig64, K1D64)
    xr = _rep(ig, 3); lmin = -F.max_pool2d(-xr, 7, 1)[0, 0]; lmax = F.max_pool2d(xr, 7, 1)[0, 0]
    const = lmin == lmax
    if const.any():
        gu = ig.long().clamp(0, 255); mu = torch.where(const, ig64 + MU_OFF[gu].double(), mu); sm = torch.where(const, ig64 * ig64 + M2_OFF[gu].double(), sm)
    sigma = torch.sqrt(torch.abs(sm - mu * mu)); mscn = (ig64 - mu) / (sigma + 1.0); cv = sigma / mu
    pair = mscn * torch.roll(mscn, 1, 0)
    pl = torch.where(pair > 0, torch.full_like(pair, float("nan")), pair)
    pr = torch.where(pair < 0, torch.full_like(pair, float("nan")), pair)
    cech = torch.stack([0.299 * r + 0.587 * g + 0.114 * b, 0.5 * r + 0.5 * g - b, r - g], 0)
    cethr = torch.tensor([9.225496406318721e-4 * 255, 8.969246659629488e-4 * 255, 2.069284034165411e-4 * 255], dtype=F32, device=DEV)
    ce = _ce_batch(cech, cethr)
    feats = [_bvar(mscn), _nanvar(pr), _nanvar(pl), _bm(sigma), _bm(cv),
             _bm(ce[0]), _bm(ce[1]), _bm(ce[2]),
             _entropy(ig), _bm(idark), _bm(isat),
             torch.sqrt(_bvar(r - g) + _bvar(0.5 * (r + g) - b)) + 0.3 * torch.sqrt(_bm(r - g) ** 2 + _bm(0.5 * (r + g) - b) ** 2)]
    return torch.log1p(torch.stack([m.reshape(-1) for m in feats], 1).double())

@torch.inference_mode()
def _dist(feat, ref):
    mu, inv, so, quad = ref; d = mu[None, :] - feat; base = (d * (d @ inv)).sum(1)
    alpha = feat.var(dim=1, unbiased=True) / 2.0; mo = d @ so
    dsq = base - alpha * (mo * mo) / (1.0 + alpha * quad)
    dsq = torch.where((dsq < 0) & (dsq.abs() < 1e-12), torch.zeros_like(dsq), dsq)
    dp = torch.sqrt(dsq.clamp(min=0)); return dp[torch.isfinite(dp)].mean()

def fade_gpu(img_u8):
    """FADE fog density for an RGB uint8 image. Higher = foggier (clear ~0.2-0.5, dense fog >1)."""
    f = extract(img_u8); return float(_dist(f, FOGFREE) / (_dist(f, FOGGY) + 1.0))
