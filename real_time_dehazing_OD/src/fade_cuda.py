"""Real-time FADE fog-density metric as hand-tuned CUDA kernels.

This is a *faithful* port of the torch metric in ``src/gpu_fade.py`` (itself a port of
the reference ``pyfade``) into plain CUDA kernels (``src/fade_kernels.cu``).  Every
fog-density-critical computation (MSCN coefficients (f64 separable Gaussian + constant
-window correction), the 12 NSS features per 8x8 patch, log1p, and the per-patch
Mahalanobis distance to the fog-free / foggy models) runs in 17 ``__global__`` kernels;
only the final ``nanmean`` of the per-patch distances is done on the host.

Validated against ``src/gpu_fade.py`` across RTTS: Pearson r = 1.00000,
mean relative error 0.04 % (better than the torch metric's own 0.09 % vs pyfade).

Usage::

    from src.fade_cuda import build
    fade = build()                 # binds the device primary context, compiles kernels
    score = fade(rgb_uint8)        # HxWx3 RGB uint8 -> float fog density
"""
from pathlib import Path
import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

from pyfade.core import (_mscn_window, _ce_kernels, _constant_window_lookup,
                         _load_models, _trim_to_patch_grid, _ensure_rgb_image)

# luminance weights and the three contrast-energy thresholds (x255), identical to gpu_fade
_GW = np.array([0.298936021293775, 0.587043074451121, 0.114020904255103], np.float32)
_CETHR = np.array([9.225496406318721e-4 * 255,
                   8.969246659629488e-4 * 255,
                   2.069284034165411e-4 * 255], np.float64)
_KERNELS = ["fade_pre", "conv_h_d", "conv_v_d", "const_correct", "mscn", "pair",
            "block_mean", "block_var", "block_nanvar", "ce_channels", "gabor_con",
            "reduce_max", "ce_response", "entropy", "color_feat", "assemble_log1p", "maha"]
_PS = 8                       # patch size
_F8 = 8                       # sizeof(double)


def _model_parts(m):
    """mu, inv(half_cov), half_cov_solve_ones, half_cov_ones_quad as f64."""
    mu = np.asarray(m.mu, np.float64)
    inv = np.linalg.inv(np.asarray(m.half_cov, np.float64))
    so = np.asarray(m.half_cov_solve_ones, np.float64)
    quad = float(m.half_cov_ones_quad)
    return mu, inv, so, quad


def build(device=0):
    """Compile the FADE kernels, upload the constants/models, return ``fade(rgb)``."""
    import atexit
    cuda.init()
    ctx = cuda.Device(device).retain_primary_context()
    ctx.push()
    atexit.register(lambda: (ctx.pop() if ctx else None))
    src = Path(__file__).with_name("fade_kernels.cu").read_text()
    mod = SourceModule(src, options=["-O3"])
    K = {n: mod.get_function(n + "_kernel") for n in _KERNELS}

    # ---- constants (uploaded once) ----
    W2 = _mscn_window()
    k1d = (W2[3] / W2[3].sum()).astype(np.float64)                 # 7-tap separable Gaussian
    mu_off, m2_off = _constant_window_lookup()
    mu_off = np.asarray(mu_off, np.float32); m2_off = np.asarray(m2_off, np.float32)
    gxr, gxc = _ce_kernels()
    gxr = np.asarray(gxr, np.float64).reshape(-1); gxc = np.asarray(gxc, np.float64).reshape(-1)
    ff, fg = _load_models(None)
    FF, FG = _model_parts(ff), _model_parts(fg)

    def _up(a):
        a = np.ascontiguousarray(a)
        g = cuda.mem_alloc(a.nbytes); cuda.memcpy_htod(g, a); return g

    C = dict(k1d=_up(k1d), mu_off=_up(mu_off), m2_off=_up(m2_off), gxr=_up(gxr), gxc=_up(gxc),
             ffmu=_up(FF[0]), ffinv=_up(FF[1]), ffso=_up(FF[2]), ffquad=FF[3],
             fgmu=_up(FG[0]), fginv=_up(FG[1]), fgso=_up(FG[2]), fgquad=FG[3])

    cache = {}

    def _bufs(H, W):
        key = (H, W)
        b = cache.get(key)
        if b is not None:
            return b
        N = H * W; P = (H // _PS) * (W // _PS)
        A = lambda n: cuda.mem_alloc(n * _F8)
        b = dict(
            rgb=cuda.mem_alloc(N * 3),
            ig=A(N), ig2=A(N), idark=A(N), isat=A(N), mu=A(N), sm=A(N), tmp=A(N),
            mscn=A(N), sig=A(N), cv=A(N), pair=A(N), c0=A(N), c1=A(N), c2=A(N), con=A(N),
            fr=[A(P) for _ in range(12)], pb=[A(P) for _ in range(4)],
            fr_cat=A(12 * P), feat=A(12 * P), dpff=A(P), dpfg=A(P), cmax=cuda.mem_alloc(8),
            a=np.empty(P, np.float64), b=np.empty(P, np.float64), cm=np.empty(1, np.uint64),
            N=N, P=P)
        cache[key] = b
        return b

    i32 = np.int32

    def fade(rgb_u8):
        img = _trim_to_patch_grid(_ensure_rgb_image(rgb_u8), _PS)
        H, W, _ = img.shape
        BW, BH = W // _PS, H // _PS
        b = _bufs(H, W); N, P = b["N"], b["P"]
        cuda.memcpy_htod(b["rgb"], np.ascontiguousarray(img))
        b2 = (16, 16, 1); g2 = ((W + 15) // 16, (H + 15) // 16, 1)
        b1 = (256, 1, 1); g1 = ((N + 255) // 256, 1, 1)
        gB = ((BW + 15) // 16, (BH + 15) // 16, 1); gP = ((P + 255) // 256, 1, 1)
        W_, H_ = i32(W), i32(H)

        # stage 1: grayscale / dark / sat, separable f64 conv -> mu, sm, MSCN
        K["fade_pre"](b["rgb"], b["ig"], b["ig2"], b["idark"], b["isat"],
                      np.float32(_GW[0]), np.float32(_GW[1]), np.float32(_GW[2]), W_, H_, block=b2, grid=g2)
        K["conv_h_d"](b["ig"], b["tmp"], C["k1d"], i32(7), W_, H_, block=b2, grid=g2)
        K["conv_v_d"](b["tmp"], b["mu"], C["k1d"], i32(7), W_, H_, block=b2, grid=g2)
        K["conv_h_d"](b["ig2"], b["tmp"], C["k1d"], i32(7), W_, H_, block=b2, grid=g2)
        K["conv_v_d"](b["tmp"], b["sm"], C["k1d"], i32(7), W_, H_, block=b2, grid=g2)
        K["const_correct"](b["ig"], b["ig2"], b["mu"], b["sm"], C["mu_off"], C["m2_off"], W_, H_, block=b2, grid=g2)
        K["mscn"](b["ig"], b["mu"], b["sm"], b["mscn"], b["sig"], b["cv"], i32(N), block=b1, grid=g1)
        K["pair"](b["mscn"], b["pair"], W_, H_, block=b2, grid=g2)

        # stage 2: 12 NSS features per 8x8 patch -> fr[0..11]
        fr = b["fr"]
        K["block_var"](b["mscn"], fr[0], W_, H_, block=b2, grid=gB)
        K["block_nanvar"](b["pair"], fr[1], W_, H_, i32(1), block=b2, grid=gB)
        K["block_nanvar"](b["pair"], fr[2], W_, H_, i32(-1), block=b2, grid=gB)
        K["block_mean"](b["sig"], fr[3], W_, H_, block=b2, grid=gB)
        K["block_mean"](b["cv"], fr[4], W_, H_, block=b2, grid=gB)
        K["ce_channels"](b["rgb"], b["c0"], b["c1"], b["c2"], W_, H_, block=b2, grid=g2)
        for ch, thr, k in ((b["c0"], _CETHR[0], 5), (b["c1"], _CETHR[1], 6), (b["c2"], _CETHR[2], 7)):
            K["gabor_con"](ch, b["con"], C["gxr"], C["gxc"], i32(20), W_, H_, block=b2, grid=g2)
            cuda.memset_d32(b["cmax"], 0, 2)
            K["reduce_max"](b["con"], b["cmax"], i32(N), block=b1, grid=g1)
            cuda.memcpy_dtoh(b["cm"], b["cmax"]); cmv = float(b["cm"].view(np.float64)[0])
            K["ce_response"](b["con"], np.float64(cmv), np.float64(thr), i32(N), block=b1, grid=g1)
            K["block_mean"](b["con"], fr[k], W_, H_, block=b2, grid=gB)
        K["entropy"](b["ig"], fr[8], W_, H_, block=(8, 8, 1), grid=((BW + 7) // 8, (BH + 7) // 8, 1))
        K["block_mean"](b["idark"], fr[9], W_, H_, block=b2, grid=gB)
        K["block_mean"](b["isat"], fr[10], W_, H_, block=b2, grid=gB)
        # color feature: block stats of rg(c2) and yb(c1) -> color_feat
        pb = b["pb"]
        K["block_var"](b["c2"], pb[0], W_, H_, block=b2, grid=gB)
        K["block_var"](b["c1"], pb[1], W_, H_, block=b2, grid=gB)
        K["block_mean"](b["c2"], pb[2], W_, H_, block=b2, grid=gB)
        K["block_mean"](b["c1"], pb[3], W_, H_, block=b2, grid=gB)
        K["color_feat"](pb[0], pb[1], pb[2], pb[3], fr[11], i32(P), block=b1, grid=gP)

        # stage 3: assemble (12,P) -> log1p -> (P,12), Mahalanobis to both models
        for k in range(12):
            cuda.memcpy_dtod(int(b["fr_cat"]) + k * P * _F8, fr[k], P * _F8)
        K["assemble_log1p"](b["fr_cat"], b["feat"], i32(P), block=b1, grid=gP)
        K["maha"](b["feat"], C["ffmu"], C["ffinv"], C["ffso"], np.float64(C["ffquad"]), b["dpff"], i32(P), block=b1, grid=gP)
        K["maha"](b["feat"], C["fgmu"], C["fginv"], C["fgso"], np.float64(C["fgquad"]), b["dpfg"], i32(P), block=b1, grid=gP)
        cuda.memcpy_dtoh(b["a"], b["dpff"]); cuda.memcpy_dtoh(b["b"], b["dpfg"])
        return float(np.nanmean(b["a"]) / (np.nanmean(b["b"]) + 1.0))

    fade.context = ctx
    return fade
