"""Hand-tuned CUDA-kernel implementation of the selective dehazer.

Unlike ``selective_dehaze_gpu.py`` (torch ops on the GPU), this runs the full
selective pipeline -- DCP, the CAP and transmission cues, the sky mask, the
guided-filter confidence map alpha, the selective blend and the local gamma --
as custom CUDA kernels (``cuda_dehazing_kernels.cu``), mirroring
``selective_dehaze.py`` (the NumPy reference / abc C_selective).
"""
import numpy as np
import cv2
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pathlib import Path

# selective parameters (must match selective_dehaze.py)
DARK_R   = 7        # dark channel / std window radius (15x15)
OMEGA    = 0.97
T0       = 0.08
GF_T_R   = 40       # guided filter radius for the transmission
GF_A_R   = 30       # guided filter radius for alpha
EPS      = 1e-3
GAMMA0   = 2.2


def build(device="cuda"):
    if device != "cuda":
        raise ValueError("selective-cuda only supports GPU.")
    import atexit
    cuda.init()
    ctx = cuda.Device(0).retain_primary_context(); ctx.push()
    atexit.register(lambda: (ctx.pop() if ctx else None))

    src = (Path(__file__).parent / "cuda_dehazing_kernels.cu").read_text(encoding="utf-8")
    mod = SourceModule(src, options=["-O3", "-use_fast_math"])
    K = {n: mod.get_function(n + "_kernel") for n in [
        "dark_channel_min_rgb", "min_rgb_over_A", "min_filter_horizontal", "min_filter_vertical",
        "estimate_atmospheric_light", "estimate_raw_transmission", "rgb_to_grayscale",
        "box_filter_horizontal", "box_filter_vertical", "elementwise_square",
        "elementwise_multiply", "calc_ab", "calc_refined_q",
        "final_dehazing_float", "compute_vs", "cap_cue", "trans_cue",
        "local_std", "sky_mask", "combine", "clamp01", "alpha_pow",
        "selective_blend_gamma"]}

    f4 = 4
    cache = {}
    def bufs(H, W):
        if (H, W) not in cache:
            N = H * W
            names_f = ["raw_t", "gray", "graysq", "refined_t", "V", "S", "c", "tr",
                       "mgray", "msq", "std", "sky", "comb", "alpha_raw", "alpha",
                       "tmp", "mI", "mP", "mII", "mIP", "Isq", "IxP", "amap", "bmap",
                       "ma", "mb"]
            d = {"in": cuda.pagelocked_empty((H, W, 3), np.uint8),
                 "out": cuda.pagelocked_empty((H, W, 3), np.uint8),
                 "best_h": np.zeros(1, np.uint64), "stream": cuda.Stream(),
                 "hazy": cuda.mem_alloc(N * 3), "minrgb": cuda.mem_alloc(N),
                 "minh": cuda.mem_alloc(N), "dark": cuda.mem_alloc(N),
                 "best": cuda.mem_alloc(8), "J": cuda.mem_alloc(N * 3 * f4),
                 "outg": cuda.mem_alloc(N * 3)}
            for n in names_f:
                d[n] = cuda.mem_alloc(N * f4)
            cache[(H, W)] = d
        return cache[(H, W)]

    def dehaze(bgr):
        H, W, _ = bgr.shape; N = H * W
        b = bufs(H, W); st = b["stream"]
        b2 = (16, 16, 1); g2 = ((W + 15) // 16, (H + 15) // 16, 1)
        b1 = (256, 1, 1); g1 = ((N + 255) // 256, 1, 1)

        def box(src_, dst, r):
            tile = 256
            bh = (tile, 1, 1); gh = ((W + tile - 1) // tile, H, 1); sh = (tile + 2 * r) * f4
            bv = (1, tile, 1); gv = (W, (H + tile - 1) // tile, 1); sv = (tile + 2 * r) * f4
            K["box_filter_horizontal"](src_, b["tmp"], np.int32(W), np.int32(H), np.int32(r),
                                       block=bh, grid=gh, shared=sh, stream=st)
            K["box_filter_vertical"](b["tmp"], dst, np.int32(W), np.int32(H), np.int32(r),
                                     block=bv, grid=gv, shared=sv, stream=st)

        def guided(guide, P, out, r):
            box(guide, b["mI"], r); box(P, b["mP"], r)
            K["elementwise_square"](guide, b["Isq"], np.int32(N), block=b1, grid=g1, stream=st)
            box(b["Isq"], b["mII"], r)
            K["elementwise_multiply"](guide, P, b["IxP"], np.int32(N), block=b1, grid=g1, stream=st)
            box(b["IxP"], b["mIP"], r)
            K["calc_ab"](b["mI"], b["mP"], b["mII"], b["mIP"], np.float32(EPS),
                         b["amap"], b["bmap"], np.int32(N), block=b1, grid=g1, stream=st)
            box(b["amap"], b["ma"], r); box(b["bmap"], b["mb"], r)
            K["calc_refined_q"](b["ma"], b["mb"], guide, out, np.int32(N), block=b1, grid=g1, stream=st)

        np.copyto(b["in"], bgr)
        cuda.memcpy_htod_async(b["hazy"], b["in"], st)
        # --- DCP ---
        K["dark_channel_min_rgb"](b["hazy"], b["minrgb"], np.int32(W), np.int32(H), np.int32(3), block=b2, grid=g2, stream=st)
        K["min_filter_horizontal"](b["minrgb"], b["minh"], np.int32(W), np.int32(H), np.int32(DARK_R), block=b2, grid=g2, stream=st)
        K["min_filter_vertical"](b["minh"], b["dark"], np.int32(W), np.int32(H), np.int32(DARK_R), block=b2, grid=g2, stream=st)
        K["estimate_atmospheric_light"](b["dark"], b["hazy"], b["best"], np.int32(W), np.int32(H), block=b1, grid=g1, stream=st)
        st.synchronize(); cuda.memcpy_dtoh(b["best_h"], b["best"])
        v = int(b["best_h"][0]); Ar = float((v >> 48) & 0xff); Ag = float((v >> 40) & 0xff); Ab = float((v >> 32) & 0xff)
        # transmission from the dark channel of im/A (per-channel), as in the NumPy reference
        K["min_rgb_over_A"](b["hazy"], np.float32(Ar), np.float32(Ag), np.float32(Ab),
                            b["minrgb"], np.int32(W), np.int32(H), np.int32(3), block=b2, grid=g2, stream=st)
        K["min_filter_horizontal"](b["minrgb"], b["minh"], np.int32(W), np.int32(H), np.int32(DARK_R), block=b2, grid=g2, stream=st)
        K["min_filter_vertical"](b["minh"], b["dark"], np.int32(W), np.int32(H), np.int32(DARK_R), block=b2, grid=g2, stream=st)
        K["estimate_raw_transmission"](b["dark"], b["raw_t"], np.float32(255.0), np.float32(255.0), np.float32(255.0),
                                       np.float32(OMEGA), np.int32(W), np.int32(H), block=b2, grid=g2, stream=st)
        K["rgb_to_grayscale"](b["hazy"], b["gray"], np.int32(W), np.int32(H), np.int32(3), block=b2, grid=g2, stream=st)
        guided(b["gray"], b["raw_t"], b["refined_t"], GF_T_R)
        K["clamp01"](b["refined_t"], np.float32(T0), np.float32(1.0), np.int32(N), block=b1, grid=g1, stream=st)
        K["final_dehazing_float"](b["hazy"], b["refined_t"], np.float32(Ar), np.float32(Ag), np.float32(Ab),
                                  np.float32(T0), b["J"], np.int32(W), np.int32(H), np.int32(3), block=b2, grid=g2, stream=st)
        # --- selective alpha ---
        K["compute_vs"](b["hazy"], b["V"], b["S"], np.int32(W), np.int32(H), np.int32(3), block=b2, grid=g2, stream=st)
        K["cap_cue"](b["V"], b["S"], b["c"], np.int32(N), block=b1, grid=g1, stream=st)
        K["trans_cue"](b["refined_t"], b["tr"], np.int32(N), block=b1, grid=g1, stream=st)
        box(b["gray"], b["mgray"], DARK_R)
        K["elementwise_square"](b["gray"], b["graysq"], np.int32(N), block=b1, grid=g1, stream=st)
        box(b["graysq"], b["msq"], DARK_R)
        K["local_std"](b["mgray"], b["msq"], b["std"], np.int32(N), block=b1, grid=g1, stream=st)
        K["sky_mask"](b["V"], b["std"], b["sky"], np.int32(N), block=b1, grid=g1, stream=st)
        K["combine"](b["c"], b["tr"], b["sky"], b["comb"], np.int32(N), block=b1, grid=g1, stream=st)
        guided(b["gray"], b["comb"], b["alpha_raw"], GF_A_R)
        K["alpha_pow"](b["alpha_raw"], b["alpha"], np.int32(N), block=b1, grid=g1, stream=st)
        K["selective_blend_gamma"](b["J"], b["hazy"], b["alpha"], np.float32(GAMMA0),
                                   b["outg"], np.int32(W), np.int32(H), np.int32(3), block=b2, grid=g2, stream=st)
        st.synchronize()
        cuda.memcpy_dtoh(b["out"], b["outg"])
        return b["out"].copy()

    dehaze._cuda_ctx = ctx
    return dehaze
