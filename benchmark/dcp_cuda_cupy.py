"""CuPy/NVRTC port of the hand-tuned PyCUDA DCP dehazing pipeline (methods/dcp_cuda.py).

Runs the EXACT same kernels from ``cuda_dehazing_kernels.cu`` (compiled at
runtime via NVRTC -- no nvcc / no pycuda needed), with the same launch
sequence and parameters as the PyCUDA pipeline:

  dark channel -> separable min filter -> atmospheric light (GPU atomic) ->
  raw transmission -> grayscale guidance -> downsample 2x -> guided filter
  (half-res box filters) -> a/b maps -> refine -> upsample -> J=(I-A)/t+A

Buffers are pre-allocated once and reused across frames (steady-state, like
the original video loop). ``best_data`` is reset to 0 each frame so the
atmospheric-light estimate is per-image correct (the video loop leaves it persistent;
resetting is the correct behaviour for an image benchmark).

Timing helpers report (a) pure GPU-kernel time via CUDA events and (b) the
full dehaze-stage wall time including resize + H2D + D2H, matching how the
pipeline would run in a real deployment.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import cupy as cp

# DCP parameters -- identical to the PyCUDA pipeline
DCP_PATCH_RADIUS = 7
OMEGA = 0.95
GUIDED_FILTER_EPS = 1e-4
T0 = 0.1
GUIDED_FILTER_RADIUS = 60
MAX_DIMENSION = 1024

_KERNEL_NAMES = [
    "dark_channel_min_rgb_kernel", "min_filter_horizontal_kernel",
    "min_filter_vertical_kernel", "estimate_atmospheric_light_kernel",
    "estimate_raw_transmission_kernel", "rgb_to_grayscale_kernel",
    "downsample2x_kernel", "box_filter_horizontal_kernel",
    "box_filter_vertical_kernel", "elementwise_square_kernel",
    "elementwise_multiply_kernel", "calc_ab_kernel", "calc_refined_q_kernel",
    "upsample2x_kernel", "final_dehazing_kernel",
]


def proc_size_for(w: int, h: int) -> tuple[int, int]:
    """Replicate the PyCUDA pipeline's resize rule: longest side <= MAX_DIMENSION, both
    dimensions rounded down to a multiple of 16."""
    if w > MAX_DIMENSION or h > MAX_DIMENSION:
        s = min(MAX_DIMENSION / w, MAX_DIMENSION / h)
        nw = int((w * s) // 16 * 16)
        nh = int((h * s) // 16 * 16)
        if nw == 0 or nh == 0:
            return w, h
        return nw, nh
    return w, h


class CudaDCP:
    def __init__(self, proc_w: int, proc_h: int,
                 patch_radius: int = DCP_PATCH_RADIUS, omega: float = OMEGA,
                 gf_radius: int = GUIDED_FILTER_RADIUS, gf_eps: float = GUIDED_FILTER_EPS,
                 t0: float = T0):
        self.w, self.h = proc_w, proc_h
        self.patch_radius = patch_radius
        self.omega = omega
        self.gf_radius = gf_radius
        self.gf_eps = gf_eps
        self.t0 = t0

        cu_path = Path(__file__).resolve().parents[1] / "real_time_dehazing_OD" / "src" / "cuda_dehazing_kernels.cu"
        src = cu_path.read_text(encoding="utf-8")
        # NVRTC has no system headers; the kernels only use builtin types/funcs.
        src = src.replace("#include <stdint.h>", "").replace("#include <math.h>", "")
        self.module = cp.RawModule(code=src, backend="nvrtc",
                                   options=("--use_fast_math",))
        self.k = {n: self.module.get_function(n) for n in _KERNEL_NAMES}

        self._alloc(proc_w, proc_h)

    def _alloc(self, w, h):
        """(Re)allocate device/pinned buffers and launch params for size (w,h).
        Kernels are compiled once in __init__; this only re-allocates memory, so
        a single instance can process variable-sized inputs (e.g. RTTS)."""
        self.w, self.h = w, h
        N = w * h
        self.wds, self.hds = w // 2, h // 2
        Nds = self.wds * self.hds
        self.N, self.Nds = N, Nds
        gf_radius = self.gf_radius

        # device buffers
        self.hazy = cp.empty((h, w, 3), cp.uint8)
        self.dehazed = cp.empty((h, w, 3), cp.uint8)
        self.min_rgb = cp.empty(N, cp.uint8)
        self.min_rgb_h = cp.empty(N, cp.uint8)
        self.dark = cp.empty(N, cp.uint8)
        self.best = cp.zeros(1, cp.uint64)
        self.raw_t = cp.empty(N, cp.float32)
        self.guid = cp.empty(N, cp.float32)
        self.refined = cp.empty(N, cp.float32)
        self.guid_ds = cp.empty(Nds, cp.float32)
        self.raw_t_ds = cp.empty(Nds, cp.float32)
        self.tmp_ds = cp.empty(Nds, cp.float32)
        self.mean_I = cp.empty(Nds, cp.float32)
        self.mean_P = cp.empty(Nds, cp.float32)
        self.I_sq = cp.empty(Nds, cp.float32)
        self.mean_II = cp.empty(Nds, cp.float32)
        self.I_x_P = cp.empty(Nds, cp.float32)
        self.mean_IP = cp.empty(Nds, cp.float32)
        self.a_map = cp.empty(Nds, cp.float32)
        self.b_map = cp.empty(Nds, cp.float32)
        self.mean_a = cp.empty(Nds, cp.float32)
        self.mean_b = cp.empty(Nds, cp.float32)
        self.refined_ds = cp.empty(Nds, cp.float32)

        # launch params (mirror the PyCUDA pipeline)
        self.b2d = (16, 16, 1)
        self.g2d = ((w + 15) // 16, (h + 15) // 16, 1)
        self.b1d = (256, 1, 1)
        self.g1d = ((N + 255) // 256, 1, 1)
        self.g1d_ds = ((Nds + 255) // 256, 1, 1)
        self.b2d_ds = (16, 16, 1)
        self.g2d_ds = ((self.wds + 15) // 16, (self.hds + 15) // 16, 1)

        tile = 256
        self.block_h_ds = (tile, 1, 1)
        self.grid_h_ds = ((self.wds + tile - 1) // tile, max(self.hds, 1), 1)
        self.block_v_ds = (1, tile, 1)
        self.grid_v_ds = (max(self.wds, 1), (self.hds + tile - 1) // tile, 1)
        self.shared_h_ds = (tile + 2 * gf_radius) * 4
        self.shared_v_ds = (tile + 2 * gf_radius) * 4

        self._pin = cp.cuda.alloc_pinned_memory(h * w * 3)
        self._pinned = np.frombuffer(self._pin, np.uint8, h * w * 3).reshape(h, w, 3)

    def set_size(self, w, h):
        if w != self.w or h != self.h:
            self._alloc(w, h)

    def _run_kernels(self):
        """Launch the full DCP kernel sequence on self.hazy -> self.dehazed."""
        w, h, wds, hds = self.w, self.h, self.wds, self.hds
        N, Nds = self.N, self.Nds
        i32, f32 = np.int32, np.float32
        k = self.k
        r = i32(self.gf_radius)

        k["dark_channel_min_rgb_kernel"](self.g2d, self.b2d,
            (self.hazy, self.min_rgb, i32(w), i32(h), i32(3)))
        k["min_filter_horizontal_kernel"](self.g2d, self.b2d,
            (self.min_rgb, self.min_rgb_h, i32(w), i32(h), i32(self.patch_radius)))
        k["min_filter_vertical_kernel"](self.g2d, self.b2d,
            (self.min_rgb_h, self.dark, i32(w), i32(h), i32(self.patch_radius)))

        self.best.fill(0)
        k["estimate_atmospheric_light_kernel"](self.g1d, self.b1d,
            (self.dark, self.hazy, self.best, i32(w), i32(h)))
        val = int(self.best.get()[0])
        A_r = float((val >> 48) & 0xff)
        A_g = float((val >> 40) & 0xff)
        A_b = float((val >> 32) & 0xff)

        k["estimate_raw_transmission_kernel"](self.g2d, self.b2d,
            (self.dark, self.raw_t, f32(A_r), f32(A_g), f32(A_b), f32(self.omega),
             i32(w), i32(h)))
        k["rgb_to_grayscale_kernel"](self.g2d, self.b2d,
            (self.hazy, self.guid, i32(w), i32(h), i32(3)))

        k["downsample2x_kernel"](self.g2d_ds, self.b2d_ds,
            (self.guid, self.guid_ds, i32(w), i32(h)))
        k["downsample2x_kernel"](self.g2d_ds, self.b2d_ds,
            (self.raw_t, self.raw_t_ds, i32(w), i32(h)))

        def box(src, dst):
            k["box_filter_horizontal_kernel"](self.grid_h_ds, self.block_h_ds,
                (src, self.tmp_ds, i32(wds), i32(hds), r), shared_mem=self.shared_h_ds)
            k["box_filter_vertical_kernel"](self.grid_v_ds, self.block_v_ds,
                (self.tmp_ds, dst, i32(wds), i32(hds), r), shared_mem=self.shared_v_ds)

        box(self.guid_ds, self.mean_I)
        box(self.raw_t_ds, self.mean_P)
        k["elementwise_square_kernel"](self.g1d_ds, self.b1d,
            (self.guid_ds, self.I_sq, i32(Nds)))
        box(self.I_sq, self.mean_II)
        k["elementwise_multiply_kernel"](self.g1d_ds, self.b1d,
            (self.guid_ds, self.raw_t_ds, self.I_x_P, i32(Nds)))
        box(self.I_x_P, self.mean_IP)

        k["calc_ab_kernel"](self.g1d_ds, self.b1d,
            (self.mean_I, self.mean_P, self.mean_II, self.mean_IP, f32(self.gf_eps),
             self.a_map, self.b_map, i32(Nds)))
        box(self.a_map, self.mean_a)
        box(self.b_map, self.mean_b)
        k["calc_refined_q_kernel"](self.g1d_ds, self.b1d,
            (self.mean_a, self.mean_b, self.guid_ds, self.refined_ds, i32(Nds)))
        k["upsample2x_kernel"](self.g2d, self.b2d,
            (self.refined_ds, self.refined, i32(w), i32(h)))
        k["final_dehazing_kernel"](self.g2d, self.b2d,
            (self.hazy, self.refined, f32(A_r), f32(A_g), f32(A_b), f32(self.t0),
             self.dehazed, i32(w), i32(h), i32(3)))

    def dehaze(self, img_bgr: np.ndarray) -> np.ndarray:
        """Full dehaze: resize-to-proc (if needed) + H2D + kernels + D2H.
        Returns a uint8 BGR image at processing resolution."""
        if img_bgr.shape[1] != self.w or img_bgr.shape[0] != self.h:
            img_bgr = cv2.resize(img_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        np.copyto(self._pinned, np.ascontiguousarray(img_bgr))
        self.hazy.set(self._pinned)
        self._run_kernels()
        cp.cuda.runtime.deviceSynchronize()
        return cp.asnumpy(self.dehazed)

    # ---- timing utilities ----
    def time_gpu_kernels(self, img_bgr: np.ndarray, iters: int = 50, warmup: int = 10):
        """Pure GPU-kernel time (resize+H2D done once, kernels timed via events)."""
        if img_bgr.shape[1] != self.w or img_bgr.shape[0] != self.h:
            img_bgr = cv2.resize(img_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        self.hazy.set(np.ascontiguousarray(img_bgr))
        for _ in range(warmup):
            self._run_kernels()
        cp.cuda.runtime.deviceSynchronize()
        start, end = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        for _ in range(iters):
            self._run_kernels()
        end.record()
        end.synchronize()
        return cp.cuda.get_elapsed_time(start, end) / iters  # ms/frame


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--clean", default=None, help="matching clean image for PSNR/SSIM")
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print("could not read", args.image); sys.exit(1)
    h, w = img.shape[:2]
    pw, ph = proc_size_for(w, h)
    print(f"input {w}x{h} -> proc {pw}x{ph}")
    dcp = CudaDCP(pw, ph)
    print("NVRTC compile OK, kernels loaded:", len(dcp.k))

    out = dcp.dehaze(img)
    print("dehazed shape:", out.shape, "dtype:", out.dtype,
          "mean:", float(out.mean()))
    if args.save:
        cv2.imwrite(args.save, out)
        print("saved ->", args.save)

    # timings
    full = []
    for _ in range(30):
        t0 = time.perf_counter(); dcp.dehaze(img); full.append((time.perf_counter()-t0)*1000)
    gpu_ms = dcp.time_gpu_kernels(img, iters=100, warmup=20)
    print(f"GPU-kernel only: {gpu_ms:.3f} ms  ({1000/gpu_ms:.1f} FPS)")
    full = np.array(full[5:])
    print(f"full dehaze stage (resize+H2D+kernels+D2H): {full.mean():.3f} ms "
          f"(median {np.median(full):.3f})  ({1000/full.mean():.1f} FPS)")

    # dark channel mean of output (fog proxy)
    dcm = float(np.min(out, axis=2).mean())
    print("output dark-channel mean (lower=clearer):", round(dcm, 2))

    if args.clean:
        clean = cv2.imread(args.clean)
        if clean is not None:
            clean_r = cv2.resize(clean, (out.shape[1], out.shape[0]))
            from skimage.metrics import peak_signal_noise_ratio as psnr
            from skimage.metrics import structural_similarity as ssim
            p = psnr(clean_r, out, data_range=255)
            s = ssim(clean_r, out, channel_axis=2, data_range=255)
            print(f"vs clean: PSNR={p:.2f} dB  SSIM={s:.4f}")
