"""Real-time gated dehazing + object-detection pipeline.

For every frame:
    fog score (real-time GPU-FADE [torch] or CUDA-kernel FADE, or a near-free
               dark-channel/transmission proxy)
        -> gate: dehaze only if the frame is foggy
            -> dehazing:  "selective" (the paper's exact selective DCP, reproducible)
                       or "cuda"      (the paper's hand-tuned CUDA DCP, real-time)
                -> object detection (Ultralytics YOLO; .pt or TensorRT .engine)
                    -> draw boxes + FPS / fog overlay

Components (the same code as the experiments):
  - src/gpu_fade.py             (real-time GPU-FADE, torch)
  - src/fade_cuda.py + .cu      (the same FADE metric as hand-tuned CUDA kernels)
  - src/selective_dehaze.py     (selective transform, from abc_prep.py -> abc/C_selective)
  - src/dcp_cuda.py + .cu       (hand-tuned CUDA Dark Channel Prior, the real-time path)
"""
import time
import cv2
import numpy as np

from .selective_dehaze import dehaze as _selective_dehaze


def _quick_haze(bgr, scale=0.25):
    """Near-free fog proxy: mean of (1 - dark channel) on a downscaled frame."""
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    dark = small.min(2).astype(np.float32) / 255.0
    return float(1.0 - dark.mean())


class RealTimeDehazeOD:
    def __init__(self, weights="yolo26m.pt", gate="fade", fade_thr=0.45, proxy_thr=0.55,
                 conf=0.25, imgsz=1024, device=None, dehazer="selective"):
        """
        weights : Ultralytics YOLO weights -- a .pt file or a TensorRT .engine.
        dehazer : "selective"      -> exact paper selective DCP (numpy; reproduces abc/C_selective)
                  "selective-gpu"  -> real-time selective dehazer (torch ops on the GPU)
                  "selective-cuda" -> real-time selective dehazer as hand-tuned CUDA kernels
                  "cuda"           -> hand-tuned CUDA plain DCP (no selective blend)
        gate    : "fade"      -> GPU-FADE (torch) > fade_thr
                  "fade-cuda" -> hand-tuned CUDA-kernel FADE > fade_thr (same metric, ~2x faster)
                  "proxy"     -> dark-channel proxy > proxy_thr
                  "always" | "off"
        """
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.gate = gate
        self.fade_thr = fade_thr
        self.proxy_thr = proxy_thr
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

        # ---- dehazer backend ----
        self.dehazer = dehazer
        if dehazer == "cuda":
            try:
                from .dcp_cuda import build as _build_cuda
                self._dehaze = _build_cuda(device="cuda")          # dehaze(bgr_u8) -> bgr_u8 (plain DCP)
            except Exception as e:
                print(f"[pipeline] CUDA DCP unavailable ({e}); using the exact selective (numpy) dehazer.")
                self._dehaze = _selective_dehaze
                self.dehazer = "selective"
        elif dehazer == "selective-gpu":
            try:
                import torch  # noqa: F401
                from .selective_dehaze_gpu import TorchSelectiveDehazer
                dev = "cpu" if str(device) == "cpu" else "cuda"
                self._dehaze = TorchSelectiveDehazer(device=dev)   # real-time GPU selective
            except Exception as e:
                print(f"[pipeline] GPU selective unavailable ({e}); using the exact selective (numpy) dehazer.")
                self._dehaze = _selective_dehaze
                self.dehazer = "selective"
        elif dehazer == "selective-cuda":
            try:
                from .selective_cuda import build as _build_sel_cuda
                self._dehaze = _build_sel_cuda(device="cuda")      # hand-tuned CUDA-kernel selective
            except Exception as e:
                print(f"[pipeline] CUDA selective unavailable ({e}); using the exact selective (numpy) dehazer.")
                self._dehaze = _selective_dehaze
                self.dehazer = "selective"
        else:
            self._dehaze = _selective_dehaze

        # ---- fog gate ----
        self._fade = None
        if gate == "fade":
            try:
                from .gpu_fade import fade_gpu
                self._fade = fade_gpu
            except Exception as e:
                print(f"[pipeline] GPU-FADE unavailable ({e}); falling back to the dark-channel proxy gate.")
                self.gate = "proxy"
        elif gate == "fade-cuda":
            try:
                from .fade_cuda import build as _build_fade_cuda
                self._fade = _build_fade_cuda(device=0)            # hand-tuned CUDA-kernel FADE (~2x faster)
            except Exception as e:
                print(f"[pipeline] CUDA-FADE unavailable ({e}); falling back to GPU-FADE (torch).")
                try:
                    from .gpu_fade import fade_gpu
                    self._fade = fade_gpu
                    self.gate = "fade"
                except Exception as e2:
                    print(f"[pipeline] GPU-FADE unavailable ({e2}); falling back to the dark-channel proxy gate.")
                    self.gate = "proxy"

    def process_frame(self, bgr):
        t0 = time.perf_counter()
        fog_score, gate_on, used_proxy = None, False, False

        if self.gate == "off":
            pass
        elif self.gate == "always":
            gate_on = True
        elif self.gate == "proxy":
            fog_score = _quick_haze(bgr); used_proxy = True
            gate_on = fog_score > self.proxy_thr
        else:  # "fade"
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]                       # fog density is global -> gate on a
            if max(h, w) > 512:                        # downscaled, sub-MP frame (real-time FADE)
                s = 512.0 / max(h, w)
                rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            fog_score = self._fade(rgb)
            gate_on = fog_score > self.fade_thr

        proc = self._dehaze(bgr) if gate_on else bgr

        kw = dict(conf=self.conf, imgsz=self.imgsz, verbose=False)
        if self.device is not None:
            kw["device"] = self.device
        res = self.model.predict(proc, **kw)[0]
        annotated = res.plot()
        dt = time.perf_counter() - t0
        info = {"fps": 1.0 / dt if dt > 0 else 0.0, "fog_score": fog_score,
                "gate_on": gate_on, "used_proxy": used_proxy, "n_obj": len(res.boxes), "ms": dt * 1000}
        return annotated, info

    @staticmethod
    def draw_overlay(frame, info, fps_smoothed=None):
        h, w = frame.shape[:2]
        scale = max(0.6, w / 1600.0)
        pad = int(10 * scale)
        fps = fps_smoothed if fps_smoothed is not None else info["fps"]
        lines = [f"FPS: {fps:4.1f}"]
        if info["fog_score"] is not None:
            tag = "PROXY" if info["used_proxy"] else "FADE"
            state = "FOGGY -> dehaze ON" if info["gate_on"] else "clear -> raw"
            lines.append(f"{tag}: {info['fog_score']:.2f}  ({state})")
        else:
            lines.append("dehaze ON" if info["gate_on"] else "dehaze OFF")
        lines.append(f"objects: {info['n_obj']}")

        fs = 0.9 * scale; th = max(1, int(2 * scale))
        sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0] for t in lines]
        bw = max(s[0] for s in sizes) + 2 * pad
        lh = max(s[1] for s in sizes) + int(12 * scale)
        ov = frame.copy()
        cv2.rectangle(ov, (0, 0), (bw, lh * len(lines) + pad), (0, 0, 0), -1)
        frame = cv2.addWeighted(ov, 0.45, frame, 0.55, 0)
        y = lh
        for t in lines:
            col = (0, 255, 0) if t.startswith("FPS") else (255, 255, 255)
            if "dehaze ON" in t or "FOGGY" in t:
                col = (60, 200, 255)
            cv2.putText(frame, t, (pad, y), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
            y += lh
        return frame
