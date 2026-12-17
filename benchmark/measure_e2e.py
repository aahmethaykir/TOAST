"""Real-time end-to-end speed of the DCP-CUDA + TensorRT-YOLO26m
pipeline, measured in a single process (the deployment scenario).

For each fog level (reported separately) and each detector:
  - dehaze_ms : CuPy DCP (resize+H2D+kernels+D2H), steady-state
  - det_ms    : TensorRT YOLO26m predict (letterbox+infer+NMS), steady-state
  - e2e_ms    : combined per-frame (dehaze -> detect)
  - e2e_fps   : 1000 / median(e2e_ms)

Frames are pre-loaded into RAM so timings reflect the compute pipeline of a
continuous video stream (camera/decoder already delivered the frame), not disk.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from dcp_cuda_cupy import CudaDCP, proc_size_for

PROJ = Path("/path/to/repo")
DS = PROJ / "Foggy_CityScapes_Dataset"
MIXED_VAL = DS / "mixed_domain_v2" / "images" / "val"
FOGGY_VAL = DS / "leftImg8bit_foggy" / "val"
BETA_FILE = {"005": "0.005", "010": "0.01", "020": "0.02"}
ENGINES = {
    "yolo26m_clean":  PROJ / "dehazing_app/runs/detect/yolo26m_clean_only-4/weights/best.engine",
    "yolo26m_no_dcp": PROJ / "dehazing_app/runs/detect/yolo26m_mixed_no_dcp/weights/best.engine",
    "yolo26m_mixed":  PROJ / "dehazing_app/runs/detect/yolo26m_mixed_v2/weights/best.engine",
}


def med_mean(a):
    a = np.asarray(a, float)
    return float(np.median(a)), float(np.mean(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="frames to preload per beta")
    ap.add_argument("--iters", type=int, default=300, help="timed iterations")
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--betas", default="005,010,020")
    ap.add_argument("--detectors", default="yolo26m_mixed,yolo26m_no_dcp,yolo26m_clean")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--full", type=int, default=0, help="1 = dehaze at native full resolution")
    ap.add_argument("--out", default=str(PROJ / "benchmark/results/e2e_speed.csv"))
    args = ap.parse_args()

    keys = sorted(p.name[:-len("_clean.png")] for p in MIXED_VAL.glob("*_clean.png"))[:args.n]
    dets = args.detectors.split(",")
    rows = []
    dcp = None

    for bkey in args.betas.split(","):
        bf = BETA_FILE[bkey]
        # preload foggy frames
        frames = []
        for key in keys:
            city = key.split("_")[0]
            p = FOGGY_VAL / city / f"{key}_leftImg8bit_foggy_beta_{bf}.png"
            im = cv2.imread(str(p))
            if im is not None:
                frames.append(im)
        if not frames:
            print(f"no frames for beta {bf}"); continue
        if dcp is None:
            if args.full:
                pw, ph = frames[0].shape[1], frames[0].shape[0]
            else:
                pw, ph = proc_size_for(frames[0].shape[1], frames[0].shape[0])
            dcp = CudaDCP(pw, ph)
            print(f"CudaDCP @ {pw}x{ph} (full={args.full})")

        # pre-dehaze all frames once (for detector-only timing on real dehazed input)
        dehazed = [dcp.dehaze(f) for f in frames]

        for det in dets:
            model = YOLO(str(ENGINES[det]), task="detect")
            # warmup
            for i in range(args.warmup):
                model.predict(dehazed[i % len(dehazed)], imgsz=args.imgsz, verbose=False)
            # detector-only steady state
            dts = []
            for i in range(args.iters):
                im = dehazed[i % len(dehazed)]
                t = time.perf_counter()
                model.predict(im, imgsz=args.imgsz, verbose=False)
                dts.append((time.perf_counter() - t) * 1000)
            # dehaze-only steady state
            for i in range(args.warmup):
                dcp.dehaze(frames[i % len(frames)])
            hts = []
            for i in range(args.iters):
                f = frames[i % len(frames)]
                t = time.perf_counter()
                dcp.dehaze(f)
                hts.append((time.perf_counter() - t) * 1000)
            # combined E2E steady state (dehaze -> detect)
            for i in range(args.warmup):
                model.predict(dcp.dehaze(frames[i % len(frames)]), imgsz=args.imgsz, verbose=False)
            ets = []
            for i in range(args.iters):
                f = frames[i % len(frames)]
                t = time.perf_counter()
                d = dcp.dehaze(f)
                model.predict(d, imgsz=args.imgsz, verbose=False)
                ets.append((time.perf_counter() - t) * 1000)

            hmed, hmean = med_mean(hts)
            dmed, dmean = med_mean(dts)
            emed, emean = med_mean(ets)
            row = {"detector": det, "beta": bf,
                   "dehaze_ms_med": round(hmed, 3), "dehaze_ms_mean": round(hmean, 3),
                   "det_ms_med": round(dmed, 3), "det_ms_mean": round(dmean, 3),
                   "e2e_ms_med": round(emed, 3), "e2e_ms_mean": round(emean, 3),
                   "e2e_fps_med": round(1000.0 / emed, 2),
                   "dehaze_fps_med": round(1000.0 / hmed, 2),
                   "det_fps_med": round(1000.0 / dmed, 2)}
            rows.append(row)
            print(f"[{det} b{bf}] dehaze {hmed:.2f}ms  det {dmed:.2f}ms  "
                  f"E2E {emed:.2f}ms = {row['e2e_fps_med']} FPS")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        [w.writerow(r) for r in rows]
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
