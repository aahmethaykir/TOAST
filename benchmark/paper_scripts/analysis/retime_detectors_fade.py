"""Latency of the fog score and of the detectors, one session, GPU otherwise idle.
(a) CUDA-FADE on the pipeline's downscaled gate frame: Foggy Cityscapes beta=0.02 frames resized to 1024x512 and then
    to 512x256 (as in the pipeline); median / p95 over 100 frames after 10 warm-ups, plus pyfade CPU on 20 of them.
(b) Detectors on RTTS (25 frames x 4 passes after 3 warm-ups, batch 1, 1024 px, median per frame): YOLO11-m and
    RT-DETR-L as TensorRT FP16 engines, RF-DETR-B in PyTorch.
Output: benchmark/results/latency_detectors_fade.csv"""
import csv, sys, time
from pathlib import Path

import cv2
import numpy as np

PROJ = Path("/path/to/repo"); B = Path.home() / "dehaze_bench"
sys.path.insert(0, str(PROJ / "real_time_dehazing_OD"))
rows = []


def stat(ts):
    return round(float(np.median(ts)), 2), round(float(np.percentile(ts, 95)), 2)


import pyfade
from src.fade_cuda import build as fade_build
fade = fade_build(device=0)
FOG = PROJ / "Foggy_CityScapes_Dataset/leftImg8bit_foggy/val"
paths = sorted(FOG.glob("*/*beta_0.02.png"))[:110]
gate = [np.ascontiguousarray(cv2.resize(cv2.resize(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB), (1024, 512),
        interpolation=cv2.INTER_AREA), (512, 256), interpolation=cv2.INTER_AREA)) for p in paths]
for im in gate[:10]: fade(im)
ts = []
for im in gate[10:]:
    t0 = time.perf_counter(); fade(im); ts.append((time.perf_counter() - t0) * 1000)
pyfade.fade_array(gate[0]); tc = []
for im in gate[10:30]:
    t0 = time.perf_counter(); pyfade.fade_array(im); tc.append((time.perf_counter() - t0) * 1000)
med, p95 = stat(ts)
rows.append(dict(item="CUDA-FADE, gate frame 512x256 (Foggy Cityscapes)", med_ms=med, p95_ms=p95,
                 note=f"pyfade CPU median {np.median(tc):.1f} ms ({np.median(tc) / med:.0f}x)"))
print(rows[-1], flush=True)
del fade

files = [str(p) for p in sorted((B / "rtts_strata/raw/images").glob("*.png"))[:25]]


def bench(fn):
    for f in files[:3]: fn(f)
    ts = []
    for _ in range(4):
        for f in files:
            t0 = time.perf_counter(); fn(f); ts.append((time.perf_counter() - t0) * 1000)
    return stat(ts)


from ultralytics import YOLO, RTDETR
for name, (w, cls) in {"YOLO11-m": ("yolo11m.engine", YOLO), "RT-DETR-L": ("rtdetr-l.engine", RTDETR)}.items():
    eng = B / w
    if not eng.exists():
        rows.append(dict(item=f"{name} TensorRT FP16", med_ms="", p95_ms="", note="engine missing")); continue
    m = cls(str(eng), task="detect") if cls is YOLO else cls(str(eng))
    med, p95 = bench(lambda f: m.predict(f, imgsz=1024, verbose=False))
    rows.append(dict(item=f"{name} TensorRT FP16, 1024 px, batch 1 (predict() call incl. pre/post)", med_ms=med,
                     p95_ms=p95, note="RTTS 25 frames x 4")); print(rows[-1], flush=True)
    del m
from PIL import Image
from rfdetr import RFDETRBase
model = RFDETRBase()
ims = {f: Image.open(f).convert("RGB") for f in files}
med, p95 = bench(lambda f: model.predict(ims[f], threshold=0.5))
rows.append(dict(item="RF-DETR-B PyTorch GPU (predict() call)", med_ms=med, p95_ms=p95, note="RTTS 25 frames x 4"))
print(rows[-1], flush=True)
with open(PROJ / "benchmark/results/latency_detectors_fade.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("RETIME_DONE", flush=True)
