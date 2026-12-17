"""Provenance of the CUDA-FADE numbers in the paper: agreement with the reference pyfade and latency, written to CSV.

Agreement: the pipeline's CUDA-FADE (real_time_dehazing_OD/src/fade_cuda.py) and the PyTorch port
(benchmark/paper_scripts/fade/gpu_fade.py) vs pyfade on 300 images (6 sets x 50, a
random.Random(1) draw), each image at its native size.
Latency: median / p95 over 50 runs after 5 warm-ups on 20 RTTS-test frames, for CUDA-FADE at (a) the downscaled gate
frame (long side 512, as in the pipeline) and (b) 1024x512; pyfade CPU (single process, numba) median over the 20
frames at the same two sizes.
Outputs: benchmark/results/fade_agreement.csv, fade_latency.csv."""
import csv, glob, random, sys, time
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import pearsonr, spearmanr

PROJ = Path("/path/to/repo"); RES = PROJ / "benchmark/results"
sys.path.insert(0, str(PROJ / "real_time_dehazing_OD")); sys.path.insert(0, str(PROJ / "benchmark/paper_scripts/fade"))
import pyfade
from src.fade_cuda import build as fade_build
import gpu_fade as T

B = Path.home() / "dehaze_bench"; rng = random.Random(1)
sets = {
    "RTTS": sorted(glob.glob(str(B / "rtts_strata/raw/images/*.png"))),
    "FoggyDriving": sorted(glob.glob(str(B / "fd_full/raw/images/*.png"))),
    "synth_b005": sorted(glob.glob(str(B / "foggy_cs_native/leftImg8bit_foggy/val/*/*beta_0.005.png"))),
    "synth_b01": sorted(glob.glob(str(B / "foggy_cs_native/leftImg8bit_foggy/val/*/*beta_0.01.png"))),
    "synth_b02": sorted(glob.glob(str(B / "foggy_cs_native/leftImg8bit_foggy/val/*/*beta_0.02.png"))),
    "chamber": [p for p in glob.glob(str(B / "fc_exp/**/*.png"), recursive=True) if "label" not in p.lower()],
}
fade = fade_build(device=0)
rows, R, C, P = [], [], [], []
for name, paths in sets.items():
    rng.shuffle(paths); paths = paths[:50]
    if not paths:
        print(f"{name}: no files", flush=True); continue
    ref = np.array([pyfade.fade_image(p) for p in paths])
    imgs = [pyfade.load_image(p) for p in paths]
    cu = np.array([fade(np.ascontiguousarray(im)) for im in imgs])
    pt = np.array([T.fade_gpu(im) for im in imgs])
    for tag, x in (("cuda", cu), ("torch", pt)):
        re = np.abs(x - ref) / np.abs(ref)
        rows.append(dict(set=name, impl=tag, n=len(ref), pearson=round(float(pearsonr(ref, x)[0]), 6),
                         mean_rel_err_pct=round(float(re.mean() * 100), 4), max_rel_err_pct=round(float(re.max() * 100), 4)))
        print(rows[-1], flush=True)
    R += list(ref); C += list(cu); P += list(pt)
R, C, P = map(np.array, (R, C, P))
for tag, x in (("cuda", C), ("torch", P)):
    re = np.abs(x - R) / np.abs(R)
    rows.append(dict(set="ALL", impl=tag, n=len(R), pearson=round(float(pearsonr(R, x)[0]), 6),
                     mean_rel_err_pct=round(float(re.mean() * 100), 4), max_rel_err_pct=round(float(re.max() * 100), 4)))
    print(rows[-1], "spearman", round(float(spearmanr(R, x)[0]), 6), flush=True)
with open(RES / "fade_agreement.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

frames = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in sorted(sets["RTTS"])[:20]]
def down(rgb):
    h, w = rgb.shape[:2]; s = 512 / max(h, w)
    return cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
sizes = {"gate frame (long side 512)": [np.ascontiguousarray(down(f)) for f in frames],
         "1024x512": [np.ascontiguousarray(cv2.resize(f, (1024, 512), interpolation=cv2.INTER_AREA)) for f in frames]}
lat = []
for sz, ims in sizes.items():
    for im in ims[:5]: fade(im)
    ts = []
    for k in range(50):
        im = ims[k % len(ims)]; t0 = time.perf_counter(); fade(im); ts.append((time.perf_counter() - t0) * 1000)
    pyfade.fade_array(ims[0])                                                   # numba warm-up
    tc = []
    for im in ims:
        t0 = time.perf_counter(); pyfade.fade_array(im); tc.append((time.perf_counter() - t0) * 1000)
    lat.append(dict(size=sz, hw=f"{ims[0].shape[1]}x{ims[0].shape[0]}", cuda_med_ms=round(float(np.median(ts)), 2),
                    cuda_p95_ms=round(float(np.percentile(ts, 95)), 2), cpu_pyfade_med_ms=round(float(np.median(tc)), 1),
                    speedup=round(float(np.median(tc) / np.median(ts)), 1)))
    print(lat[-1], flush=True)
with open(RES / "fade_latency.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(lat[0])); w.writeheader(); w.writerows(lat)
print("FADE_PROVENANCE_DONE", flush=True)
