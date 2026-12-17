"""Matched-resolution latency for every front-end, in ONE session.

Input: the same 100 Foggy Cityscapes beta=0.02 frames, resized to 1024x512 (the selective front-end's
processing size and the detector's 1024-px input). Per method: end-to-end call latency (uint8 BGR in ->
uint8 BGR out, including host<->device transfers; GPU work is synchronised because the result is copied
back to the host), median and p95 over 100 frames after 10 warm-up frames. Learned models are also timed
under torch.autocast(fp16) as a best case (reported only if the output stays finite and close to fp32).
DEA-Net is also timed at the native 2048x1024.
Also: agreement between CUDA-FADE on the downscaled gate frame (<=512 px) and on the full frame."""
import csv, sys, time
from pathlib import Path
import cv2, numpy as np, torch
PROJ = Path("/path/to/repo")
sys.path.insert(0, str(PROJ / "benchmark")); sys.path.insert(0, str(PROJ / "real_time_dehazing_OD"))
FOG = PROJ / "Foggy_CityScapes_Dataset/leftImg8bit_foggy/val"
MIXED = PROJ / "Foggy_CityScapes_Dataset/mixed_domain_v2/images/val"
keys = sorted(p.name[:-len("_clean.png")] for p in MIXED.glob("*_clean.png"))[:110]
frames_native = [cv2.imread(str(FOG / k.split("_")[0] / f"{k}_leftImg8bit_foggy_beta_0.02.png")) for k in keys]
frames = [cv2.resize(f, (1024, 512), interpolation=cv2.INTER_AREA) for f in frames_native]

def timeit(fn, imgs, warm=10):
    for im in imgs[:warm]: fn(im)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    ts = []
    for im in imgs[warm:]:
        t0 = time.perf_counter(); fn(im)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))

from src.selective_cuda import build as sel_cuda
from src.dcp_cuda import build as dcp_cuda
from methods import aod_net, coa, dea_net, dehazeformer, ipc_dehaze, clahe
M = {"selective (ours, CUDA)": sel_cuda(device="cuda"), "DCP (plain, CUDA)": dcp_cuda(device="cuda"),
     "CLAHE (CPU)": clahe.build(), "AOD-Net": aod_net.build("cuda"), "CoA": coa.build("cuda"),
     "DEA-Net": dea_net.build("cuda"), "DehazeFormer-T": dehazeformer.build("cuda", "t"),
     "DehazeFormer-S": dehazeformer.build("cuda", "s"), "IPC-Dehaze": ipc_dehaze.build("cuda")}
LEARNED = {"AOD-Net", "CoA", "DEA-Net", "DehazeFormer-T", "DehazeFormer-S", "IPC-Dehaze"}
rows = []
for name, fn in M.items():
    med, p95 = timeit(fn, frames)
    row = dict(method=name, res="1024x512", fp32_med_ms=round(med, 1), fp32_p95_ms=round(p95, 1), fp16_med_ms="", fp16_p95_ms="")
    if name in LEARNED:
        try:
            ref = fn(frames[0])
            with torch.autocast("cuda", dtype=torch.float16): o16 = fn(frames[0])
            ok = np.isfinite(o16).all() and np.abs(o16.astype(int) - ref.astype(int)).mean() < 4
            if ok:
                def f16(im):
                    with torch.autocast("cuda", dtype=torch.float16): return fn(im)
                m16, q16 = timeit(f16, frames); row.update(fp16_med_ms=round(m16, 1), fp16_p95_ms=round(q16, 1))
            else: row["fp16_med_ms"] = "unstable"
        except Exception as e: row["fp16_med_ms"] = f"error:{type(e).__name__}"
    rows.append(row); print(row, flush=True)
med, p95 = timeit(M["DEA-Net"], frames_native)
rows.append(dict(method="DEA-Net", res="2048x1024", fp32_med_ms=round(med, 1), fp32_p95_ms=round(p95, 1), fp16_med_ms="", fp16_p95_ms=""))
print(rows[-1], flush=True)
out = PROJ / "benchmark/results/latency_matched_1024.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("wrote", out, flush=True)

# CUDA-FADE: downscaled gate frame vs full frame, on the RTTS test images
from src.fade_cuda import build as fade_build
fade = fade_build(device=0)
from scipy.stats import spearmanr
H = Path.home() / "dehaze_bench"; fr, fd = [], []
for p in sorted((H / "rtts_strata/raw/images").glob("*.png")):
    rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB); h, w = rgb.shape[:2]
    fr.append(fade(rgb))
    s = 512 / max(h, w); small = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if max(h, w) > 512 else rgb
    fd.append(fade(small))
fr, fd = np.array(fr), np.array(fd)
top_full, top_down = fr >= np.quantile(fr, .75), fd >= np.quantile(fd, .75)
res = dict(n=len(fr), spearman=round(float(spearmanr(fr, fd)[0]), 4),
           top_quartile_agreement=round(float((top_full == top_down).mean()), 4),
           top_quartile_jaccard=round(float((top_full & top_down).sum() / (top_full | top_down).sum()), 4))
print("FADE downscaled-vs-full:", res, flush=True)
with open(PROJ / "benchmark/results/fade_downscale_agreement.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res.keys())); w.writeheader(); w.writerow(res)
print("RETIME_DONE", flush=True)
