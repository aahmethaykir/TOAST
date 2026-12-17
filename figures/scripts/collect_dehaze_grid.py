"""Data for fig_dehaze_grid (make_findings.py): three RTTS test frames (light / medium / dense fog by FADE) through six
front-ends, with the detections of the detector of Table rttsdehaze (YOLO26-m trained on raw RTTS, abc_A_raw).

Frame rule (fixed before looking at any output): FADE bands from the paper's two thresholds,
  light  = FADE <= 2.3961 (no foggier than the foggiest of 1,000 clear frames),
  medium = 2.3961 < FADE < gate (Q75 of RTTS-train FADE, the fog gate),
  dense  = FADE >= gate.
Eligible frames: 4 to 12 labelled boxes, width >= 640 px, width/height in [1.3, 1.9] (same panel shape).
In each band take the eligible frame whose FADE is closest to the band's median FADE (median over all band frames).

Front-ends: raw, DCP+gamma and selective are the cached inputs of the table (abc/B_uniform, abc/C_selective);
CLAHE, DEA-Net (OTS) and DehazeFormer-T are regenerated with the same benchmark/methods wrappers as
paper_scripts/analysis/rttsdehaze_perimage.py. Detection: predict(imgsz=1024, conf=0.5, iou=0.7). A detection is a hit
when it overlaps an unmatched labelled box of the same class by IoU >= 0.5 (greedy by score). FADE (pyfade) of every
panel is also stored. GPU use: three frames, a few seconds.

Run in WSL:  nice -n 19 ~/dehaze_bench/venv/bin/python collect_dehaze_grid.py
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

PROJ = Path("/path/to/repo")
sys.path.insert(0, str(PROJ))
RES = PROJ / "benchmark/results"
ABC = Path.home() / "dehaze_bench/abc"
RAW, LBL = ABC / "A_raw/images/test", ABC / "A_raw/labels/test"
DET = PROJ / "dehazing_app/runs/detect/abc_A_raw/weights/best.pt"
OUT = Path(__file__).resolve().parent.parent / "data" / "dehaze_grid"
CLEAR_MAX = 2.3961  # FADE of the foggiest of the 1,000 clear frames (clear_frames_fade.csv)
CACHED = {"raw": RAW, "dcp_gamma": ABC / "B_uniform/images/test", "selective": ABC / "C_selective/images/test"}
ORDER = ["raw", "dcp_gamma", "clahe", "selective", "dea", "dhf_t"]


def read_col(p, col):
    with open(p) as fh:
        return {r["stem"]: float(r[col]) for r in csv.DictReader(fh)}


def labels(stem, w, h):
    out = []
    for ln in (LBL / f"{stem}.txt").read_text().split("\n"):
        if not ln.strip():
            continue
        c, cx, cy, bw, bh = ln.split()[:5]
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        out.append([int(c), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def match(preds, gts):
    used = [False] * len(gts); hits = []
    for p in sorted(preds, key=lambda p: -p[1]):
        best, bj = 0.5, -1
        for j, g in enumerate(gts):
            if not used[j] and g[0] == p[0]:
                v = iou(p[2:], g[1:])
                if v >= best:
                    best, bj = v, j
        if bj >= 0:
            used[bj] = True
        hits.append(bj >= 0)
    return sum(hits), [p + [h] for p, h in zip(sorted(preds, key=lambda p: -p[1]), hits)]


def pick_frames():
    fade = read_col(RES / "rtts_test_fade.csv", "fade")
    gate = float(np.quantile(list(read_col(RES / "rtts_train_fade.csv", "fade").values()), .75))
    bands = {"light": lambda f: f <= CLEAR_MAX, "medium": lambda f: CLEAR_MAX < f < gate, "dense": lambda f: f >= gate}
    picks = {}
    for name, inside in bands.items():
        band = {s: f for s, f in fade.items() if inside(f)}
        med = float(np.median(list(band.values())))
        best = None
        for s, f in sorted(band.items(), key=lambda kv: abs(kv[1] - med)):
            p = next((RAW / f"{s}{e}" for e in (".png", ".jpg") if (RAW / f"{s}{e}").exists()), None)
            if p is None:
                continue
            w, h = Image.open(p).size
            n = len(labels(s, w, h))
            if 4 <= n <= 12 and w >= 640 and 1.3 <= w / h <= 1.9:
                best = (s, f, p.name, n, w, h)
                break
        picks[name] = dict(stem=best[0], fade_csv=best[1], file=best[2], n_gt=best[3], size=[best[4], best[5]],
                           band_n=len(band), band_median=med)
        print(name, picks[name], flush=True)
    return picks, gate


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    picks, gate = pick_frames()
    from pyfade import fade as pyfade
    from ultralytics import YOLO
    from benchmark.methods import clahe, dea_net, dehazeformer
    dev = torch.device("cuda")
    gens = {"clahe": clahe.build()}
    imgs = {}
    for b, info in picks.items():
        for tag in ORDER:
            if tag in CACHED:
                imgs[(b, tag)] = cv2.imread(str(CACHED[tag] / info["file"]))
        raw = imgs[(b, "raw")]
        imgs[(b, "clahe")] = gens["clahe"](raw)
    for tag, mk in [("dea", lambda: dea_net.build(dev)), ("dhf_t", lambda: dehazeformer.build(dev, variant="t"))]:
        fn = mk()
        print(tag, fn.method_name, flush=True)
        for b in picks:
            imgs[(b, tag)] = fn(imgs[(b, "raw")])
        del fn; torch.cuda.empty_cache()
    # check: is the cached DEA-Net folder (abc/E_dea) the same output as a fresh DEA-Net run?
    dea_check = {}
    for b, info in picks.items():
        e = cv2.imread(str(ABC / "E_dea/images/test" / info["file"]))
        f = imgs[(b, "dea")]
        dea_check[info["stem"]] = None if e is None or e.shape != f.shape else float(
            np.abs(e.astype(int) - f.astype(int)).mean())
    print("E_dea vs fresh DEA-Net, mean abs diff (0-255):", dea_check, flush=True)
    det = YOLO(str(DET))
    rec = dict(rule=__doc__.split("\n\n")[1], gate_q75=gate, clear_max=CLEAR_MAX, detector=str(DET.relative_to(PROJ)),
               predict=dict(imgsz=1024, conf=0.5, iou=0.7), dea_ecache_absdiff=dea_check, frames={})
    for b, info in picks.items():
        fr = dict(info, panels={})
        for tag in ORDER:
            im = imgs[(b, tag)]
            h, w = im.shape[:2]
            fn = OUT / f"{info['stem']}__{tag}.png"
            cv2.imwrite(str(fn), im)
            gts = labels(info["stem"], w, h)
            r = det.predict(im, imgsz=1024, conf=0.5, iou=0.7, verbose=False)[0].boxes
            preds = [[int(c), float(s)] + [float(v) for v in xy] for c, s, xy in
                     zip(r.cls.tolist(), r.conf.tolist(), r.xyxy.tolist())]
            n_tp, preds = match(preds, gts)
            fr["panels"][tag] = dict(file=fn.name, size=[w, h], fade=float(pyfade(str(fn))), gt=gts, pred=preds,
                                     n_gt=len(gts), n_pred=len(preds), n_tp=n_tp)
            print(b, tag, f"fade={fr['panels'][tag]['fade']:.3f} found {n_tp}/{len(gts)} boxes={len(preds)}", flush=True)
        rec["frames"][b] = fr
    rec["names"] = {int(k): v for k, v in det.names.items()}
    (OUT.parent / "dehaze_grid.json").write_text(json.dumps(rec, indent=1))
    print("wrote", OUT.parent / "dehaze_grid.json")


if __name__ == "__main__":
    main()
