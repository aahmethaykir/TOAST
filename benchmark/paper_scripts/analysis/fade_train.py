"""FADE (same pyfade scorer as fade_score.py) on the RTTS TRAIN split, so the gate threshold can be
calibrated on held-out data instead of on the test set. Also scores the
transmission proxy mean(1-t) (the 37-FPS gate) on RTTS train + test and Foggy Driving."""
import csv, sys, time
from pathlib import Path
import cv2, numpy as np
from pyfade import fade
sys.path.insert(0, "/path/to/repo/real_time_dehazing_OD")
from src.selective_dehaze import dehaze as selective

H = Path.home() / "dehaze_bench"; RES = Path("/path/to/repo/benchmark/results")
tr = H / "abc/A_raw/images/train"
files = sorted({p.stem: p for p in list(tr.glob("*.png")) + list(tr.glob("*.jpg"))}.values())
print(f"RTTS train: {len(files)} unique images", flush=True)
rows = []; t0 = time.time()
for i, f in enumerate(files, 1):
    try: v = float(fade(str(f)))
    except Exception as e: v = float("nan"); print("err", f, e)
    rows.append((f.stem, v))
    if i % 500 == 0: print(f"  fade {i}/{len(files)} ({(time.time()-t0)/i:.2f}s/img)", flush=True)
with open(RES / "rtts_train_fade.csv", "w", newline="") as fp:
    w = csv.writer(fp); w.writerow(["stem", "fade"]); w.writerows(rows)
vals = np.array([v for _, v in rows if v == v]); print("train FADE quantiles 25/50/75/90:", np.round(np.quantile(vals, [.25, .5, .75, .9]), 3), flush=True)

# transmission proxy (what the 37-FPS pipeline gates on), on the images the detector sees
def proxy_rows(paths):
    out = []
    for p in paths:
        im = cv2.imread(str(p))
        if im is None: continue
        if max(im.shape[:2]) > 1024: s = 1024 / max(im.shape[:2]); im = cv2.resize(im, (int(im.shape[1]*s), int(im.shape[0]*s)))
        out.append((Path(p).stem, selective(im, return_haze=True)[1]))
    return out
for name, paths in (("rtts_train", files), ("rtts_test", sorted((H / "rtts_strata/raw/images").glob("*.png"))),
                    ("fd_full", sorted((H / "fd_full/raw/images").glob("*.png")))):
    pr = proxy_rows(paths)
    with open(RES / f"{name}_proxy.csv", "w", newline="") as fp:
        w = csv.writer(fp); w.writerow(["stem", "proxy"]); w.writerows(pr)
    print(f"proxy {name}: {len(pr)} imgs", flush=True)
print("FADE_TRAIN_DONE", flush=True)
