"""ACDC-fog as a third real-fog test set: 500 labelled fog images (train+val; the
Cityscapes-trained detectors never saw ACDC) with Cityscapes-class boxes, prepared EXACTLY like the RTTS
variants (rtts_strata_engines.make, resized to 1024 px): raw, dcp_gamma, dcp_plain, sel_combined, sel_trans.
FADE (pyfade, same scorer) and the transmission proxy are computed on the labelled images and on the 500
UNLABELLED fog test images, which serve as the held-out calibration set for the gate threshold."""
import csv, json, shutil, sys, tempfile, zipfile
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/path/to/repo/benchmark/paper_scripts/data_prep")
import rtts_strata_engines as RS                        # make(), dcp(), MAXDIM - identical preprocessing
from pyfade import fade
H = Path.home() / "dehaze_bench"; OUT = H / "acdc_strata"
RES = Path("/path/to/repo/benchmark/results")
ZIP = Path("/path/to/repo/ACDC/gt_detection_trainval.zip")
SRC = [H / "acdc_fog/rgb_anon", H / "acdc/rgb_anon"]
NAMES = ["person", "car", "train", "rider", "bicycle", "motorcycle", "bus", "truck"]
VARS = ["raw", "dcp_gamma", "dcp_plain", "sel_combined", "sel_trans"]
def src(fn):
    for r in SRC:
        if (r / fn).exists(): return r / fn
def load(bgr):
    h, w = bgr.shape[:2]
    if max(h, w) > RS.MAXDIM: s = RS.MAXDIM / max(h, w); bgr = cv2.resize(bgr, (int(w * s), int(h * s)))
    return bgr.astype(np.float32) / 255
def variant(im, v):
    if v == "dcp_plain": return RS.dcp(im)[0]
    return RS.make(im, v)
z = zipfile.ZipFile(ZIP); labelled, missing = [], 0
for split in ("train", "val"):
    d = json.loads(z.read(f"gt_detection/fog/instancesonly_fog_{split}_gt_detection.json"))
    cat = {c["id"]: NAMES.index(c["name"]) for c in d["categories"]}
    anns = {}
    for a in d["annotations"]:
        if not a.get("iscrowd", 0): anns.setdefault(a["image_id"], []).append(a)
    for im in d["images"]:
        p = src(im["file_name"])
        if p is None: missing += 1; continue
        labelled.append((p, im["width"], im["height"], [(cat[a["category_id"]], a["bbox"]) for a in anns.get(im["id"], [])]))
test = json.loads(z.read("gt_detection/fog/instancesonly_fog_test_image_info.json"))["images"]
test = [p for p in (src(im["file_name"]) for im in test) if p is not None]
print(f"ACDC fog: {len(labelled)} labelled images ({missing} missing), {len(test)} unlabelled test images", flush=True)
for v in VARS: (OUT / v / "images").mkdir(parents=True, exist_ok=True); (OUT / v / "labels").mkdir(parents=True, exist_ok=True)
rows = []
for n, (p, W, Hh, boxes) in enumerate(labelled, 1):
    stem = p.stem.replace("_rgb_anon", ""); im = load(cv2.imread(str(p)))
    lab = "".join(f"{c} {(x + w / 2) / W:.6f} {(y + h / 2) / Hh:.6f} {w / W:.6f} {h / Hh:.6f}\n" for c, (x, y, w, h) in boxes)
    for v in VARS:
        cv2.imwrite(str(OUT / v / "images" / f"{stem}.png"), (np.clip(variant(im, v), 0, 1) * 255).astype(np.uint8))
        (OUT / v / "labels" / f"{stem}.txt").write_text(lab)
    if n % 100 == 0: print(f"  variants {n}/{len(labelled)}", flush=True)
# FADE + proxy on the same 1024-px frames the detector sees: labelled (eval) and unlabelled test (calibration)
tmp = Path(tempfile.mkdtemp())
def score(bgr_path, as_is=False):
    im = cv2.imread(str(bgr_path)) if as_is else (load(cv2.imread(str(bgr_path))) * 255).astype(np.uint8)
    f = tmp / "x.png"; cv2.imwrite(str(f), im)
    sys.path.insert(0, "/path/to/repo/real_time_dehazing_OD")
    from src.selective_dehaze import dehaze as sel
    return float(fade(str(f))), float(sel(im, return_haze=True)[1])
out = []
for p in sorted((OUT / "raw" / "images").glob("*.png")): out.append(("eval", p.stem, *score(p, as_is=True)))
print("  scored labelled", flush=True)
for p in test: out.append(("calib", p.stem.replace("_rgb_anon", ""), *score(p)))
with open(RES / "acdc_fog_fade_proxy.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["split", "stem", "fade", "proxy"]); w.writerows(out)
shutil.rmtree(tmp, ignore_errors=True)
print("ACDC_PREP_DONE", flush=True)
