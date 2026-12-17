"""RTTS test-time dehazer -> object detection (in-domain raw-trained YOLO26m).

A single detector trained on raw RTTS. Each dehazer is put in front of it at
test time and mAP@0.5 is measured.

Disk-friendly: generate one method's images, eval, delete, keep CSV.
"""
import sys, time, csv, shutil, gc, os
from pathlib import Path
import cv2, numpy as np, torch, yaml

PROJ = Path("/path/to/repo")
sys.path.insert(0, str(PROJ))
B = Path.home() / "dehaze_bench"
ABC = B / "abc"
DET = PROJ / "dehazing_app/runs/detect/abc_A_raw/weights/best.pt"
SRC_IMG = ABC / "A_raw/images/test"     # raw RTTS test (649)
SRC_LBL = ABC / "A_raw/labels/test"     # GT labels (8-class names, ids used: 0,1,4,5,6)
OUT = Path("/path/to/work/rtts_dehazed")
OUT.mkdir(parents=True, exist_ok=True)
CSV = Path("/path/to/work/rtts_dehazer_od.csv")
NAMES = ["person", "car", "train", "rider", "bicycle", "motorcycle", "bus", "truck"]
DEV = torch.device("cuda")

from ultralytics import YOLO

def write_yaml(path_dir, val_rel):
    y = {"path": str(path_dir), "train": val_rel, "val": val_rel,
         "names": {i: n for i, n in enumerate(NAMES)}, "nc": 8}
    p = Path(path_dir) / "_data.yaml"
    p.write_text(yaml.safe_dump(y))
    return str(p)

def evaluate(yaml_path, tag):
    model = YOLO(str(DET))
    m = model.val(data=yaml_path, split="val", imgsz=1024, batch=8,
                  verbose=False, plots=False, save_json=False,
                  project="/path/to/work/_rtts_val", name=tag, exist_ok=True)
    map50 = float(m.box.map50)
    map5095 = float(m.box.map)
    # per-class map50 for present classes
    maps = {}
    try:
        for ci, c in enumerate(m.box.ap_class_index):
            maps[NAMES[int(c)]] = float(m.box.ap50[ci])
    except Exception:
        pass
    del model; gc.collect(); torch.cuda.empty_cache()
    return map50, map5095, maps

def run_dehazer(modname, build_kwargs, tag):
    mod = __import__(f"benchmark.methods.{modname}", fromlist=["build"])
    fn = mod.build(DEV, **build_kwargs)
    loaded = getattr(fn, "weights_loaded", True)
    if not loaded:
        print(f"[{tag}] WARNING weights not loaded", flush=True)
    d = OUT / tag
    (d / "images").mkdir(parents=True, exist_ok=True)
    lbl = d / "labels"
    if lbl.exists() or lbl.is_symlink():
        try: lbl.unlink()
        except Exception: shutil.rmtree(lbl, ignore_errors=True)
    os.symlink(str(SRC_LBL), str(lbl))
    files = sorted(SRC_IMG.glob("*.png")) + sorted(SRC_IMG.glob("*.jpg"))
    t0 = time.time()
    with torch.no_grad():
        for i, f in enumerate(files):
            img = cv2.imread(str(f))
            if img is None:
                continue
            out = fn(img)
            cv2.imwrite(str(d / "images" / f.name), out)
            if (i + 1) % 200 == 0:
                print(f"[{tag}] {i+1}/{len(files)} {(time.time()-t0):.0f}s", flush=True)
    dt = time.time() - t0
    print(f"[{tag}] dehazed {len(files)} in {dt:.0f}s ({dt/len(files)*1000:.0f} ms/img)", flush=True)
    yp = write_yaml(d, "images")
    map50, map5095, maps = evaluate(yp, tag)
    shutil.rmtree(d / "images", ignore_errors=True)  # free disk, keep nothing heavy
    del fn, mod; gc.collect(); torch.cuda.empty_cache()
    return map50, map5095, maps, dt / max(1, len(files)) * 1000

def run_prebuilt(arm_dir, tag):
    """Eval an already-generated arm (raw / DCP+gamma / selective) in place."""
    yp = write_yaml(arm_dir, "images/test")
    return (*evaluate(yp, tag), None)

results = []
def log(tag, map50, map5095, maps, ms):
    results.append((tag, map50, map5095, ms, maps))
    print(f"=== {tag}: mAP50={map50*100:.1f}  mAP50-95={map5095*100:.1f}  "
          f"{'%.0f ms/img'%ms if ms else ''}  {maps}", flush=True)
    with open(CSV, "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["method", "mAP50", "mAP50_95", "ms_per_img"] + NAMES)
        for tg, m50, m5095, mms, mp in results:
            row = [tg, f"{m50*100:.2f}", f"{m5095*100:.2f}", f"{mms:.0f}" if mms else ""]
            row += [f"{(mp or {}).get(n, float('nan'))*100:.2f}" if mp and n in mp else "" for n in NAMES]
            w.writerow(row)

# --- baselines (pre-generated, aligned test split) ---
log("raw",       *run_prebuilt(ABC / "A_raw", "raw"))
log("dcp_gamma", *run_prebuilt(ABC / "B_uniform", "dcp_gamma"))      # blanket DCP+gamma
log("selective", *run_prebuilt(ABC / "C_selective", "selective"))   # ours, fog-gated

# --- learned / classical dehazers as test-time preprocessing ---
DEHAZERS = [
    ("clahe",        {}),
    ("aod_net",      {}),
    ("dehazeformer", {"variant": "t"}),
    ("dea_net",      {"dataset": "OTS"}),
    ("coa",          {"variant": "EMA_r"}),
    ("ipc_dehaze",   {}),
]
for modname, kw in DEHAZERS:
    try:
        map50, map5095, maps, ms = run_dehazer(modname, kw, modname)
        log(modname, map50, map5095, maps, ms)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"[{modname}] FAILED: {e}", flush=True)

print("\nDONE. CSV ->", CSV, flush=True)
