"""Per-image stats for Table rttsdehaze: the RTTS-trained YOLO26-m (abc_A_raw) fed each
front-end's output on the 649-image RTTS test split, with the same val() call as rtts_dehazer_od.py.
Regenerates the learned dehazers' outputs (they are not kept on disk); CoA and
DehazeFormer-T use the corrected wrappers. Checks full-set mAP50 against the table values."""
import csv, gzip, pickle, sys, os
from pathlib import Path
import cv2, numpy as np, torch, yaml
PROJ = Path("/path/to/repo"); sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from perimage_common import PerImageValidator, STORE, map50
from ultralytics import YOLO
ABC = Path.home() / "dehaze_bench/abc"; DET = PROJ / "dehazing_app/runs/detect/abc_A_raw/weights/best.pt"
SRC_IMG, SRC_LBL = ABC / "A_raw/images/test", ABC / "A_raw/labels/test"
V2 = Path("/path/to/work/rtts_frontends"); OUT = PROJ / "benchmark/results/perimage"
NAMES = ["person", "car", "train", "rider", "bicycle", "motorcycle", "bus", "truck"]
TABLE = {"raw": 78.4, "dea": 78.5, "selective": 77.8, "dcp_gamma": 76.1, "clahe": 75.9, "ipc": 75.6, "aod": 75.2,
         "dhf_t": 78.4, "coa": 76.5}                                       # paper values
PREBUILT = {"raw": ABC / "A_raw/images/test", "dcp_gamma": ABC / "B_uniform/images/test", "selective": ABC / "C_selective/images/test",
            "dhf_t": Path("/path/to/work/rtts_frontends/dehazeformer_t/images"), "coa": Path("/path/to/work/rtts_frontends/coa/images")}
GEN = {"dea": ("dea_net", {}), "aod": ("aod_net", {}), "clahe": ("clahe", {}), "ipc": ("ipc_dehaze", {})}
files = sorted(SRC_IMG.glob("*.png")) + sorted(SRC_IMG.glob("*.jpg"))
def ensure(tag):
    if tag in PREBUILT: return PREBUILT[tag]
    d = V2 / tag / "images"; d.mkdir(parents=True, exist_ok=True)
    if len(list(d.iterdir())) < len(files):
        mod, kw = GEN[tag]; fn = __import__(f"benchmark.methods.{mod}", fromlist=["build"])
        fn = fn.build() if mod == "clahe" else fn.build(torch.device("cuda"), **kw)
        for f in files:
            if not (d / f.name).exists():
                img = cv2.imread(str(f)); cv2.imwrite(str(d / f.name), fn(img))
        del fn; torch.cuda.empty_cache()
    return d
det = YOLO(str(DET)); rows = []
for tag in ["raw", "selective", "dcp_gamma", "dea", "dhf_t", "coa", "clahe", "ipc", "aod"]:
    imgdir = ensure(tag)
    if not imgdir.exists(): print(f"skip {tag}: {imgdir} missing", flush=True); continue
    root = imgdir.parent; lbl = root / "labels"
    if not lbl.exists(): os.symlink(str(SRC_LBL), str(lbl))
    lp = root / "_list.txt"; lp.write_text("\n".join(str(imgdir / f.name) for f in files if (imgdir / f.name).exists()) + "\n")
    yp = root / "_pi.yaml"; yp.write_text(yaml.safe_dump({"path": str(root), "train": str(lp), "val": str(lp), "nc": 8, "names": dict(enumerate(NAMES))}))
    STORE.clear()
    r = det.val(validator=PerImageValidator, data=str(yp), split="val", imgsz=1024, batch=8, verbose=False, plots=False,
                project="/path/to/work/_rtts_val_pi", name=tag, exist_ok=True)
    per = {Path(s["im_name"]).stem: s for s in STORE}
    with gzip.open(OUT / f"rttsdehaze__{tag}.pkl.gz", "wb") as fh: pickle.dump(per, fh)
    m = 100 * float(r.box.map50); rows.append(dict(method=tag, n=len(per), map50=round(m, 2), table=TABLE.get(tag, "")))
    print(f"{tag:12s} n={len(per)} mAP50={m:.2f} offline={100*map50(list(per.values())):.2f} table={TABLE.get(tag, '-')}", flush=True)
with open(PROJ / "benchmark/results/rtts_dehazer_od_perimage.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("RTTSDEHAZE_DONE", flush=True)
