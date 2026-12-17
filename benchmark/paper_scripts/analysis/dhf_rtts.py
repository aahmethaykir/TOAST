"""tab:rttsdehaze DehazeFormer-T row with the corrected wrapper (same protocol as rtts_dehazer_od.py:
RTTS-trained YOLO26-m (abc_A_raw), 649 test images, imgsz 1024). Also re-evaluates raw as a control."""
import sys, time, csv, shutil, gc, os
from pathlib import Path
import cv2, torch, yaml
PROJ = Path("/path/to/repo"); sys.path.insert(0, str(PROJ))
B = Path.home() / "dehaze_bench"; ABC = B / "abc"
DET = PROJ / "dehazing_app/runs/detect/abc_A_raw/weights/best.pt"
SRC_IMG, SRC_LBL = ABC / "A_raw/images/test", ABC / "A_raw/labels/test"
OUT = Path("/path/to/work/rtts_frontends"); OUT.mkdir(parents=True, exist_ok=True)
CSV = PROJ / "benchmark/results/rtts_dehazer_od_dhf.csv"
NAMES = ["person", "car", "train", "rider", "bicycle", "motorcycle", "bus", "truck"]
from ultralytics import YOLO
def yml(d, rel):
    p = Path(d) / "_data.yaml"; p.write_text(yaml.safe_dump({"path": str(d), "train": rel, "val": rel, "names": dict(enumerate(NAMES)), "nc": 8})); return str(p)
def evaluate(yp, tag):
    m = YOLO(str(DET)).val(data=yp, split="val", imgsz=1024, batch=8, verbose=False, plots=False,
                           project="/path/to/work/_rtts_val_frontends", name=tag, exist_ok=True)
    return float(m.box.map50), float(m.box.map)
rows = []
m50, m5095 = evaluate(yml(ABC / "A_raw", "images/test"), "raw"); rows.append(("raw", m50, m5095, ""))
print(f"raw: mAP50={m50*100:.2f}", flush=True)
from benchmark.methods import dehazeformer as DF
fn = DF.build(torch.device("cuda"), variant="t")
d = OUT / "dehazeformer_t"; (d / "images").mkdir(parents=True, exist_ok=True)
if not (d / "labels").exists(): os.symlink(str(SRC_LBL), str(d / "labels"))
files = sorted(SRC_IMG.glob("*.png")) + sorted(SRC_IMG.glob("*.jpg"))
for f in files[:5]: fn(cv2.imread(str(f)))                # warm-up
torch.cuda.synchronize(); t0 = time.time()
for f in files:
    img = cv2.imread(str(f))
    if img is not None: cv2.imwrite(str(d / "images" / f.name), fn(img))
torch.cuda.synchronize(); ms = (time.time() - t0) / len(files) * 1000
m50, m5095 = evaluate(yml(d, "images"), "dehazeformer_t"); rows.append(("dehazeformer_t", m50, m5095, f"{ms:.0f}"))
print(f"dehazeformer_t (fixed): mAP50={m50*100:.2f}  {ms:.0f} ms/img (incl. I/O)", flush=True)
with open(CSV, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["method", "mAP50", "mAP50_95", "ms_per_img"])
    for t, a, b, c in rows: w.writerow([t, f"{a*100:.2f}", f"{b*100:.2f}", c])
print("wrote", CSV, flush=True)
