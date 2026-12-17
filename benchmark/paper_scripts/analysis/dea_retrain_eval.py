"""Retrained DEA-Net arm: abc_E_dea/best.pt (YOLO26-m trained on DEA-Net-dehazed RTTS) on the DEA-Net-dehazed RTTS
test split written by rttsdehaze_perimage.py."""
import csv, os
from pathlib import Path
import yaml
from ultralytics import YOLO
PROJ = Path("/path/to/repo")
root = Path("/path/to/work/rtts_frontends/dea")
lp = root / "_list.txt"; yp = root / "_pi.yaml"          # written by rttsdehaze_perimage.py (649 images + labels)
r = YOLO(str(PROJ / "dehazing_app/runs/detect/abc_E_dea/weights/best.pt")).val(data=str(yp), split="val", imgsz=1024, batch=8,
        verbose=False, plots=False, project="/path/to/work/_rtts_val_pi", name="E_dea_retrained", exist_ok=True)
row = dict(detector="E_dea (retrained on DEA-Net output)", test_preproc="E_dea", map50=round(float(r.box.map50), 4), map5095=round(float(r.box.map), 4))
with open(PROJ / "benchmark/results/abc_rtts_dea_arm.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)
print("DEA retrained arm:", row, flush=True)
