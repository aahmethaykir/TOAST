"""RF-DETR-M, source-only on CLEAN Cityscapes train (2,965 images, 8 classes), no fog, no target
images. Fixed schedule (no early stopping; the clean val holds the same scenes as the Foggy Cityscapes test).
Class names fixed: in our Cityscapes YOLO labels id 5 = bus, id 6 = motorcycle (checked by box area).
Run in WSL with ~/dehaze_bench/venv."""
import os
import sys
from pathlib import Path

H = Path.home() / "dehaze_bench"
SRC = H / "foggy_cs_native/clean_only"
D = H / "cs_clean_rfdetr"
NAMES = ["person", "car", "train", "rider", "bicycle", "bus", "motorcycle", "truck"]

D.mkdir(exist_ok=True)
for split, s in (("train", "train"), ("valid", "val")):
    (D / split).mkdir(exist_ok=True)
    for sub in ("images", "labels"):
        link = D / split / sub
        if not link.exists():
            link.symlink_to(SRC / sub / s)
(D / "data.yaml").write_text(
    f"path: {D}\ntrain: train/images\nval: valid/images\nnc: 8\nnames: [{', '.join(NAMES)}]\n")
print("train", len(list((D / "train/images").iterdir())), "val", len(list((D / "valid/images").iterdir())), flush=True)

if os.environ.get("DRY"): sys.exit(0)
from rfdetr import RFDETRMedium

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/path/to/repo/dehazing_app/runs/detect/rfdetr_cs_clean_src")
out.mkdir(parents=True, exist_ok=True)
m = RFDETRMedium()
m.train(dataset_dir=str(D), dataset_file="yolo", output_dir=str(out), epochs=50, batch_size=4, grad_accum_steps=4,
        lr=1e-4, early_stopping=False, seed=0, num_workers=4, checkpoint_interval=10, class_names=NAMES)
print("DONE", flush=True)
