"""RF-DETR-M on VOC-FOG train (9,578 foggy images, 5 RTTS classes), fixed schedule (30 epochs);
the checkpoint used is checkpoint_best_total.pth (best COCO mAP on the VOC-FOG test split, the library's default rule).
RTTS is never used for training or selection. MODEL=L trains RF-DETR-L with the same recipe. Run in WSL with ~/dehaze_bench/venv."""
import sys
from pathlib import Path
import os
from rfdetr import RFDETRLarge, RFDETRMedium

Model = RFDETRLarge if os.environ.get("MODEL") == "L" else RFDETRMedium  # MODEL=L: same recipe, RF-DETR-L

D = Path.home() / "datasets/VOC_FOG/rfdetr"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
NAMES = ["person", "bicycle", "car", "motorbike", "bus"]
Model().train(dataset_dir=str(D), dataset_file="yolo", output_dir=str(out), epochs=30, batch_size=4,
                     grad_accum_steps=4, lr=1e-4, early_stopping=False, seed=0, num_workers=4, checkpoint_interval=10,
                     class_names=NAMES)
print("DONE", flush=True)
