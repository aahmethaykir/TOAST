"""Native-aspect variant: the source-only clean-Cityscapes RF-DETR-M fine-tuned on the SAME clean
Cityscapes train set (no fog, no target images) at the native frame geometry: short side <short>, long side up to
<long> (Cityscapes 2048x1024 -> 2048x1024, no squashing). rfdetr 1.7.1 defaults would squash every image to a square
(square_resize_div_64=True, per-batch square multi-scale) and cap the long side at 1333; both are switched off here.
Usage (WSL venv): python train_rfdetr_cs_native.py <init.pth> <output_dir> <short> <long> <epochs> [dataset_dir]"""
import copy
import sys
from pathlib import Path

import rfdetr.datasets.coco as C

init, out = sys.argv[1], Path(sys.argv[2])
SHORT, LONG, EP = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
D = Path(sys.argv[6]) if len(sys.argv) > 6 else Path.home() / "dehaze_bench/cs_clean_rfdetr"
NAMES = ["person", "car", "train", "rider", "bicycle", "bus", "motorcycle", "truck"]

# raise the hard-coded 1333 long-side cap (train and val transforms) to LONG
_orig_from_config = C.AlbumentationsWrapper.from_config  # staticmethod -> plain function


def _recap(cfg):
    if isinstance(cfg, dict):
        if "LongestMaxSize" in cfg and cfg["LongestMaxSize"].get("max_size") == 1333:
            cfg = copy.deepcopy(cfg); cfg["LongestMaxSize"]["max_size"] = LONG
            return cfg
        return {k: _recap(v) for k, v in cfg.items()}
    if isinstance(cfg, list):
        return [_recap(v) for v in cfg]
    return cfg


C.AlbumentationsWrapper.from_config = staticmethod(lambda cfg, *a, **k: _orig_from_config(_recap(cfg), *a, **k))
# train resize: native geometry only (the default second branch zooms 384 px crops up to the long-side cap)
C._build_train_resize_config = lambda scales, *, square, max_size=None: [{"Sequential": {"transforms": [
    {"SmallestMaxSize": {"max_size": SHORT}}, {"LongestMaxSize": {"max_size": LONG}}]}}]

import os  # noqa: E402

from rfdetr import RFDETRLarge, RFDETRMedium  # noqa: E402

# MODEL=L -> RF-DETR-L (2026); init "coco" -> the library's COCO weights (detection head re-initialised for 8 classes)
Model = RFDETRLarge if os.environ.get("MODEL", "M") == "L" else RFDETRMedium
out.mkdir(parents=True, exist_ok=True)
kw = {} if init == "coco" else {"pretrain_weights": init}
m = Model(num_classes=len(NAMES), resolution=SHORT, gradient_checkpointing=True, **kw)
print("model", Model.__name__, "init", init, flush=True)
m.train(dataset_dir=str(D), dataset_file="yolo", output_dir=str(out), epochs=EP, batch_size=2, grad_accum_steps=8,
        lr=1e-4, early_stopping=False, seed=0, num_workers=4, checkpoint_interval=5, class_names=NAMES,
        square_resize_div_64=False, multi_scale=False)
print("DONE", flush=True)
