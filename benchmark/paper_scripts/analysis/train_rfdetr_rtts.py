"""RF-DETR-M on our RTTS split (3,025 train / 648 val / 649 test images, raw frames, eight classes): the RTTS-trained
RF-DETR of the dehazing test. COCO weights, 40 epochs, EMA, multi-scale training, early stopping.
The split is the A_raw set written by data_prep/abc_prep.py; RF-DETR reads it through a train/valid/test link layout.

    python train_rfdetr_rtts.py [--out <run dir>] [--resume <checkpoint>]"""
import argparse
from pathlib import Path

from rfdetr import RFDETRMedium

SRC = Path.home() / "dehaze_bench/abc/A_raw"
D = Path.home() / "dehaze_bench/rtts_yolo"


def layout():
    for split, s in (("train", "train"), ("valid", "val"), ("test", "test")):
        (D / split).mkdir(parents=True, exist_ok=True)
        for sub in ("images", "labels"):
            link = D / split / sub
            if not link.exists():
                link.symlink_to(SRC / sub / s)
    (D / "data.yaml").write_text((SRC / "data.yaml").read_text())


def main(a):
    layout()
    RFDETRMedium(num_classes=8).train(
        dataset_dir=str(D), dataset_file="yolo", epochs=40, batch_size=4, grad_accum_steps=4, num_workers=2,
        use_ema=True, multi_scale=True, early_stopping=True,
        tensorboard=False, wandb=False, mlflow=False, clearml=False,
        output_dir=a.out, resume=a.resume or None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/path/to/repo/dehazing_app/runs/detect/rfdetr_medium_rtts")
    ap.add_argument("--resume", default=None)
    main(ap.parse_args())
