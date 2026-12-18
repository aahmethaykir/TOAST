"""Cityscapes and Foggy Cityscapes labels in YOLO format, and the clear training set (clean_only).
The RF-DETR runs train on clean_only. The YOLO26-m run yolo26m_clean_only-4 of the dehazing test does not: it was
trained on Foggy Cityscapes beta 0.01 images dehazed by DCP + gamma.

Step 1 (once): COCO files from the gtFine instance masks, eight instance classes:
    cd cityscapes_to_coco && python main.py --datadir ~/dehaze_bench/foggy_cs_native --outdir ~/dehaze_bench/foggy_cs_native/coco
Step 2:
    python prep_cityscapes.py
  - writes <frame>_leftImg8bit.txt next to every clear image and <frame>_leftImg8bit_foggy_beta_<b>.txt next to every
    Foggy Cityscapes image (the three fog densities share the boxes of their clear frame);
  - builds clean_only/{images,labels}/{train,val}: <frame>_clean.png (link to the clear image) and <frame>_clean.txt.
Frames without a box get no label file and are not in clean_only (train 2,965 / val 492 images).
Label line: "<class> <x_center> <y_center> <width> <height>", normalised by the image size."""
import json
import os
from pathlib import Path

R = Path.home() / "dehaze_bench/foggy_cs_native"
NAMES = ["person", "car", "train", "rider", "bicycle", "bus", "motorcycle", "truck"]
CLS = {n: i for i, n in enumerate(NAMES)}
BETAS = ("0.005", "0.01", "0.02")


def labels(coco):
    cats = coco["categories"]
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for im in coco["images"]:
        lines = []
        for a in by_img.get(im["id"], []):
            k = CLS.get(cats[a["category_id"] - 1]["name"])
            if k is None:
                continue
            x, y, w, h = a["bbox"]
            x_center = (x + w / 2) / im["width"]
            y_center = (y + h / 2) / im["height"]
            w = w / im["width"]
            h = h / im["height"]
            lines.append(f"{k} {x_center} {y_center} {w} {h}")
        yield Path(im["file_name"]), lines


def main():
    for split in ("train", "val"):
        coco = json.loads((R / f"coco/instancesonly_filtered_gtFine_{split}.json").read_text())
        img_dir, lbl_dir = R / "clean_only/images" / split, R / "clean_only/labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        for rel, lines in labels(coco):
            if not lines:
                continue
            text = "\n".join(lines)
            clear = R / rel
            clear.with_suffix(".txt").write_text(text)
            for b in BETAS:
                foggy = R / "leftImg8bit_foggy" / split / clear.parent.name / f"{clear.stem}_foggy_beta_{b}.png"
                foggy.with_suffix(".txt").write_text(text)
            frame = clear.stem[: -len("_leftImg8bit")]
            link = img_dir / f"{frame}_clean.png"
            if not link.exists():
                link.symlink_to(os.path.relpath(clear, img_dir))
            (lbl_dir / f"{frame}_clean.txt").write_text(text)
            n += 1
        print(split, n, "labelled frames")
    (R / "clean_only/data.yaml").write_text(
        f"path: {R / 'clean_only'}\ntrain: images/train\nval: images/val\nnc: 8\nnames: [{', '.join(NAMES)}]\n")


if __name__ == "__main__":
    main()
