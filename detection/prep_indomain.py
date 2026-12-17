"""In-domain (fog-labelled) RF-DETR datasets for the 'labels available' rows.
(a) ~/dehaze_bench/fcs002_rfdetr: Foggy Cityscapes beta=0.02 train (2,975) / val (500), YOLO txt next to each png.
(b) ~/dehaze_bench/acdcfog_rfdetr: ACDC fog train (400) / val (100), YOLO txt written from the official COCO JSON
    (crowd boxes skipped). Class order = NAMES (id 5 = bus, id 6 = motorcycle, checked by box area for FCS).
Symlinks only; nothing in the source folders is changed. Usage (WSL venv): python prep_indomain.py"""
import json
import zipfile
from pathlib import Path

import numpy as np

H = Path.home() / "dehaze_bench"
NAMES = ["person", "car", "train", "rider", "bicycle", "bus", "motorcycle", "truck"]
FCS = H / "foggy_cs_native/leftImg8bit_foggy"
ACDC_IMG = H / "acdc/rgb_anon"
ACDC_ZIP = Path("/path/to/repo/ACDC/gt_detection_trainval.zip")


def link(src, dst):
    if not dst.exists():
        dst.symlink_to(src)


def fcs():
    D = H / "fcs002_rfdetr"
    area = {5: [], 6: []}
    for split, s in (("train", "train"), ("valid", "val")):
        (D / split / "images").mkdir(parents=True, exist_ok=True)
        (D / split / "labels").mkdir(parents=True, exist_ok=True)
        n = 0
        for p in sorted((FCS / s).glob("*/*_beta_0.02.png")):
            link(p, D / split / "images" / p.name)
            t = p.with_suffix(".txt")
            if t.exists():
                link(t, D / split / "labels" / t.name)
                if split == "train":
                    for ln in t.read_text().split("\n"):
                        if ln.strip():
                            c, _, _, w, h = ln.split()
                            if int(c) in area:
                                area[int(c)].append(float(w) * float(h))
            n += 1
        print(f"FCS {split}: {n} images", flush=True)
    a5, a6 = np.mean(area[5]), np.mean(area[6])
    print(f"FCS train mean box area id5 {a5:.5f} id6 {a6:.5f}", flush=True)
    assert a5 > a6, "id 5 should be bus (larger boxes)"
    (D / "data.yaml").write_text(f"path: {D}\ntrain: train/images\nval: valid/images\nnc: 8\nnames: [{', '.join(NAMES)}]\n")


def acdc():
    D = H / "acdcfog_rfdetr"
    z = zipfile.ZipFile(ACDC_ZIP)
    for split, s in (("train", "train"), ("valid", "val")):
        d = json.loads(z.read(f"gt_detection/fog/instancesonly_fog_{s}_gt_detection.json"))
        cat = {c["id"]: NAMES.index(c["name"]) for c in d["categories"]}
        (D / split / "images").mkdir(parents=True, exist_ok=True)
        (D / split / "labels").mkdir(parents=True, exist_ok=True)
        rows = {im["id"]: [] for im in d["images"]}
        for a in d["annotations"]:
            if a.get("iscrowd", 0):
                continue
            rows[a["image_id"]].append(a)
        nb = 0
        for im in d["images"]:
            src = ACDC_IMG / im["file_name"]
            assert src.exists(), src
            link(src, D / split / "images" / src.name)
            W, H_ = im["width"], im["height"]
            lines = []
            for a in rows[im["id"]]:
                x, y, w, h = a["bbox"]
                lines.append(f"{cat[a['category_id']]} {(x + w / 2) / W:.6f} {(y + h / 2) / H_:.6f} {w / W:.6f} {h / H_:.6f}")
            (D / split / "labels" / (src.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            nb += len(lines)
        print(f"ACDC fog {split}: {len(d['images'])} images, {nb} boxes", flush=True)
    (D / "data.yaml").write_text(f"path: {D}\ntrain: train/images\nval: valid/images\nnc: 8\nnames: [{', '.join(NAMES)}]\n")


if __name__ == "__main__":
    fcs()
    acdc()
