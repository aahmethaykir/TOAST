"""RTTS real-fog generalization experiment (test-only; no training on RTTS).

Pipeline:
  1. Convert RTTS Pascal-VOC annotations -> YOLO labels with the class
     map (motorbike -> motorcycle/5; person/car/bicycle/bus too). Shared labels.
  2. Generate DCP-CUDA and DCP-CUDA+gamma dehazed RTTS (native resolution).
  3. Evaluate the three Cityscapes-trained YOLO26m engines on {raw, dcp, dcpg}.

mAP uses RTTS's own labels (no clean reference needed).
"""
from __future__ import annotations
import argparse, csv, os, time
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2, numpy as np, yaml
from dcp_cuda_cupy import CudaDCP

PROJ = Path("/path/to/repo")
RTTS = PROJ / "Foggy_CityScapes_Dataset" / "rtts" / "RTTS"
IMG = RTTS / "JPEGImages"
ANN = RTTS / "Annotations"
OUT = Path.home() / "dehaze_bench" / "rtts_exp"
NAMES = ["person", "car", "train", "rider", "bicycle", "motorcycle", "bus", "truck"]
CLASS_MAP = {"person": 0, "car": 1, "bicycle": 4, "motorbike": 5, "motorcycle": 5, "bus": 6}
GAMMA = 2.2
LUT = np.array([(i / 255.0) ** (1.0 / GAMMA) * 255 for i in range(256)]).astype("uint8")
ENGINES = {
    "yolo26m_clean":  PROJ / "dehazing_app/runs/detect/yolo26m_clean_only-4/weights/best.engine",
    "yolo26m_no_dcp": PROJ / "dehazing_app/runs/detect/yolo26m_mixed_no_dcp/weights/best.engine",
    "yolo26m_mixed":  PROJ / "dehazing_app/runs/detect/yolo26m_mixed_v2/weights/best.engine",
}


def ids():
    return sorted(p.stem for p in IMG.glob("*.png"))


def convert_labels():
    lab = OUT / "labels"; lab.mkdir(parents=True, exist_ok=True)
    n_obj = 0
    for i in ids():
        xml = ANN / f"{i}.xml"
        if not xml.exists():
            (lab / f"{i}.txt").write_text("")
            continue
        r = ET.parse(xml).getroot()
        s = r.find("size"); W = float(s.find("width").text); H = float(s.find("height").text)
        lines = []
        for o in r.iter("object"):
            c = o.find("name").text
            if c not in CLASS_MAP:
                continue
            bb = o.find("bndbox")
            x1, x2 = float(bb.find("xmin").text), float(bb.find("xmax").text)
            y1, y2 = float(bb.find("ymin").text), float(bb.find("ymax").text)
            xc, yc, w, h = (x1+x2)/2/W, (y1+y2)/2/H, (x2-x1)/W, (y2-y1)/H
            lines.append(f"{CLASS_MAP[c]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            n_obj += 1
        (lab / f"{i}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"converted labels for {len(ids())} images, {n_obj} objects", flush=True)


def link(t, l):
    if l.is_symlink() or l.exists():
        l.unlink()
    os.symlink(str(t), str(l))


def build_and_gen():
    lab = OUT / "labels"
    for v in ["raw", "dcp", "dcpg"]:
        (OUT / v / "images").mkdir(parents=True, exist_ok=True)
        (OUT / v / "labels").mkdir(parents=True, exist_ok=True)
    dcp = CudaDCP(64, 64)  # kernels compiled once; size set per image
    t0 = time.perf_counter(); n = 0
    for idx, i in enumerate(ids()):
        src = IMG / f"{i}.png"
        im = cv2.imread(str(src))
        if im is None:
            continue
        H, W = im.shape[:2]
        # raw: symlink original
        link(src, OUT / "raw" / "images" / f"{i}.png")
        # dehaze at native resolution
        dcp.set_size(W, H)
        deh = dcp.dehaze(im)
        cv2.imwrite(str(OUT / "dcp" / "images" / f"{i}.png"), deh)
        cv2.imwrite(str(OUT / "dcpg" / "images" / f"{i}.png"), cv2.LUT(deh, LUT))
        for v in ["raw", "dcp", "dcpg"]:
            link(lab / f"{i}.txt", OUT / v / "labels" / f"{i}.txt")
        n += 1
        if (idx + 1) % 500 == 0:
            print(f"  gen {idx+1}/{len(ids())} ({(time.perf_counter()-t0)/(idx+1)*1000:.0f} ms/img)", flush=True)
    print(f"generated {n} images", flush=True)


def evaluate():
    from ultralytics import YOLO
    rows = []
    for v in ["raw", "dcp", "dcpg"]:
        idir = OUT / v / "images"
        files = sorted(idir.glob("*.png"))
        lp = OUT / v / "list.txt"; lp.write_text("\n".join(str(f) for f in files) + "\n")
        yp = OUT / v / "data.yaml"
        yp.write_text(yaml.safe_dump({"path": str(OUT / v), "train": str(lp), "val": str(lp),
                                      "nc": 8, "names": NAMES}))
        for det, eng in ENGINES.items():
            m = YOLO(str(eng), task="detect")
            res = m.val(data=str(yp), imgsz=1024, batch=8, conf=0.001, iou=0.7,
                        plots=False, verbose=False, project=str(OUT / "_runs"),
                        name=f"{det}_{v}", exist_ok=True)
            b = res.box
            row = {"detector": det, "variant": v, "n_images": len(files),
                   "map50": round(float(b.map50), 4), "map50_95": round(float(b.map), 4),
                   "precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4)}
            rows.append(row)
            print(f"  {det:16s} {v:5s} mAP50={row['map50']:.4f} mAP={row['map50_95']:.4f}", flush=True)
    out = PROJ / "benchmark/results/rtts_results.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        [w.writerow(r) for r in rows]
    print("wrote", out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["convert", "gen", "eval", "all"])
    a = ap.parse_args()
    if a.stage in ("convert", "all"):
        convert_labels()
    if a.stage in ("gen", "all"):
        build_and_gen()
    if a.stage in ("eval", "all"):
        evaluate()
    print("RTTS_EXP_DONE", flush=True)
