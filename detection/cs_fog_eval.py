"""Source-only Cityscapes detector (RF-DETR-M) on (a) Foggy Cityscapes val beta=0.02 (500 images, 8 classes, empty
images included) and (b) ACDC fog val (100 images, official instancesonly_fog_val_gt_detection.json, crowd ignored).
Metrics: pycocotools AP50 (stats[1]) and VOC all-point AP50; both are reported.
Usage (WSL venv): python cs_fog_eval.py <checkpoint.pth> <out.json> [resolution]"""
import io
import json
import sys
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).parent))
from rtts_voc_eval import voc_ap

NAMES = ["person", "car", "train", "rider", "bicycle", "bus", "motorcycle", "truck"]  # model class order
FCS = Path.home() / "dehaze_bench/foggy_cs_native/leftImg8bit_foggy/val"
ACDC_IMG = Path.home() / "dehaze_bench/acdc/rgb_anon"
ACDC_ZIP = Path("/path/to/repo/ACDC/gt_detection_trainval.zip")


def coco_ap50(gt_dict, dets):
    gt = COCO(); gt.dataset = gt_dict
    with redirect_stdout(io.StringIO()):
        gt.createIndex()
        if not dets:
            return 0.0, {}
        dt = gt.loadRes(dets)
        E = COCOeval(gt, dt, "bbox"); E.params.maxDets = [100, 300, 1000]
        E.evaluate(); E.accumulate(); E.summarize()
    # per-class AP50 from the precision array (IoU index 0 = 0.5, area all, maxDets last)
    pc = {}
    for k, cid in enumerate(E.params.catIds):
        p = E.eval["precision"][0, :, k, 0, -1]
        pc[gt.cats[cid]["name"]] = float(np.mean(p[p > -1])) * 100 if (p > -1).any() else float("nan")
    return float(np.nanmean(list(pc.values()))), pc


def voc_ap50(gt_dict, dets):
    aps = {}
    for c in gt_dict["categories"]:
        G = {}
        npos = 0
        for a in gt_dict["annotations"]:
            if a["category_id"] != c["id"]:
                continue
            x, y, w, h = a["bbox"]
            G.setdefault(a["image_id"], []).append([x, y, x + w, y + h, a.get("iscrowd", 0), False])
            npos += not a.get("iscrowd", 0)
        D = sorted([d for d in dets if d["category_id"] == c["id"]], key=lambda d: -d["score"])
        tp = np.zeros(len(D)); fp = np.zeros(len(D))
        for n, d in enumerate(D):
            x, y, w, h = d["bbox"]; bb = [x, y, x + w, y + h]
            best, jb = 0.0, -1
            for j, g in enumerate(G.get(d["image_id"], [])):
                iw = max(min(bb[2], g[2]) - max(bb[0], g[0]), 0); ih = max(min(bb[3], g[3]) - max(bb[1], g[1]), 0)
                inter = iw * ih
                u = (bb[2] - bb[0]) * (bb[3] - bb[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
                o = inter / u if u > 0 else 0
                if o > best:
                    best, jb = o, j
            if best > 0.5:
                g = G[d["image_id"]][jb]
                if g[4]:
                    continue
                if not g[5]:
                    tp[n] = 1; g[5] = True
                else:
                    fp[n] = 1
            else:
                fp[n] = 1
        tp = np.cumsum(tp); fp = np.cumsum(fp)
        aps[c["name"]] = voc_ap(tp / max(npos, 1), tp / np.maximum(tp + fp, 1e-12)) * 100 if npos else float("nan")
    return float(np.nanmean(list(aps.values()))), aps


NATIVE_LONG = None  # set by main() for native-aspect inference


def native_shape(w, h, long_side, block=32):
    s = long_side / max(w, h)
    r = lambda v: max(block, int(round(v * s / block)) * block)
    return (r(h), r(w))


def run(model, imgs, gt_dict, name_to_cat):
    dets = []
    for img_id, path in imgs:
        im = Image.open(path).convert("RGB")
        kw = {"shape": native_shape(*im.size, NATIVE_LONG)} if NATIVE_LONG else {}
        d = model.predict(im, threshold=0.001, **kw)
        if d.xyxy is None:
            continue
        for bb, s, c in zip(np.asarray(d.xyxy, float), np.asarray(d.confidence, float), np.asarray(d.class_id)):
            c = int(c)
            if 0 <= c < len(NAMES) and NAMES[c] in name_to_cat:
                dets.append(dict(image_id=img_id, category_id=name_to_cat[NAMES[c]], score=float(s),
                                 bbox=[float(bb[0]), float(bb[1]), float(bb[2] - bb[0]), float(bb[3] - bb[1])]))
    a, pa = coco_ap50(gt_dict, dets)
    v, pv = voc_ap50(gt_dict, dets)
    return dict(coco_ap50=a, voc_ap50=v, per_class_coco=pa, per_class_voc=pv, n_images=len(imgs), n_dets=len(dets))


def fcs_gt():
    files = sorted(FCS.glob("*/*_beta_0.02.png"))
    assert len(files) == 500, len(files)
    cats = [{"id": k + 1, "name": n} for k, n in enumerate(NAMES)]
    images, anns, imgs = [], [], []
    for i, f in enumerate(files):
        W, H = Image.open(f).size
        images.append(dict(id=i, width=W, height=H, file_name=f.name)); imgs.append((i, f))
        t = f.with_suffix(".txt")
        if t.exists():
            for ln in t.read_text().split("\n"):
                if ln.strip():
                    c, x, y, w, h = ln.split()
                    w, h = float(w) * W, float(h) * H
                    anns.append(dict(id=len(anns) + 1, image_id=i, category_id=int(c) + 1, iscrowd=0, area=w * h,
                                     bbox=[float(x) * W - w / 2, float(y) * H - h / 2, w, h]))
    return dict(images=images, annotations=anns, categories=cats), imgs, {n: k + 1 for k, n in enumerate(NAMES)}


def clean_val_gt():
    """Clean Cityscapes val (source domain, no fog): used only to pick the inference resolution."""
    D = Path.home() / "dehaze_bench/cs_clean_rfdetr/valid"
    files = sorted((D / "images").iterdir())
    cats = [{"id": k + 1, "name": n} for k, n in enumerate(NAMES)]
    images, anns, imgs = [], [], []
    for i, f in enumerate(files):
        W, H = Image.open(f).size
        images.append(dict(id=i, width=W, height=H, file_name=f.name)); imgs.append((i, f))
        t = D / "labels" / (f.stem + ".txt")
        if t.exists():
            for ln in t.read_text().split("\n"):
                if ln.strip():
                    c, x, y, w, h = ln.split()
                    w, h = float(w) * W, float(h) * H
                    anns.append(dict(id=len(anns) + 1, image_id=i, category_id=int(c) + 1, iscrowd=0, area=w * h,
                                     bbox=[float(x) * W - w / 2, float(y) * H - h / 2, w, h]))
    return dict(images=images, annotations=anns, categories=cats), imgs, {n: k + 1 for k, n in enumerate(NAMES)}


def acdc_gt():
    d = json.loads(zipfile.ZipFile(ACDC_ZIP).read("gt_detection/fog/instancesonly_fog_val_gt_detection.json"))
    for a in d["annotations"]:
        a.pop("segmentation", None)
    imgs = [(im["id"], ACDC_IMG / im["file_name"]) for im in d["images"]]
    assert all(p.exists() for _, p in imgs)
    return d, imgs, {c["name"]: c["id"] for c in d["categories"]}


def main():
    ckpt, out = sys.argv[1], Path(sys.argv[2])
    from rfdetr import RFDETRMedium
    # optional inference resolution: "1024" = square 1024x1024 (rfdetr default resize);
    # "n2048" = native aspect ratio, long side 2048, short side rounded to a multiple of 32 (no squashing)
    global NATIVE_LONG
    a = sys.argv[3] if len(sys.argv) > 3 else ""
    if a.startswith("n"):
        NATIVE_LONG = int(a[1:]); kw = {}
    else:
        kw = {"resolution": int(a)} if a else {}
    m = RFDETRMedium(num_classes=len(NAMES), pretrain_weights=ckpt, **kw)
    res = {"ckpt": ckpt}
    sets = [("foggy_cityscapes_b002", fcs_gt), ("acdc_fog_val", acdc_gt)]
    if len(sys.argv) > 4 and sys.argv[4] == "clean":
        sets = [("cityscapes_clean_val", clean_val_gt)]  # source-domain selection set only
    for tag, fn in sets:
        g, imgs, n2c = fn()
        res[tag] = run(m, imgs, g, n2c)
        print(f"{tag}: COCO AP50 {res[tag]['coco_ap50']:.2f}  VOC AP50 {res[tag]['voc_ap50']:.2f}", flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
