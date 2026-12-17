"""RTTS, standard protocol (TogetherNet / VOC-FOG): all 4,322 RTTS images, 5 classes (person, bicycle, car, motorbike,
bus), VOC all-point AP at IoU 0.5, difficult GT ignored (a detection matched to a difficult box is neither TP nor FP;
py-faster-rcnn voc_eval, use_07_metric=False). Image sizes are read from the images.
Usage (WSL venv): python rtts_voc_eval.py <rfdetr checkpoint.pth> <out.json> [resolution]"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

RTTS = Path("/path/to/repo/RTTS")
CLS = ["person", "bicycle", "car", "motorbike", "bus"]


def load_gt():
    ids = (RTTS / "ImageSets/Main/test.txt").read_text().split()
    gt = {}
    for i in ids:
        objs = []
        for o in ET.parse(RTTS / "Annotations" / f"{i}.xml").getroot().iter("object"):
            n = o.findtext("name").strip()
            if n not in CLS:
                continue
            b = o.find("bndbox")
            objs.append((CLS.index(n), [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")],
                         int(o.findtext("difficult") or 0)))
        gt[i] = objs
    return ids, gt


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0])); mpre = np.concatenate(([0.0], prec, [0.0]))
    for k in range(len(mpre) - 1, 0, -1):
        mpre[k - 1] = max(mpre[k - 1], mpre[k])
    j = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[j + 1] - mrec[j]) * mpre[j + 1]))


def evaluate(ids, gt, dets):
    """dets: list of (image_id, cls, score, [x1,y1,x2,y2]) in VOC pixel coordinates (1-based like the XML)."""
    aps = {}
    for c in range(len(CLS)):
        R = {}
        npos = 0
        for i in ids:
            g = [(b, d) for (k, b, d) in gt[i] if k == c]
            R[i] = (np.array([b for b, _ in g]).reshape(-1, 4), np.array([d for _, d in g], bool), [False] * len(g))
            npos += sum(1 for _, d in g if not d)
        D = sorted([d for d in dets if d[1] == c], key=lambda d: -d[2])
        tp = np.zeros(len(D)); fp = np.zeros(len(D))
        for n, (i, _, _, bb) in enumerate(D):
            BB, dif, used = R[i]
            ovmax, jmax = -1.0, -1
            if len(BB):
                ix1 = np.maximum(BB[:, 0], bb[0]); iy1 = np.maximum(BB[:, 1], bb[1])
                ix2 = np.minimum(BB[:, 2], bb[2]); iy2 = np.minimum(BB[:, 3], bb[3])
                iw = np.maximum(ix2 - ix1 + 1.0, 0.0); ih = np.maximum(iy2 - iy1 + 1.0, 0.0)
                inter = iw * ih
                uni = ((bb[2] - bb[0] + 1.0) * (bb[3] - bb[1] + 1.0) +
                       (BB[:, 2] - BB[:, 0] + 1.0) * (BB[:, 3] - BB[:, 1] + 1.0) - inter)
                ov = inter / uni; jmax = int(np.argmax(ov)); ovmax = float(ov[jmax])
            if ovmax > 0.5:
                if dif[jmax]:
                    continue
                if not used[jmax]:
                    tp[n] = 1; used[jmax] = True
                else:
                    fp[n] = 1
            else:
                fp[n] = 1
        fp = np.cumsum(fp); tp = np.cumsum(tp)
        rec = tp / max(npos, 1); prec = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
        aps[CLS[c]] = voc_ap(rec, prec)
    return aps


def main():
    ckpt, out = sys.argv[1], Path(sys.argv[2])
    res = int(sys.argv[3]) if len(sys.argv) > 3 else None
    ids, gt = load_gt()
    nd = sum(1 for i in ids for o in gt[i] if not o[2])
    print(f"RTTS images {len(ids)}, non-difficult GT {nd}", flush=True)
    from rfdetr import RFDETRMedium
    kw = dict(num_classes=len(CLS), pretrain_weights=ckpt)
    if res:
        kw["resolution"] = res
    m = RFDETRMedium(**kw)
    dets = []
    for n, i in enumerate(ids):
        p = RTTS / "JPEGImages" / f"{i}.png"
        if not p.exists():
            p = next((RTTS / "JPEGImages").glob(f"{i}.*"))
        im = Image.open(p).convert("RGB")
        d = m.predict(im, threshold=0.001)
        if d.xyxy is not None:
            for bb, s, c in zip(np.asarray(d.xyxy, float), np.asarray(d.confidence, float), np.asarray(d.class_id)):
                if 0 <= int(c) < len(CLS):
                    dets.append((i, int(c), float(s), [bb[0] + 1, bb[1] + 1, bb[2] + 1, bb[3] + 1]))
        if n % 500 == 0:
            print(f"  {n}/{len(ids)}", flush=True)
    aps = evaluate(ids, gt, dets)
    r = dict(mAP50=100 * float(np.mean(list(aps.values()))), per_class={k: 100 * v for k, v in aps.items()},
             n_images=len(ids), n_gt_nondifficult=nd, ckpt=ckpt, resolution=res)
    out.write_text(json.dumps(r, indent=1))
    print(f"RTTS VOC mAP50 = {r['mAP50']:.2f}  " + "  ".join(f"{k} {v:.1f}" for k, v in r["per_class"].items()), flush=True)


if __name__ == "__main__":
    main()
