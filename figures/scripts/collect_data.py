"""Collect the small data files the figures need (CPU only, read-only on every source).

Run in WSL:  ~/dehaze_bench/venv/bin/python collect_data.py [--per-scale]

Writes to ../data/ :
  copied score files   (tta_m / tta_l / tta_ml JSON, run-folder eval JSON, RTTS eval JSON)
  metrics_*.csv        (per-epoch validation logs of the RF-DETR runs)
  qual_fcs.json        (Foggy Cityscapes b=0.02: per-image counts for all 500 images + boxes of the drawn images)
  qual_acdc.json       (ACDC fog val: same, 100 images)
  qual_rtts_gt.json    (one RTTS image with ground-truth boxes; --rtts-preds adds the detections)
  per_scale.json       (--per-scale: single-pass VOC AP50 of each cached TTA pass, M and L; recomputed here)
Detections used for the drawings: RF-DETR-M single pass, long side 2048 (~/tta_m/<set>/n2048.json),
format [image_id, category_id, score, x1, y1, x2, y2].
"""
import json
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

HOME = Path.home()
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
DATA.mkdir(exist_ok=True)
PROJ = Path("/path/to/repo")
RUNS = Path(os.environ.get("RUNS", str(HOME / "runs/detect")))
G2 = Path("/path/to/repo/detection")
NAMES = ["person", "car", "train", "rider", "bicycle", "bus", "motorcycle", "truck"]  # FCS category id = index + 1
FCS = HOME / "dehaze_bench/foggy_cs_native/leftImg8bit_foggy/val"
ACDC_IMG = HOME / "dehaze_bench/acdc/rgb_anon"
ACDC_ZIP = PROJ / "ACDC/gt_detection_trainval.zip"
RTTS = PROJ / "RTTS"
RTTS_CLS = ["person", "bicycle", "car", "motorbike", "bus"]
SEED = 2026
SCORE_THR = 0.5


def copy_small():
    pairs = []
    for tag in ("tta_m", "tta_l", "tta_ml"):
        for f in sorted((HOME / tag).glob("*.json")) + sorted((HOME / tag).glob("*.txt")):
            pairs.append((f, DATA / f"{tag}__{f.name}"))
    for run, names in {
        "rfdetr_cs_clean_native2048": ["clean_val_n2048.json", "cs_fog_eval_n2048.json", "cs_fog_eval_lastema_n2048.json"],
        "rfdetr_cs_clean_src": ["cs_fog_eval.json", "cs_fog_eval_besttotal_n2048.json"],
        "rfdetr_vocfog": ["rtts_voc_eval.json", "rtts_voc_eval_last.json", "rtts_voc_eval_lastema.json"],
    }.items():
        for n in names:
            pairs.append((RUNS / run / n, DATA / f"{run}__{n}"))
    for run in ("rfdetr_cs_clean_native2048", "rfdetr_L_cs_clean_native2048", "rfdetr_vocfog", "rfdetr_cs_clean_src",
                "rfdetr_fcs002_indomain"):
        pairs.append((RUNS / run / "metrics.csv", DATA / f"metrics__{run}.csv"))
    for src, dst in pairs:
        if src.exists():
            shutil.copyfile(src, dst)
            print("copied", src)
        else:
            print("MISSING", src)


def iou(a, b):
    iw = max(min(a[2], b[2]) - max(a[0], b[0]), 0); ih = max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(gts, preds):
    """Greedy class-aware matching at IoU > 0.5, predictions in score order. gts: [cat, x1,y1,x2,y2];
    preds: [cat, score, x1,y1,x2,y2]. Returns (n_tp, matched gt flags, pred tp flags)."""
    used = [False] * len(gts); ptp = []
    for p in sorted(preds, key=lambda r: -r[1]):
        best, jb = 0.5, -1
        for j, g in enumerate(gts):
            if used[j] or g[0] != p[0]:
                continue
            o = iou(p[2:], g[1:])
            if o > best:
                best, jb = o, j
        if jb >= 0:
            used[jb] = True
        ptp.append(jb >= 0)
    return sum(used), used, ptp


def per_image(dets_rows, gt_by_img, img_ids):
    pred = {}
    for r in dets_rows:
        if r[2] >= SCORE_THR:
            pred.setdefault(r[0], []).append([r[1], r[2], r[3], r[4], r[5], r[6]])
    stats = {}
    for i in img_ids:
        g = gt_by_img.get(i, []); p = pred.get(i, [])
        tp, _, _ = match(g, p)
        stats[i] = dict(n_gt=len(g), n_pred=len(p), n_tp=tp)
    return stats, pred


def pick(stats, ids, k, lo=6, hi=15):
    cand = [i for i in ids if lo <= stats[i]["n_gt"] <= hi]
    rnd = random.Random(SEED)
    return sorted(rnd.sample(cand, min(k, len(cand))), key=lambda i: ids.index(i))


def qual_fcs():
    files = sorted(FCS.glob("*/*_beta_0.02.png"))
    assert len(files) == 500, len(files)
    W, H = 2048, 1024  # Cityscapes frame size; checked for the drawn images in make_qual.py
    gt = {}
    for i, f in enumerate(files):
        t = f.with_suffix(".txt")
        if t.exists():
            for ln in t.read_text().split("\n"):
                if ln.strip():
                    c, x, y, w, h = map(float, ln.split())
                    w, h = w * W, h * H
                    gt.setdefault(i, []).append([int(c) + 1, x * W - w / 2, y * H - h / 2, x * W + w / 2, y * H + h / 2])
    dets = json.loads((HOME / "tta_m/fcs/n2048.json").read_text())
    ids = list(range(len(files)))
    stats, pred = per_image(dets, gt, ids)
    sel = pick(stats, ids, 6)
    out = dict(source="~/tta_m/fcs/n2048.json (RF-DETR-M single pass, long side 2048), GT = YOLO txt next to each image",
               score_thr=SCORE_THR, seed=SEED, rule="random (seed 2026) among images with 6-15 ground-truth objects",
               categories={k + 1: n for k, n in enumerate(NAMES)},
               stats={str(i): s for i, s in stats.items()},
               images=[dict(id=i, path=str(files[i]), city=files[i].parent.name, gt=gt.get(i, []), pred=pred.get(i, []),
                            **stats[i]) for i in sel])
    (DATA / "qual_fcs.json").write_text(json.dumps(out))
    print("FCS selected", sel)


def qual_acdc():
    d = json.loads(zipfile.ZipFile(ACDC_ZIP).read("gt_detection/fog/instancesonly_fog_val_gt_detection.json"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    gt, crowd = {}, {}
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        (crowd if a.get("iscrowd", 0) else gt).setdefault(a["image_id"], []).append([a["category_id"], x, y, x + w, y + h])
    dets = json.loads((HOME / "tta_m/acdc/n2048.json").read_text())
    ids = [im["id"] for im in d["images"]]
    files = {im["id"]: str(ACDC_IMG / im["file_name"]) for im in d["images"]}
    stats, pred = per_image(dets, gt, ids)
    sel = pick(stats, ids, 6)
    out = dict(source="~/tta_m/acdc/n2048.json (RF-DETR-M single pass, long side 2048), GT = official ACDC fog val json "
                      "(crowd boxes not counted, drawn dotted)",
               score_thr=SCORE_THR, seed=SEED, rule="random (seed 2026) among images with 6-15 ground-truth objects",
               categories={str(k): v for k, v in cats.items()},
               stats={str(i): s for i, s in stats.items()},
               images=[dict(id=i, path=files[i], gt=gt.get(i, []), crowd=crowd.get(i, []), pred=pred.get(i, []),
                            **stats[i]) for i in sel])
    (DATA / "qual_acdc.json").write_text(json.dumps(out))
    print("ACDC categories", cats, "selected", sel)


def qual_rtts():
    ids = (RTTS / "ImageSets/Main/test.txt").read_text().split()
    rnd = random.Random(SEED)
    order = ids[:]
    rnd.shuffle(order)
    for i in order:
        objs = []
        for o in ET.parse(RTTS / "Annotations" / f"{i}.xml").getroot().iter("object"):
            n = o.findtext("name").strip()
            if n not in RTTS_CLS:
                continue
            b = o.find("bndbox")
            objs.append([n, int(o.findtext("difficult") or 0)] + [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
        nd = sum(1 for o in objs if not o[1])
        if 6 <= nd <= 15:
            p = next((RTTS / "JPEGImages").glob(f"{i}.*"))
            (DATA / "qual_rtts_gt.json").write_text(json.dumps(dict(
                id=i, path=str(p), gt=objs, rule="first image of a seed-2026 shuffle of RTTS with 6-15 non-difficult objects",
                note="ground truth only (detections are added by --rtts-preds)")))
            print("RTTS picked", i)
            return


def per_scale():
    sys.path.insert(0, str(G2))
    import cs_fog_eval as E
    sets = {"clean": E.clean_val_gt, "fcs": E.fcs_gt, "acdc": E.acdc_gt}
    res = {}
    for setname, fn in sets.items():
        g, _, _ = fn()
        for tag in ("tta_m", "tta_l"):
            for p in ("n1792", "n2048", "n2304", "n2560"):
                f = HOME / tag / setname / f"{p}.json"
                if not f.exists():
                    continue
                rows = json.loads(f.read_text())
                per = {}
                for r in rows:
                    per.setdefault(r[0], []).append(r)
                dets = []
                for img, rr in per.items():
                    for r in sorted(rr, key=lambda r: -r[2])[:300]:
                        dets.append(dict(image_id=r[0], category_id=r[1], score=r[2],
                                         bbox=[r[3], r[4], r[5] - r[3], r[6] - r[4]]))
                v, _ = E.voc_ap50(g, dets)
                res[f"{tag}/{setname}/{p}"] = v
                print(tag, setname, p, round(v, 2), flush=True)
                (DATA / "per_scale.json").write_text(json.dumps(res, indent=1))


def rtts_preds():
    """Add the RF-DETR-M single-pass RTTS detections (~/tta_rtts/rtts/s576.json, cached by tta_rtts.py; same model
    and pass as the 71.54 row) to the already-picked RTTS image. Same rule as the other panels: score > 0.5; a match
    needs IoU >= 0.5 and the same class (greedy by score, VOC rule); difficult objects neither count nor penalise."""
    q = json.loads((DATA / "qual_rtts_gt.json").read_text())
    dets = json.loads((HOME / "tta_rtts/rtts/s576.json").read_text())
    pred = sorted(([int(c), float(s)] + [v + 1 for v in (x1, y1, x2, y2)]  # 0-based px -> VOC 1-based, as in scoring
                   for i, c, s, x1, y1, x2, y2 in dets if i == q["id"] and s > SCORE_THR), key=lambda p: -p[1])
    gt = q["gt"]
    used = [False] * len(gt)
    tp = ign = 0
    for p in pred:
        best, bj = 0.0, -1
        for j, (n, diff, a1, b1, a2, b2) in enumerate(gt):
            if RTTS_CLS.index(n) != p[0]:
                continue
            iw = max(0.0, min(p[4], a2) - max(p[2], a1) + 1); ih = max(0.0, min(p[5], b2) - max(p[3], b1) + 1)
            inter = iw * ih
            u = (p[4] - p[2] + 1) * (p[5] - p[3] + 1) + (a2 - a1 + 1) * (b2 - b1 + 1) - inter
            if inter / u > best:
                best, bj = inter / u, j
        if best >= 0.5 and gt[bj][1]:
            ign += 1
        elif best >= 0.5 and not used[bj]:
            used[bj] = True; tp += 1
    q.update(pred=pred, n_gt=sum(1 for g in gt if not g[1]), n_pred=len(pred) - ign, n_tp=tp,
             categories={str(k): n for k, n in enumerate(RTTS_CLS)},
             pred_source="~/tta_rtts/rtts/s576.json (RF-DETR-M trained on VOC-FOG, one pass at 576, score > 0.5)")
    q.pop("note", None)
    (DATA / "qual_rtts_gt.json").write_text(json.dumps(q))
    print("RTTS preds", q["id"], "n_pred", q["n_pred"], "tp", tp, "of", q["n_gt"])


if __name__ == "__main__":
    if "--rtts-preds" in sys.argv:
        rtts_preds()
    elif "--per-scale" in sys.argv:
        per_scale()
    else:
        copy_small()
        qual_fcs()
        qual_acdc()
        qual_rtts()
        if (HOME / "tta_rtts/rtts/s576.json").exists():
            rtts_preds()
