"""Test-time augmentation for the source-only RF-DETR rows: horizontal flip + several native-aspect scales, fused
with weighted box fusion (WBF). The TTA set is picked on the SOURCE domain (clean Cityscapes val) only; the fog sets
are scored once with the picked set.
Usage (WSL venv):
  python tta_eval.py run <M|L> <ckpt> <outdir> <clean|fcs|acdc|fcs3> <pass,pass,...>  # caches raw dets per pass
  python tta_eval.py select <outdir>                                     # combos on clean val -> selected{SFX}.txt
  python tta_eval.py score <outdir> <clean|fcs|acdc|fcs3> [combo]        # fuse + score (default: selected)
Fusion is set by FUSE (avg | pmax), FUSE_THR and MAXDET; outputs carry the suffix SFX ("" for avg 0.55, else
"_<FUSE><FUSE_THR>"), e.g. fcs_score_pmax0.55.json.
A pass is "n<long>" (native aspect, long side) or "n<long>f" (same, horizontally flipped)."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
import cs_fog_eval as E  # noqa: E402

def fcs3_gt():
    """Foggy Cityscapes val, all three fog densities pooled (beta 0.005 / 0.01 / 0.02, 1,500 images) = the protocol
    of HieraJEPA (Du et al., 2026), Table 1. Same label files and class list as fcs_gt."""
    files = sorted(f for b in ("0.005", "0.01", "0.02") for f in E.FCS.glob(f"*/*_beta_{b}.png"))
    assert len(files) == 1500, len(files)
    cats = [{"id": k + 1, "name": n} for k, n in enumerate(E.NAMES)]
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
    return dict(images=images, annotations=anns, categories=cats), imgs, {n: k + 1 for k, n in enumerate(E.NAMES)}


SETS = {"clean": E.clean_val_gt, "fcs": E.fcs_gt, "acdc": E.acdc_gt, "fcs3": fcs3_gt}
COMBOS = ["n2048", "n2048+n2048f", "n2304", "n2304+n2304f", "n2560+n2560f",
          "n2048+n2048f+n2304+n2304f", "n2048+n2048f+n2560+n2560f",
          "n1792+n1792f+n2048+n2048f+n2304+n2304f", "n2048+n2048f+n2304+n2304f+n2560+n2560f",
          "n1792+n1792f+n2048+n2048f+n2304+n2304f+n2560+n2560f"]


def run(model_tag, ckpt, outdir, setname, passes):
    from rfdetr import RFDETRLarge, RFDETRMedium
    Model = RFDETRLarge if model_tag == "L" else RFDETRMedium
    m = Model(num_classes=len(E.NAMES), pretrain_weights=ckpt)
    g, imgs, n2c = SETS[setname]()
    d = Path(outdir) / setname; d.mkdir(parents=True, exist_ok=True)
    for p in passes:
        f = d / f"{p}.json"
        if f.exists():
            continue
        flip = p.endswith("f"); long_side = int(p.strip("nf"))
        dets = []
        for img_id, path in imgs:
            im = Image.open(path).convert("RGB"); W = im.size[0]
            r = m.predict(ImageOps.mirror(im) if flip else im, threshold=0.001,
                          shape=E.native_shape(*im.size, long_side))
            if r.xyxy is None:
                continue
            for bb, s, c in zip(np.asarray(r.xyxy, float), np.asarray(r.confidence, float), np.asarray(r.class_id)):
                c = int(c)
                if 0 <= c < len(E.NAMES) and E.NAMES[c] in n2c:
                    x1, y1, x2, y2 = (W - bb[2], bb[1], W - bb[0], bb[3]) if flip else bb
                    dets.append([img_id, n2c[E.NAMES[c]], float(s), float(x1), float(y1), float(x2), float(y2)])
        f.write_text(json.dumps(dets))
        print(setname, p, len(dets), "dets", flush=True)


import os  # noqa: E402

MODE = os.environ.get("FUSE", "avg")          # avg (classic WBF score) | pmax
THR = float(os.environ.get("FUSE_THR", "0.55"))
SFX = "" if (MODE, THR) == ("avg", 0.55) else f"_{MODE}{THR}"


def wbf(boxes, scores, n_models, thr=None, pids=None):
    """boxes (N,4) xyxy, scores (N,), pids (N,) pass index, for one image and one class -> fused boxes, scores."""
    thr = THR if thr is None else thr
    order = np.argsort(-scores)
    members, pbest = [], []  # per cluster: list of (box, score); dict pass -> best score
    F = np.zeros((0, 4))
    for i in order:
        b, s = boxes[i], scores[i]
        p = int(pids[i]) if pids is not None else 0
        j = -1
        if len(F):
            iw = np.clip(np.minimum(F[:, 2], b[2]) - np.maximum(F[:, 0], b[0]), 0, None)
            ih = np.clip(np.minimum(F[:, 3], b[3]) - np.maximum(F[:, 1], b[1]), 0, None)
            inter = iw * ih
            u = (F[:, 2] - F[:, 0]) * (F[:, 3] - F[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            iou = inter / np.maximum(u, 1e-9)
            k = int(np.argmax(iou))
            if iou[k] > thr:
                j = k
        if j < 0:
            members.append([(b, s)]); pbest.append({p: s}); F = np.vstack([F, b[None]])
        else:
            members[j].append((b, s)); pbest[j][p] = max(pbest[j].get(p, 0.0), s)
            w = np.array([x[1] for x in members[j]])
            F[j] = (np.stack([x[0] for x in members[j]]) * w[:, None]).sum(0) / w.sum()
    if pids is None or MODE == "avg":
        out_s = np.array([np.mean([x[1] for x in mm]) * min(len(mm), n_models) / n_models for mm in members])
    else:  # "pmax": best member score of each pass, averaged over all passes (missing pass = 0), so
        # duplicate low-score DETR queries of one pass do not drag the cluster score down
        out_s = np.array([sum(best.values()) / n_models for best in pbest])
    return F, out_s


def fuse(outdir, setname, combo):
    passes = combo.split("+")
    d = Path(outdir) / setname
    allp = [json.loads((d / f"{p}.json").read_text()) for p in passes]
    if len(passes) == 1:
        rows = allp[0]
    else:
        by = {}
        for pi, dets in enumerate(allp):
            for r in dets:
                by.setdefault((r[0], r[1]), []).append(r[2:] + [pi])
        rows = []
        for (img, cat), rr in by.items():
            a = np.array(rr)
            F, S = wbf(a[:, 1:5], a[:, 0], len(passes), pids=a[:, 5])
            rows += [[img, cat, float(s), *map(float, b)] for b, s in zip(F, S)]
    # keep the top 1000 per image (pycocotools maxDets upper bound)
    per = {}
    for r in rows:
        per.setdefault(r[0], []).append(r)
    dets = []
    for img, rr in per.items():
        for r in sorted(rr, key=lambda r: -r[2])[:int(os.environ.get("MAXDET", "1000"))]:
            dets.append(dict(image_id=r[0], category_id=r[1], score=r[2], bbox=[r[3], r[4], r[5] - r[3], r[6] - r[4]]))
    g, _, _ = SETS[setname]()
    a, pa = E.coco_ap50(g, dets)
    v, pv = E.voc_ap50(g, dets)
    return dict(combo=combo, coco_ap50=a, voc_ap50=v, per_class_voc=pv)


def main():
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6].split(","))
    elif cmd == "select":
        outdir = sys.argv[2]
        res = [fuse(outdir, "clean", c) for c in COMBOS]
        for r in res:
            print(f"clean {r['combo']}: VOC AP50 {r['voc_ap50']:.2f}  COCO AP50 {r['coco_ap50']:.2f}", flush=True)
        best = max(res, key=lambda r: r["voc_ap50"])
        (Path(outdir) / f"selected{SFX}.txt").write_text(best["combo"])
        (Path(outdir) / f"clean_select{SFX}.json").write_text(json.dumps(res, indent=1))
        print("SELECTED", best["combo"], f"{best['voc_ap50']:.2f}", flush=True)
    elif cmd == "score":
        outdir, setname = sys.argv[2], sys.argv[3]
        combo = sys.argv[4] if len(sys.argv) > 4 else (Path(outdir) / f"selected{SFX}.txt").read_text().strip()
        r = fuse(outdir, setname, combo)
        (Path(outdir) / f"{setname}_score{SFX}.json").write_text(json.dumps(r, indent=1))
        print(f"{setname} [{combo}]: COCO AP50 {r['coco_ap50']:.2f}  VOC AP50 {r['voc_ap50']:.2f}", flush=True)


if __name__ == "__main__":
    main()
