"""TTA for the RTTS row (RF-DETR-M trained on synthetic VOC-FOG, checkpoint_best_total), same protocol as the
Cityscapes rows: passes = square input sizes x {orig, h-flip}, fused by WBF with the consensus score (pmax, IoU 0.55,
cap 300 per image). The TTA set is picked on the SOURCE split only (synthetic VOC-FOG test, 2,129 images, the split
that also picked the checkpoint); RTTS (4,322 images) is scored once with the picked set, with the standard RTTS
evaluator (rtts_voc_eval.evaluate: VOC all-point AP50, difficult ignored).
Usage (WSL venv):
  python tta_rtts.py run <ckpt> <outdir> <vocfog|rtts> <pass,...>   # pass = s<size> or s<size>f
  python tta_rtts.py select <outdir>                                 # combos on vocfog -> selected_pmax.txt
  python tta_rtts.py score <outdir> <vocfog|rtts> [combo]"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("FUSE", "pmax")
import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import rtts_voc_eval as R  # noqa: E402
import tta_eval as T  # noqa: E402

CLS = R.CLS
VOCFOG = Path.home() / "datasets/VOC_FOG/rfdetr/valid"
MAXDET = int(os.environ.get("MAXDET", "300"))
COMBOS = ["s576", "s576+s576f", "s704+s704f", "s448+s448f+s576+s576f", "s576+s576f+s704+s704f",
          "s448+s448f+s576+s576f+s704+s704f", "s576+s576f+s704+s704f+s832+s832f",
          "s448+s448f+s576+s576f+s704+s704f+s832+s832f"]


def images(setname):
    """-> list of (image key, path), gt in the format of rtts_voc_eval.evaluate (ids, gt dict)."""
    if setname == "rtts":
        ids, gt = R.load_gt()
        paths = []
        for i in ids:
            p = R.RTTS / "JPEGImages" / f"{i}.png"
            if not p.exists():
                p = next((R.RTTS / "JPEGImages").glob(f"{i}.*"))
            paths.append((i, p))
        return paths, ids, gt
    files = sorted((VOCFOG / "images").iterdir())
    gt, ids, paths = {}, [], []
    for f in files:
        W, H = Image.open(f).size
        objs = []
        t = VOCFOG / "labels" / (f.stem + ".txt")
        if t.exists():
            for ln in t.read_text().split("\n"):
                if ln.strip():
                    c, x, y, w, h = ln.split()
                    x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
                    # 1-based VOC-style pixel box (the evaluator adds +1 to widths)
                    objs.append((int(c), [x - w / 2 + 1, y - h / 2 + 1, x + w / 2, y + h / 2], 0))
        gt[f.stem] = objs; ids.append(f.stem); paths.append((f.stem, f))
    return paths, ids, gt


def run(ckpt, outdir, setname, passes):
    from rfdetr import RFDETRLarge, RFDETRMedium
    Model = RFDETRLarge if os.environ.get("MODEL") == "L" else RFDETRMedium
    m = Model(num_classes=len(CLS), pretrain_weights=ckpt)
    paths, _, _ = images(setname)
    d = Path(outdir) / setname; d.mkdir(parents=True, exist_ok=True)
    for p in passes:
        f = d / f"{p}.json"
        if f.exists():
            continue
        flip = p.endswith("f"); size = int(p.strip("sf"))
        dets = []
        for key, path in paths:
            im = Image.open(path).convert("RGB"); W = im.size[0]
            r = m.predict(ImageOps.mirror(im) if flip else im, threshold=0.001, shape=(size, size))
            if r.xyxy is None:
                continue
            for bb, s, c in zip(np.asarray(r.xyxy, float), np.asarray(r.confidence, float), np.asarray(r.class_id)):
                c = int(c)
                if 0 <= c < len(CLS):
                    x1, y1, x2, y2 = (W - bb[2], bb[1], W - bb[0], bb[3]) if flip else bb
                    dets.append([key, c, float(s), float(x1), float(y1), float(x2), float(y2)])
        f.write_text(json.dumps(dets))
        print(setname, p, len(dets), "dets", flush=True)


def fuse(outdir, setname, combo):
    passes = combo.split("+")
    d = Path(outdir) / setname
    allp = [json.loads((d / f"{p}.json").read_text()) for p in passes]
    by = {}
    for pi, dets in enumerate(allp):
        for r in dets:
            by.setdefault((r[0], r[1]), []).append(r[2:] + [pi])
    per = {}
    for (key, cat), rr in by.items():
        a = np.array(rr, dtype=float)
        if len(passes) == 1:
            F, S = a[:, 1:5], a[:, 0]
        else:
            F, S = T.wbf(a[:, 1:5], a[:, 0], len(passes), pids=a[:, 5])
        per.setdefault(key, []).extend((cat, float(s), b) for b, s in zip(F, S))
    dets = []
    for key, rr in per.items():
        for cat, s, b in sorted(rr, key=lambda r: -r[1])[:MAXDET]:
            dets.append((key, cat, s, [b[0] + 1, b[1] + 1, b[2] + 1, b[3] + 1]))  # 0-based px -> VOC 1-based
    _, ids, gt = images(setname)
    aps = R.evaluate(ids, gt, dets)
    return dict(combo=combo, mAP50=100 * float(np.mean(list(aps.values()))), per_class={k: 100 * v for k, v in aps.items()},
                fuse=T.MODE, thr=T.THR, maxdet=MAXDET)


def main():
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(","))
    elif cmd == "select":
        outdir = Path(sys.argv[2])
        res = [fuse(outdir, "vocfog", c) for c in COMBOS]
        for r in res:
            print(f"vocfog {r['combo']}: VOC AP50 {r['mAP50']:.2f}", flush=True)
        best = max(res, key=lambda r: r["mAP50"])
        (outdir / "selected_pmax.txt").write_text(best["combo"])
        (outdir / "vocfog_select.json").write_text(json.dumps(res, indent=1))
        print("SELECTED", best["combo"], f"{best['mAP50']:.2f}", flush=True)
    elif cmd == "score":
        outdir, setname = Path(sys.argv[2]), sys.argv[3]
        combo = sys.argv[4] if len(sys.argv) > 4 else (outdir / "selected_pmax.txt").read_text().strip()
        r = fuse(outdir, setname, combo)
        (outdir / f"{setname}_score_{combo.replace('+', '_')}.json").write_text(json.dumps(r, indent=1))
        print(f"{setname} [{combo}]: VOC AP50 {r['mAP50']:.2f}  " +
              "  ".join(f"{k} {v:.1f}" for k, v in r["per_class"].items()), flush=True)


if __name__ == "__main__":
    main()
