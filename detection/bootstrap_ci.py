"""Image-level bootstrap 95% CIs for the RF-DETR headline rows (Foggy Cityscapes, ACDC fog, FCS pooled, RTTS).

Detections are fused by the ORIGINAL code (tta_eval.fuse / tta_rtts.fuse, FUSE=pmax, THR 0.55, cap 300) from the
cached per-pass files; the scorer is replaced by a capture hook. VOC matching is per image, so each detection's
TP / FP / ignore status is fixed; a resample only re-weights images (weight = times drawn). The full-sample score
(all weights 1) must reproduce the paper value. Resamples are shared by all rows of one benchmark (paired).
Usage (WSL venv): python bootstrap_ci.py <fcs|acdc|fcs3|rtts> [B]"""
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ["FUSE"] = "pmax"
os.environ["FUSE_THR"] = "0.55"
os.environ["MAXDET"] = "300"
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402

import cs_fog_eval as E  # noqa: E402
import rtts_voc_eval as R  # noqa: E402
import tta_eval as T  # noqa: E402
import tta_rtts as TR  # noqa: E402

H = Path.home()
OUT = Path(__file__).parent
CACHE = H / "boot_cache"
CACHE.mkdir(exist_ok=True)
P8 = "n1792+n1792f+n2048+n2048f+n2304+n2304f+n2560+n2560f"
M8 = P8.replace("n", "Mn")
L8 = P8.replace("n", "Ln")
RM8 = "s448+s448f+s576+s576f+s704+s704f+s832+s832f"
RL6 = "s576+s576f+s704+s704f+s832+s832f"
ROWS_CS = [("M single", "tta_m", "n2048"), ("M + TTA", "tta_m", P8), ("L single", "tta_l", "n2048"),
           ("L + TTA", "tta_l", P8), ("M+L ensemble", "tta_ml", M8 + "+" + L8)]
ROWS_RTTS = [("M single", "tta_rtts", "s576"), ("M + TTA", "tta_rtts", RM8), ("L single", "tta_rtts_L", "s704"),
             ("L + TTA", "tta_rtts_L", RL6),
             ("M+L ensemble", "tta_rtts_ml", RM8.replace("s", "Ms") + "+" + RL6.replace("s", "Ls"))]
EXPECT = {  # paper values (VOC AP50)
    "fcs": {"M single": 56.30, "M + TTA": 59.09, "M+L ensemble": 60.65},
    "acdc": {"M single": 72.32, "M + TTA": 79.82, "M+L ensemble": 81.71},
    "fcs3": {"M single": 63.94, "M + TTA": 66.56, "L single": 63.00, "L + TTA": 66.83, "M+L ensemble": 67.94},
    "rtts": {"M single": 71.54, "M + TTA": 75.65, "L single": 71.46, "L + TTA": 75.27, "M+L ensemble": 76.85},
}

CAP = {}


def _cap_voc(g, dets):
    CAP["g"], CAP["dets"] = g, dets
    return 0.0, {}


def _cap_rtts(ids, gt, dets):
    CAP["ids"], CAP["gt"], CAP["dets"] = ids, gt, dets
    return {c: 0.0 for c in R.CLS}


E.voc_ap50 = _cap_voc
E.coco_ap50 = lambda g, d: (0.0, {})
R.evaluate = _cap_rtts


def flags_cs(g, dets):
    """Same matching as cs_fog_eval.voc_ap50 -> per class (image index, status 1 TP / 0 FP / -1 ignored), npos."""
    ids = [im["id"] for im in g["images"]]
    idx = {i: k for k, i in enumerate(ids)}
    npos = np.zeros((len(ids), len(g["categories"])))
    out = []
    for ci, c in enumerate(g["categories"]):
        G = {}
        for a in g["annotations"]:
            if a["category_id"] != c["id"]:
                continue
            x, y, w, h = a["bbox"]
            G.setdefault(a["image_id"], []).append([x, y, x + w, y + h, a.get("iscrowd", 0), False])
            if not a.get("iscrowd", 0):
                npos[idx[a["image_id"]], ci] += 1
        D = sorted([d for d in dets if d["category_id"] == c["id"]], key=lambda d: -d["score"])
        st = np.zeros(len(D), np.int8)
        im = np.zeros(len(D), np.int64)
        for n, d in enumerate(D):
            im[n] = idx[d["image_id"]]
            x, y, w, h = d["bbox"]
            bb = [x, y, x + w, y + h]
            best, jb = 0.0, -1
            for j, gg in enumerate(G.get(d["image_id"], [])):
                iw = max(min(bb[2], gg[2]) - max(bb[0], gg[0]), 0)
                ih = max(min(bb[3], gg[3]) - max(bb[1], gg[1]), 0)
                inter = iw * ih
                u = (bb[2] - bb[0]) * (bb[3] - bb[1]) + (gg[2] - gg[0]) * (gg[3] - gg[1]) - inter
                o = inter / u if u > 0 else 0
                if o > best:
                    best, jb = o, j
            if best > 0.5:
                gg = G[d["image_id"]][jb]
                if gg[4]:
                    st[n] = -1
                    continue
                if not gg[5]:
                    st[n] = 1
                    gg[5] = True
            # else FP (0)
        out.append((im, st))
    return out, npos, True  # True: a class with no positives is NaN (nanmean), as in voc_ap50


def flags_rtts(ids, gt, dets):
    """Same matching as rtts_voc_eval.evaluate (difficult ignored, +1 pixel convention)."""
    idx = {i: k for k, i in enumerate(ids)}
    npos = np.zeros((len(ids), len(R.CLS)))
    out = []
    for c in range(len(R.CLS)):
        Rr = {}
        for i in ids:
            g = [(b, d) for (k, b, d) in gt[i] if k == c]
            Rr[i] = (np.array([b for b, _ in g]).reshape(-1, 4), np.array([d for _, d in g], bool), [False] * len(g))
            npos[idx[i], c] = sum(1 for _, d in g if not d)
        D = sorted([d for d in dets if d[1] == c], key=lambda d: -d[2])
        st = np.zeros(len(D), np.int8)
        im = np.zeros(len(D), np.int64)
        for n, (i, _, _, bb) in enumerate(D):
            im[n] = idx[i]
            BB, dif, used = Rr[i]
            ovmax, jmax = -1.0, -1
            if len(BB):
                ix1 = np.maximum(BB[:, 0], bb[0]); iy1 = np.maximum(BB[:, 1], bb[1])
                ix2 = np.minimum(BB[:, 2], bb[2]); iy2 = np.minimum(BB[:, 3], bb[3])
                iw = np.maximum(ix2 - ix1 + 1.0, 0.0); ih = np.maximum(iy2 - iy1 + 1.0, 0.0)
                inter = iw * ih
                uni = ((bb[2] - bb[0] + 1.0) * (bb[3] - bb[1] + 1.0) +
                       (BB[:, 2] - BB[:, 0] + 1.0) * (BB[:, 3] - BB[:, 1] + 1.0) - inter)
                ov = inter / uni
                jmax = int(np.argmax(ov)); ovmax = float(ov[jmax])
            if ovmax > 0.5:
                if dif[jmax]:
                    st[n] = -1
                    continue
                if not used[jmax]:
                    st[n] = 1
                    used[jmax] = True
        out.append((im, st))
    return out, npos, False


def voc_ap_vec(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    j = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[j + 1] - mrec[j]) * mpre[j + 1]))


def score(F, w):
    fl, npos, nan_empty = F
    aps = []
    for ci, (im, tpm, fpm) in enumerate(fl):
        n = float((w * npos[:, ci]).sum())
        if n == 0 and nan_empty:
            aps.append(np.nan)
            continue
        ww = w[im]
        tp = np.cumsum(ww * tpm)
        fp = np.cumsum(ww * fpm)
        aps.append(voc_ap_vec(tp / max(n, 1.0), tp / np.maximum(tp + fp, 1e-12)))
    return 100 * float(np.nanmean(aps))


def row_flags(setname, outdir, combo):
    f = CACHE / f"{setname}__{outdir}__{combo.replace('+', '_')}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    t = time.time()
    CAP.clear()
    if setname == "rtts":
        TR.fuse(H / outdir, "rtts", combo)
        fl, npos, ne = flags_rtts(CAP["ids"], CAP["gt"], CAP["dets"])
    else:
        T.fuse(str(H / outdir), setname, combo)
        fl, npos, ne = flags_cs(CAP["g"], CAP["dets"])
    CAP.clear()
    F = ([(im, (st == 1).astype(np.float64), (st == 0).astype(np.float64)) for im, st in fl], npos, ne)
    f.write_bytes(pickle.dumps(F))
    print(f"  fused + flagged {setname} {outdir} [{combo[:40]}...] in {time.time() - t:.0f}s", flush=True)
    return F


def main():
    setname = sys.argv[1]
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    rows = ROWS_RTTS if setname == "rtts" else ROWS_CS
    Fs = [row_flags(setname, od, cb) for _, od, cb in rows]
    N = Fs[0][1].shape[0]
    full = [score(F, np.ones(N)) for F in Fs]
    for (name, _, _), v in zip(rows, full):
        exp = EXPECT[setname].get(name)
        print(f"{setname} {name}: full {v:.4f}" + (f"  paper {exp:.2f}  {'OK' if abs(v - exp) < 0.006 else 'MISMATCH'}" if exp else ""), flush=True)
    rng = np.random.default_rng(20261217)
    S = np.zeros((B, len(rows)))
    t = time.time()
    for b in range(B):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(np.float64)
        S[b] = [score(F, w) for F in Fs]
        if b % 200 == 0:
            print(f"  {b}/{B} {time.time() - t:.0f}s", flush=True)
    res = dict(set=setname, n_images=N, B=B, seed=20261217, rows=[])
    for k, (name, od, cb) in enumerate(rows):
        lo, hi = np.percentile(S[:, k], [2.5, 97.5])
        res["rows"].append(dict(name=name, outdir=od, combo=cb, full=full[k], boot_mean=float(S[:, k].mean()),
                                boot_sd=float(S[:, k].std(ddof=1)), ci95=[float(lo), float(hi)]))
        print(f"{setname} {name}: {full[k]:.2f} [{lo:.2f}, {hi:.2f}] sd {S[:, k].std(ddof=1):.2f}", flush=True)
    np.save(OUT / f"boot_{setname}.npy", S)
    (OUT / f"boot_{setname}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
