"""Plain DCP (no gamma) and a global-blend variant in front of the RTTS-trained detector (Table rttsdehaze).
Inference only, with the three in-domain seeds of seed_eval.py.

Front-ends (same dcp() / combined_alpha() / lg() as data_prep/abc_prep.py: omega 0.97, t0 0.08, guided filter r 40):
  dcp_plain    : J = DCP output, no gamma.
  global_blend : abar = image mean of the selective map combined_alpha(im, t); out = lg(abar*J + (1-abar)*im, abar),
                 i.e. the selective dehazer with its spatial map replaced by one scalar per image.
Usage: python plain_dcp.py gen,indomain,post
Outputs: perimage/seeds/rttsdehaze__{tag}__s{s}.pkl.gz, results/plain_dcp_detail.csv, plain_dcp_readings.md."""
import csv, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_prep"))
import seed_eval as G                                     # helpers and paths of the seed evaluation (no side effects)
import abc_prep as P                                         # the exact dehazing functions of the paper's DCP+gamma arm

NEW = ["dcp_plain", "global_blend"]
OLD = ["raw", "selective", "dcp_gamma"]
DIRS = {t: G.GENDIR / t / "images" for t in NEW}


def _one(f):
    import cv2
    out = {}
    im = cv2.imread(str(f)).astype(np.float32) / 255
    J, t = P.dcp(im)
    a = P.combined_alpha(im, t); abar = float(a.mean())
    imgs = {"dcp_plain": J, "global_blend": P.lg(abar * J + (1 - abar) * im, np.full(a.shape, abar, np.float32))}
    for tag, x in imgs.items():
        cv2.imwrite(str(DIRS[tag] / f.name), (np.clip(x, 0, 1) * 255).astype(np.uint8))
    return f.stem, abar


def step_gen():
    import os
    files = G.rtts_files()
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
        if not (d.parent / "labels").exists():
            os.symlink(str(G.SRC_LBL), str(d.parent / "labels"))
    todo = [f for f in files if not all((DIRS[t] / f.name).exists() for t in NEW)]
    print(f"[gen] {len(todo)} of {len(files)} to generate", flush=True)
    t0 = time.time()
    with Pool(12) as pool:
        res = pool.map(_one, todo, chunksize=8)
    print(f"[gen] done in {time.time() - t0:.0f} s", flush=True)
    if res:
        with open(G.RES / "global_blend_abar.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["stem", "abar"]); w.writerows(res)
        ab = np.array([r[1] for r in res]); print(f"[gen] abar mean {ab.mean():.3f}, median {np.median(ab):.3f}", flush=True)


def step_indomain():
    from ultralytics import YOLO
    files = G.rtts_files()
    for s in G.SEEDS:
        det = YOLO(str(G.run_dir(G.INDOMAIN, s) / "weights/best.pt"))
        for tag in NEW:
            out = G.PS / f"rttsdehaze__{tag}__s{s}.pkl.gz"
            if out.exists():
                continue
            d = DIRS[tag]
            assert all((d / f.name).exists() for f in files), f"{tag}: inputs incomplete"
            per, val = G.val_perimage(det, d.parent, [d / f.name for f in files], f"rd_{tag}_s{s}", 8, dict(enumerate(G.NAMES)))
            G.dump(out, per)
            print(f"[indomain] s{s} {tag:12s} n={len(per)} val {val:.2f} offline {G.m50_of(per):.2f}", flush=True)
        del det
    print("INDOMAIN_DONE", flush=True)


def step_post():
    rows = []
    for s in G.SEEDS:
        per = {t: G.load(G.PS / f"rttsdehaze__{t}__s{s}.pkl.gz") for t in OLD + NEW}
        stems = sorted(set.intersection(*[set(p) for p in per.values()])); n = len(stems)
        A = {t: [p[x] for x in stems] for t, p in per.items()}
        rng = np.random.default_rng(0); idxs = [rng.integers(0, n, n) for _ in range(2000)]   # as rttsdehaze_boot.py
        cfgs = {t: np.array([t] * n, dtype=object) for t in A if t != "raw"}
        rows += G.boot_rows(A, "raw", cfgs, idxs, np.arange(n), dict(block="indomain", seed=s, dataset="rtts"))
        # paired selective - global_blend (reading 5)
        sel = np.array([G.ap_vec([A["selective"][i] for i in ix])[0] for ix in idxs])
        glb = np.array([G.ap_vec([A["global_blend"][i] for i in ix])[0] for ix in idxs])
        full = np.arange(n); d0 = G.ap_vec([A["selective"][i] for i in full])[0] - G.ap_vec([A["global_blend"][i] for i in full])[0]
        lo, hi = np.percentile(sel - glb, [2.5, 97.5])
        rows.append(dict(block="indomain", seed=s, dataset="rtts", config="selective_minus_global_blend", metric="map50",
                         dehazed=n, n=n, raw=np.nan, value=np.nan, delta=float(d0), ci_lo=float(lo), ci_hi=float(hi),
                         p_two_sided=float(2 * min(((sel - glb) <= 0).mean(), ((sel - glb) >= 0).mean()))))
        print(f"[post] seed {s} done", flush=True)
    with open(G.RES / "plain_dcp_detail.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    mean = {c: float(np.mean([r["delta"] for r in rows if r["config"] == c])) for c in {r["config"] for r in rows}}
    per_seed = {c: [round(r["delta"], 2) for r in rows if r["config"] == c] for c in mean}
    r4 = mean["dcp_plain"] <= -1.0 and mean["global_blend"] <= -1.0
    r5 = mean["selective_minus_global_blend"] >= 0.5
    lines = ["# Plain-DCP / global-blend readings", ""]
    for c in sorted(mean):
        lines.append(f"- {c}: per seed {per_seed[c]}, 3-seed mean {mean[c]:+.3f}")
    lines += ["", f"Reading 4 (dcp_plain and global_blend 3-seed mean delta <= -1.0): {'HOLDS' if r4 else 'FAILS'}",
              f"Reading 5 (selective - global_blend 3-seed mean >= +0.5): {'HOLDS' if r5 else 'FAILS'}"]
    (G.RES / "plain_dcp_readings.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    G.PS.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1].split(","):
        print(f"===== {name} {time.strftime('%F %T')}", flush=True)
        {"gen": step_gen, "indomain": step_indomain, "post": step_post}[name]()
