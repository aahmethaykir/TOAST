"""Extra CPU analyses; steps run in order and each can be run alone (argv[1]).
 fctrain : the synthetic gate signal (mean(1-t), fc_gated_test_comb.tmean) on the Foggy Cityscapes TRAIN split
           (2975 scenes x 3 densities) -> held-out thresholds for the synthetic gate (none of these is evaluated);
 clear   : FADE (pyfade; the scorer and 1024-px preprocessing of the real-fog gate) and the transmission proxy on
           CLEAR frames - ACDC's clear-weather reference drives of the fog routes (train_ref + val_ref) and
           Cityscapes val - to measure how often a fixed threshold fires without fog;
 neardup : 64-bit DCT perceptual-hash check for near-duplicates between the RTTS train and test splits.
Writes benchmark/results/fc_train_proxy.csv, clear_frames_fade.csv, rtts_split_neardup.csv."""
import csv, glob, os, sys, tempfile
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np

PROJ = Path("/path/to/repo"); H = Path.home() / "dehaze_bench"; RES = PROJ / "benchmark/results"
sys.path.insert(0, str(PROJ / "benchmark/paper_scripts/synthetic_gate")); sys.path.insert(0, str(PROJ / "benchmark/paper_scripts/data_prep"))
sys.path.insert(0, str(PROJ / "real_time_dehazing_OD"))

def fc_one(ip):
    import fc_gated_test_comb as G
    bv = ip.rsplit("_beta_", 1)[1][:-4]; stem = Path(ip).stem.split("_leftImg8bit_foggy")[0]
    return stem, bv, G.tmean(G.load(ip))
def step_fctrain():
    files = sorted(glob.glob(str(H / "foggy_cs_native/leftImg8bit_foggy/train/*/*_leftImg8bit_foggy_beta_*.png")))
    print(f"[fctrain] {len(files)} train images", flush=True)
    with Pool(6) as pool: rows = pool.map(fc_one, files, chunksize=16)
    with open(RES / "fc_train_proxy.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["stem", "beta", "proxy"]); w.writerows(rows)
    v = np.array([r[2] for r in rows]); print(f"[fctrain] median {np.median(v):.4f}  Q75 {np.quantile(v, .75):.4f}", flush=True)

def clear_one(args):
    src, p = args
    import rtts_strata_engines as RS
    from pyfade import fade
    from src.selective_dehaze import dehaze as sel
    bgr = cv2.imread(p); h, w = bgr.shape[:2]
    if max(h, w) > RS.MAXDIM: s = RS.MAXDIM / max(h, w); bgr = cv2.resize(bgr, (int(w * s), int(h * s)))
    im = ((bgr.astype(np.float32) / 255) * 255).astype(np.uint8)          # exactly acdc_prep.score() for calib frames
    fd, fn = tempfile.mkstemp(suffix=".png"); os.close(fd); cv2.imwrite(fn, im)
    try: f = float(fade(fn))
    finally: os.remove(fn)
    return src, Path(p).stem, f, float(sel(im, return_haze=True)[1])
def step_clear():
    jobs = [("acdc_fog_ref", p) for sp in ("train_ref", "val_ref") for p in sorted(glob.glob(str(H / f"acdc/rgb_anon/fog/{sp}/*/*.png")))]
    jobs += [("cityscapes_val_clear", p) for p in sorted(glob.glob(str(H / "foggy_cs_native/leftImg8bit/val/*/*_leftImg8bit.png")))]
    print(f"[clear] {len(jobs)} clear frames", flush=True)
    with Pool(6) as pool: rows = pool.map(clear_one, jobs, chunksize=8)
    with open(RES / "clear_frames_fade.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["source", "stem", "fade", "proxy"]); w.writerows(rows)
    for src in ("acdc_fog_ref", "cityscapes_val_clear"):
        v = np.array([r[2] for r in rows if r[0] == src]); pr = np.array([r[3] for r in rows if r[0] == src])
        print(f"[clear] {src:21s} n={len(v)} FADE median {np.median(v):.3f} max {v.max():.3f}; "
              f">=3.118: {(v >= 3.118).sum()}  >=3.266: {(v >= 3.266).sum()}  >=3.306: {(v >= 3.306).sum()};  proxy>=0.6245: {(pr >= 0.6245).sum()}", flush=True)

def phash(p):
    g = cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].ravel(); bits = d > np.median(d[1:]); return np.packbits(bits)
def step_neardup():
    split = {}
    for l in (H / "abc/split.txt").read_text().splitlines():
        q = l.split()
        if len(q) == 2: split.setdefault(q[0], []).append(q[1])
    img = lambda s, sp: str(H / "abc/A_raw/images" / sp / f"{s}.png")
    tr = [s for s in split["train"] if Path(img(s, "train")).exists()]; te = [s for s in split["test"] if Path(img(s, "test")).exists()]
    with Pool(6) as pool:
        htr = np.array(pool.map(phash, [img(s, "train") for s in tr], chunksize=32)); hte = np.array(pool.map(phash, [img(s, "test") for s in te], chunksize=32))
    pop = np.unpackbits(np.bitwise_xor(hte[:, None, :], htr[None, :, :]), axis=2).sum(2)     # (test, train) Hamming distances
    j = pop.argmin(1); dmin = pop[np.arange(len(te)), j]
    with open(RES / "rtts_split_neardup.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["test_stem", "nearest_train_stem", "hamming"])
        for i in np.argsort(dmin): w.writerow([te[i], tr[j[i]], int(dmin[i])])
    print(f"[neardup] train {len(tr)} test {len(te)} (split file: train {len(split['train'])} val {len(split.get('val', []))} "
          f"test {len(split['test'])}); test images whose nearest train image is within Hamming 0/4/8/10: "
          f"{(dmin == 0).sum()}/{(dmin <= 4).sum()}/{(dmin <= 8).sum()}/{(dmin <= 10).sum()}", flush=True)

if __name__ == "__main__":
    steps = {"fctrain": step_fctrain, "clear": step_clear, "neardup": step_neardup}
    for name in (sys.argv[1].split(",") if len(sys.argv) > 1 else list(steps)):
        print(f"===== {name}", flush=True); steps[name]()
    print("CPU_CHECKS_DONE", flush=True)
