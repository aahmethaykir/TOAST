"""Per-frame FADE on Foggy Cityscapes beta=0.02 val (500 frames) for fig_fade_dist (make_findings.py).

Same scorer and preprocessing as the 1,000 clear reference frames (benchmark/paper_scripts/cpu_checks/cpu_checks.py,
step 'clear'): pyfade on the frame resized to a long side of RS.MAXDIM (1,024 px), written to a temporary PNG.
The Cityscapes half of the clear reference is the same 500 val scenes without fog, so the two sets are paired.
CPU only. Run in WSL with low priority:
  nice -n 19 ionice -c3 ~/dehaze_bench/venv/bin/python collect_fade_fcs.py
Writes ../data/fade_fcs002_val.csv (stem, fade)."""
import csv, glob, os, sys, tempfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

PROJ = Path("/path/to/repo")
H = Path.home() / "dehaze_bench"
OUT = Path(__file__).resolve().parent.parent / "data" / "fade_fcs002_val.csv"
sys.path.insert(0, str(PROJ / "benchmark/paper_scripts/data_prep"))


def one(p):
    import rtts_strata_engines as RS
    from pyfade import fade
    bgr = cv2.imread(p); h, w = bgr.shape[:2]
    if max(h, w) > RS.MAXDIM:
        s = RS.MAXDIM / max(h, w); bgr = cv2.resize(bgr, (int(w * s), int(h * s)))
    im = ((bgr.astype(np.float32) / 255) * 255).astype(np.uint8)  # identical to cpu_checks.clear_one
    fd, fn = tempfile.mkstemp(suffix=".png"); os.close(fd); cv2.imwrite(fn, im)
    try:
        f = float(fade(fn))
    finally:
        os.remove(fn)
    return Path(p).stem.split("_leftImg8bit_foggy")[0], f


if __name__ == "__main__":
    files = sorted(glob.glob(str(H / "foggy_cs_native/leftImg8bit_foggy/val/*/*_leftImg8bit_foggy_beta_0.02.png")))
    print(f"{len(files)} frames", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        rows = pool.map(one, files, chunksize=8)
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["stem", "fade"]); w.writerows(rows)
    v = np.array([r[1] for r in rows])
    print(f"n={len(v)} median {np.median(v):.3f} q25 {np.quantile(v, .25):.3f} q75 {np.quantile(v, .75):.3f} "
          f"min {v.min():.3f} max {v.max():.3f}; <=2.3961: {(v <= 2.3961).sum()}", flush=True)
