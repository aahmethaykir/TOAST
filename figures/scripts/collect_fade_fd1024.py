"""Per-frame FADE on the 33 Foggy Driving fine-label frames at a 1,024-px long side, for fig_fade_dist.

benchmark/results/fd_full_fade.csv scored Foggy Driving at native size (1280x960 for all 33 fine frames), while the
1,000 clear reference frames, ACDC fog and Foggy Cityscapes were scored at a 1,024-px long side. This script rescores
the 33 frames with the same scorer and preprocessing as the clear frames (collect_fade_fcs.one), so the FD row of the
figure uses one protocol. CPU only, 33 frames. Run in WSL with low priority:
  nice -n 19 ionice -c3 ~/dehaze_bench/venv/bin/python collect_fade_fd1024.py
Writes ../data/fade_fd33_1024.csv (stem, fade, fade_native)."""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from collect_fade_fcs import one

H = Path.home() / "dehaze_bench"
FD = H / "Foggy_Driving" / "Foggy_Driving"
DATA = Path(__file__).resolve().parent.parent / "data"
PROJ = Path("/path/to/repo")
OUT = DATA / "fade_fd33_1024.csv"


def one_fd(p):
    stem, f = one(p)
    return stem.replace("_leftImg8bit", ""), f


if __name__ == "__main__":
    rels = [r.strip() for r in (FD / "lists_file_names" / "leftImg8bit_testfine_filenames.txt").read_text().splitlines()
            if r.strip()]
    stems33 = set((Path(__file__).resolve().parents[2] / "benchmark/paper_scripts/lists/fd_fine_stems.txt").read_text().split())
    files = [str(FD / r) for r in rels]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        rows = pool.map(one_fd, files)
    assert {s for s, _ in rows} == stems33, "testfine list != fd_fine_stems.txt"
    with open(PROJ / "benchmark/results/fd_full_fade.csv", newline="") as f:
        nat = {r["stem"]: float(r["fade"]) for r in csv.DictReader(f)}
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "fade", "fade_native"])
        w.writerows((s, f"{v:.6f}", f"{nat[s]:.6f}") for s, v in rows)
    v = np.array([r[1] for r in rows])
    n = np.array([nat[s] for s, _ in rows])
    print(f"n={len(v)} 1024px: median {np.median(v):.3f} max {v.max():.3f} <=2.3961: {(v <= 2.396149).sum()} "
          f">3.3062: {(v > 3.3062).sum()} | native: median {np.median(n):.3f} max {n.max():.3f} "
          f"<=2.3961: {(n <= 2.396149).sum()} >3.3062: {(n > 3.3062).sum()}", flush=True)
