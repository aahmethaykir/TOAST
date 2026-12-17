"""Evaluate the 3 trained A/B/C arms on a FULL 3x3 matrix:
each trained detector (A/B/C) x each test preprocessing (A=raw, B=uniform, C=selective).
Diagonal = preprocessing-consistent (best full pipeline).
Off-diagonal = disentangle training effect vs test-time preprocessing.
Test split is held-out (649 imgs); each arm's test images are preprocessed like its training."""
import csv
from pathlib import Path

PROJ = Path("/path/to/repo")
ABC = Path.home() / "dehaze_bench" / "abc"
RUNS = PROJ / "dehazing_app" / "runs" / "detect"
OUTCSV = PROJ / "benchmark" / "results" / "abc_rtts.csv"
ARMS = ["A_raw", "B_uniform", "C_selective"]

from ultralytics import YOLO

rows = []
m50 = {d: {} for d in ARMS}
m95 = {d: {} for d in ARMS}
for det in ARMS:
    best = RUNS / f"abc_{det}" / "weights" / "best.pt"
    if not best.exists():
        print("MISSING", best, flush=True); continue
    model = YOLO(str(best))
    for testpp in ARMS:
        r = model.val(data=str(ABC / testpp / "data.yaml"), split="test", imgsz=1024, batch=8,
                      conf=0.001, iou=0.7, plots=False, verbose=False,
                      project=str(RUNS / f"abc_{det}"), name=f"test_on_{testpp}", exist_ok=True)
        a, b = round(float(r.box.map50), 4), round(float(r.box.map), 4)
        m50[det][testpp] = a; m95[det][testpp] = b
        rows.append({"detector": det, "test_preproc": testpp, "consistent": det == testpp,
                     "map50": a, "map5095": b})
        print(f"  det={det:12s} test={testpp:12s} mAP50={a:.4f} mAP={b:.4f}", flush=True)

OUTCSV.parent.mkdir(parents=True, exist_ok=True)
with open(OUTCSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["detector", "test_preproc", "consistent", "map50", "map5095"])
    w.writeheader()
    for r in rows:
        w.writerow(r)

def tbl(M, title):
    print(f"\n=== {title} (rows=detector, cols=test preprocessing) ===")
    print(f"{'detector\\test':14s}" + "".join(f"{t:>12s}" for t in ARMS))
    for d in ARMS:
        line = f"{d:14s}"
        for t in ARMS:
            v = M[d].get(t)
            cell = "   --   " if v is None else (f"*{v:.4f}*" if d == t else f" {v:.4f} ")
            line += f"{cell:>12s}"
        print(line)

tbl(m50, "mAP@0.5")
tbl(m95, "mAP@0.5:0.95")
print("\n(* = preprocessing-consistent: train-pp == test-pp = the deployable pipeline)")
print("\nDiagonal (each arm's own pipeline):")
for d in ARMS:
    if d in m50 and d in m50[d]:
        print(f"  {d:14s} mAP@0.5={m50[d][d]:.4f}  mAP@0.5:0.95={m95[d][d]:.4f}")
print("saved:", OUTCSV, flush=True)
