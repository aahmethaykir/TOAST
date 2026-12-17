"""FADE-stratified A/B/C eval on RTTS test split.
For a given stratum (list of image stems), evaluate each arm's detector on its OWN
preprocessing (consistent/diagonal) restricted to that stratum.
Usage: python abc_eval_strata.py <stratum_name> <stems_file>
Compares dense vs light fog (by FADE) to test: does dehazing help MORE when fog is denser?"""
import csv, sys
from pathlib import Path

PROJ = Path("/path/to/repo")
ABC = Path.home() / "dehaze_bench" / "abc"
RUNS = PROJ / "dehazing_app" / "runs" / "detect"
ARMS = ["A_raw", "B_uniform", "C_selective"]

name = sys.argv[1]
stems = [s.strip() for s in Path(sys.argv[2]).read_text().splitlines() if s.strip()]
print(f"[{name}] {len(stems)} stems", flush=True)

from ultralytics import YOLO
import yaml
OUTCSV = PROJ / f"benchmark/results/abc_rtts_strata_{name}.csv"
rows = []
for arm in ARMS:
    best = RUNS / f"abc_{arm}" / "weights" / "best.pt"
    if not best.exists():
        print("MISSING", best); continue
    imgdir = ABC / arm / "images" / "test"
    files = [str(imgdir / f"{s}.png") for s in stems if (imgdir / f"{s}.png").exists()]
    tmp = ABC / arm / f"_strata_{name}"
    tmp.mkdir(exist_ok=True)
    lp = tmp / "list.txt"; lp.write_text("\n".join(files) + "\n")
    yp = tmp / "data.yaml"
    yp.write_text(yaml.safe_dump({"path": str(ABC / arm), "train": str(lp), "val": str(lp),
                                  "nc": 8, "names": ["person","car","train","rider","bicycle","motorcycle","bus","truck"]}))
    r = YOLO(str(best)).val(data=str(yp), split="val", imgsz=1024, batch=4, conf=0.001, iou=0.7,
                            plots=False, verbose=False, project=str(tmp), name="run", exist_ok=True)
    rows.append({"stratum": name, "arm": arm, "n": len(files),
                 "map50": round(float(r.box.map50), 4), "map5095": round(float(r.box.map), 4)})
    print(f"  [{name}] {arm:14s} n={len(files):4d} mAP50={rows[-1]['map50']:.4f} mAP={rows[-1]['map5095']:.4f}", flush=True)

OUTCSV.parent.mkdir(parents=True, exist_ok=True)
with open(OUTCSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["stratum", "arm", "n", "map50", "map5095"]); w.writeheader()
    for r in rows: w.writerow(r)
print(f"\n=== {name} stratum (consistent pipeline) ===")
for r in rows:
    print(f"  {r['arm']:14s} mAP@0.5={r['map50']:.4f}")
print("saved:", OUTCSV, flush=True)
