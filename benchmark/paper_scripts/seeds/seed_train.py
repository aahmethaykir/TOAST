"""Multi-seed control. Retrain one of the paper's detectors with another seed and the
EXACT recipe of the seed-0 run: the seed-0 args.yaml is loaded and only seed / name / cache are changed. Resume-aware.
usage: python seed_train.py <seed-0 run name> <seed>      e.g.  abc_A_raw 1   |   yolo26m_clean_only-4 2
Writes <project>/<run>_s<seed>/DONE on completion."""
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

RUNS = Path("/path/to/repo/dehazing_app/runs/detect")
base, seed = sys.argv[1], int(sys.argv[2])
name = f"{base}_s{seed}"
out = RUNS / name
last = out / "weights" / "last.pt"
if (out / "DONE").exists():
    print("already done", name, flush=True)
    sys.exit(0)
if last.exists():
    print("RESUME", last, flush=True)
    YOLO(str(last)).train(resume=True)
else:
    a = yaml.safe_load((RUNS / base / "args.yaml").read_text())
    drop = {"task", "mode", "resume", "save_dir", "name", "project", "exist_ok", "model", "source"}
    kw = {k: v for k, v in a.items() if k not in drop and v is not None}
    kw.update(seed=seed, name=name, project=str(RUNS), exist_ok=True, cache=False, device=0, plots=False, save_period=-1)  # no per-epoch checkpoints (disk space)
    print("FRESH", name, "from", a["model"], "| recipe of", base, "| seed", seed, "| epochs", kw.get("epochs"), flush=True)
    YOLO(a["model"]).train(**kw)
(out / "DONE").write_text("done\n")
print("RUN DONE", name, flush=True)
