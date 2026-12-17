"""Train ONE A/B/C arm (YOLO26m, 80 epochs), resume-aware.
Writes /path/to/work/abc_<arm>.done on normal completion. Usage: python abc_train.py <A_raw|B_uniform|C_selective>"""
import sys
from pathlib import Path

PROJ = Path("/path/to/repo")
ABC = Path.home() / "dehaze_bench" / "abc"
RUNS = PROJ / "dehazing_app" / "runs" / "detect"

arm = sys.argv[1]
name = f"abc_{arm}"
last = RUNS / name / "weights" / "last.pt"
init = "yolo26m.pt"
for cand in [Path.home() / "dehaze_bench" / "yolo26m.pt", PROJ / "benchmark" / "yolo26m.pt", PROJ / "yolo26m.pt"]:
    if cand.exists():
        init = str(cand); break

from ultralytics import YOLO

if last.exists():
    print("RESUME from", last, flush=True)
    YOLO(str(last)).train(resume=True)
else:
    print("FRESH from", init, flush=True)
    YOLO(init).train(
        data=str(ABC / arm / "data.yaml"),
        epochs=80, imgsz=1024, batch=8, cache=False,
        device=0, workers=4, seed=0, patience=100,
        project=str(RUNS), name=name, exist_ok=True, plots=False, val=True,
    )

Path("/path/to/work").mkdir(parents=True, exist_ok=True)
(Path("/path/to/work") / f"abc_{arm}.done").write_text("done")
print("ARM DONE", arm, flush=True)
