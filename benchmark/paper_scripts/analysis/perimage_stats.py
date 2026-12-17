"""Per-image detection statistics for the real-fog experiments.
Runs the ultralytics val() call of the real-fog experiments (imgsz 1024, conf 1e-3, IoU 0.7) on every
image of one variant, and captures what val() itself feeds DetMetrics per image (tp[N,10], conf,
pred_cls, target_cls). Any gate/bootstrap composition can then be evaluated offline with exactly the
metric val() uses. If gated_eval_combined.csv is present, the full-set mAP50 is checked against it."""
import csv, gzip, pickle, sys
from pathlib import Path
import numpy as np, yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import ap_per_class

PROJ = Path("/path/to/repo"); H = Path.home() / "dehaze_bench"
OUT = PROJ / "benchmark/results/perimage"; OUT.mkdir(parents=True, exist_ok=True)
NAMES = ["person", "car", "train", "rider", "bicycle", "motorcycle", "bus", "truck"]
ENGINES = {"clean": PROJ / "dehazing_app/runs/detect/yolo26m_clean_only-4/weights/best.engine",
           "no_dcp": PROJ / "dehazing_app/runs/detect/yolo26m_mixed_no_dcp/weights/best.engine",
           "mixed": PROJ / "dehazing_app/runs/detect/yolo26m_mixed_v2/weights/best.engine"}
FINE = set(s.strip() for s in (Path(__file__).resolve().parents[1] / "lists" / "fd_fine_stems.txt").read_text().splitlines() if s.strip())
DS_ALL = {"rtts": dict(root=H / "rtts_strata", keep=None), "fd33": dict(root=H / "fd_full", keep=FINE),
          "acdc": dict(root=H / "acdc_strata", keep=None)}
DS = {k: DS_ALL[k] for k in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["rtts", "fd33"])}
VARIANTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["raw", "sel_combined", "dcp_gamma", "sel_trans"]
REF_CSV = PROJ / "benchmark/results/gated_eval_combined.csv"
REF = {(r["dataset"], r["config"], r["engine"]): float(r["map50"])
       for r in csv.DictReader(open(REF_CSV))} if REF_CSV.exists() else {}
REFCFG = {"raw": "always_raw", "sel_combined": "always_sel", "dcp_gamma": "always_dcpg"}

STORE = []
class PerImageValidator(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        orig = self.metrics.update_stats
        def spy(stat):
            STORE.append({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in stat.items()})
            return orig(stat)
        self.metrics.update_stats = spy

def map50(stats):
    tp = np.concatenate([s["tp"][:, :1] for s in stats]); conf = np.concatenate([s["conf"] for s in stats])
    pc = np.concatenate([s["pred_cls"] for s in stats]); tc = np.concatenate([s["target_cls"] for s in stats])
    return float(ap_per_class(tp, conf, pc, tc, plot=False)[5][:, 0].mean())

models = {k: YOLO(str(p), task="detect") for k, p in ENGINES.items()}
for ds, cfg in DS.items():
    root = cfg["root"]
    stems = [p.stem for p in sorted((root / "raw" / "images").glob("*.png")) if cfg["keep"] is None or p.stem in cfg["keep"]]
    for v in VARIANTS:
        tmp = root / f"_perimage_{v}"; tmp.mkdir(exist_ok=True)
        lp = tmp / "list.txt"; lp.write_text("\n".join(str(root / v / "images" / f"{s}.png") for s in stems) + "\n")
        yp = tmp / "data.yaml"; yp.write_text(yaml.safe_dump({"path": str(root), "train": str(lp), "val": str(lp), "nc": 8, "names": NAMES}))
        for e, m in models.items():
            STORE.clear()
            r = m.val(validator=PerImageValidator, data=str(yp), imgsz=1024, batch=16, conf=0.001, iou=0.7,
                      plots=False, verbose=False, project=str(tmp), name=e, exist_ok=True)
            per = {Path(s["im_name"]).stem: s for s in STORE}
            mine, theirs = map50(list(per.values())), float(r.box.map50)
            ref = REF.get((ds, REFCFG.get(v, "-"), e))
            with gzip.open(OUT / f"{ds}__{v}__{e}.pkl.gz", "wb") as f: pickle.dump(per, f)
            print(f"[{ds}] {v:12s} {e:7s} n={len(per)} val={theirs:.4f} offline={mine:.4f}"
                  + (f" paper_csv={ref:.4f}" if ref is not None else "") + ("  OK" if abs(mine - theirs) < 1e-4 else "  MISMATCH"), flush=True)
print("PERIMAGE_DONE", flush=True)
