"""RF-DETR-Medium (RTTS-trained) on the paper's 649 RTTS test frames, scored with the paper's own evaluator path
(Ultralytics match_predictions + perimage_common.map50).
A YOLO26-m in-domain seed-0 run through the same scoring code checks the path against the paper's 78.44.

    python rfdetr_rtts_eval.py            (WSL, dehaze_bench venv)
Output: benchmark/results/rfdetr_rtts.json, per-image stats in benchmark/results/perimage/rfdetr/."""
import gzip, json, pickle, sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJ = Path("/path/to/repo")
sys.path.insert(0, str(PROJ / "benchmark/paper_scripts/analysis"))
from perimage_common import map50  # noqa: E402

ABC = Path.home() / "dehaze_bench/abc"
INPUTS = {"raw": ABC / "A_raw/images/test", "selective": ABC / "C_selective/images/test",
          "dcp_gamma": ABC / "B_uniform/images/test"}
LBL = ABC / "A_raw/labels/test"
CKPT = PROJ / "dehazing_app/runs/detect/rfdetr_medium_rtts/checkpoint_best_ema.pth"  # train_rfdetr_rtts.py
YOLO_W = PROJ / "dehazing_app/runs/detect/abc_A_raw/weights/best.pt"
OUT = PROJ / "benchmark/results/rfdetr_rtts.json"
PERI = PROJ / "benchmark/results/perimage/rfdetr"
IOUV = torch.linspace(0.5, 0.95, 10)


class _M:  # minimal object for DetectionValidator.match_predictions (needs .iouv)
    iouv = IOUV


def match(pc, tc, iou):
    from ultralytics.models.yolo.detect import DetectionValidator
    return DetectionValidator.match_predictions(_M(), pc, tc, iou).cpu().numpy()


def gt(stem, W, H):
    p = LBL / f"{stem}.txt"
    b, c = [], []
    if p.exists():
        for ln in p.read_text().splitlines():
            q = ln.split()
            if len(q) >= 5:
                k, cx, cy, w, h = int(q[0]), *map(float, q[1:5])
                b.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]); c.append(k)
    return torch.tensor(b, dtype=torch.float32).reshape(-1, 4), torch.tensor(c, dtype=torch.float32)


def stat(pb, ps, pc, gb, gc):
    from ultralytics.utils.metrics import box_iou
    pb = torch.as_tensor(pb, dtype=torch.float32).reshape(-1, 4)
    pc = torch.as_tensor(pc, dtype=torch.float32).reshape(-1)
    if len(gc) == 0 or len(pc) == 0:
        tp = np.zeros((len(pc), 10), bool)
    else:
        tp = match(pc, gc, box_iou(gb, pb))
    return {"tp": tp, "conf": np.asarray(ps, np.float32).reshape(-1), "pred_cls": pc.numpy(), "target_cls": gc.numpy()}


def run(name, files, predict):
    per = {}
    for f in files:
        bgr = cv2.imread(str(f))
        H, W = bgr.shape[:2]
        gb, gc = gt(f.stem, W, H)
        per[f.stem] = stat(*predict(bgr), gb, gc)
    m = 100 * map50(list(per.values()))
    print(f"[{name}] n={len(per)} mAP50 {m:.2f}", flush=True)
    PERI.mkdir(parents=True, exist_ok=True)
    with gzip.open(PERI / f"{name}.pkl.gz", "wb") as fh:
        pickle.dump(per, fh)
    return per, m


def boot(a, b, n=2000, seed=0):
    keys = sorted(a)
    A = [a[k] for k in keys]; B = [b[k] for k in keys]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(keys), len(keys))
        d.append(100 * (map50([B[j] for j in i]) - map50([A[j] for j in i])))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    files = sorted(INPUTS["raw"].iterdir())
    assert len(files) == 649, len(files)
    res = {}

    # 1) path check: YOLO26-m in-domain seed 0 through the same scoring code (paper val 78.44)
    from ultralytics import YOLO
    y = YOLO(str(YOLO_W))

    def ypred(bgr):
        r = y.predict(bgr, imgsz=1024, conf=0.001, iou=0.7, max_det=300, verbose=False)[0].boxes
        return r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy()
    _, m = run("yolo26m_indomain_s0_raw", files, ypred)
    res["check_yolo26m_raw"] = m
    if abs(m - 78.44) > 0.5:
        print(f"PATH CHECK FAILED: {m:.2f} vs 78.44", flush=True)
        OUT.write_text(json.dumps(res, indent=1)); sys.exit(1)
    del y; torch.cuda.empty_cache()

    # 2) RF-DETR-Medium, 736 (primary) and 992 (secondary)
    from rfdetr import RFDETRMedium
    for res_px in (736, 992):
        rf = RFDETRMedium(num_classes=8, resolution=res_px, pretrain_weights=str(CKPT))

        def rpred(bgr):
            d = rf.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), threshold=0.001)
            if d.xyxy is None or len(d.xyxy) == 0:
                return np.zeros((0, 4)), np.zeros(0), np.zeros(0)
            return np.asarray(d.xyxy, float), np.asarray(d.confidence, float), np.asarray(d.class_id, float)
        per = {}
        for tag, d in INPUTS.items():
            fl = [d / f.name for f in files]
            assert all(p.exists() for p in fl), tag
            per[tag], res[f"rfdetr_{res_px}_{tag}"] = run(f"rfdetr_{res_px}_{tag}", fl, rpred)
        for tag in ("selective", "dcp_gamma"):
            res[f"rfdetr_{res_px}_delta_{tag}"] = res[f"rfdetr_{res_px}_{tag}"] - res[f"rfdetr_{res_px}_raw"]
            res[f"rfdetr_{res_px}_ci_{tag}"] = boot(per["raw"], per[tag])
            print(f"  delta {tag}: {res[f'rfdetr_{res_px}_delta_{tag}']:+.2f} CI {res[f'rfdetr_{res_px}_ci_{tag}']}",
                  flush=True)
        del rf; torch.cuda.empty_cache()
    OUT.write_text(json.dumps(res, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
