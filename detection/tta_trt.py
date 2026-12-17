"""TensorRT FP16 timing and accuracy of the TTA rows of the paper on Foggy Cityscapes beta=0.02 val:
RF-DETR-M + TTA (8 passes) and the M+L ensemble + TTA (16 passes). Same passes and fusion as tta_eval.py: long sides
1792/2048/2304/2560 x {orig, h-flip}, WBF with the consensus score (FUSE=pmax, IoU 0.55), cap 300 per image.
Engines: fixed-shape FP16 builds of the library's ONNX export (fps_bench_fast.export / build_engine), one per shape and
model. Timing as fps_bench_fast: 100 frames, batch 1, 5 warm-up frames, image decoding excluded, everything else
included (upload, resize, normalise, engines, top-300 decode, un-flip, fusion). 'passes' = the same without fusion.
Stages (WSL venv, idle GPU):
  python tta_trt.py export <M|L> <ckpt> <out>   ONNX per shape
  python tta_trt.py build  <M|L> <out>          FP16 engines
  python tta_trt.py dets   <out>                per-pass detections on all 500 frames -> <out>/fcs/{M,L}n<side>[f].json
  python tta_trt.py time   <out>                ms per frame -> <out>/tta_trt_time.json
Accuracy: FUSE=pmax MAXDET=300 python tta_eval.py score <out> fcs <combo>"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import cs_fog_eval as E  # noqa: E402
import fps_bench_fast as F  # noqa: E402

os.environ.setdefault("FUSE", "pmax")
import tta_eval as T  # noqa: E402

SIDES = (1792, 2048, 2304, 2560)
SHAPES = {f"n{L}": E.native_shape(2048, 1024, L) for L in SIDES}  # Foggy Cityscapes frames are 2048x1024
CAP = 300


def export(tag, ckpt, out):
    from rfdetr import RFDETRLarge, RFDETRMedium
    Model = RFDETRLarge if tag == "L" else RFDETRMedium
    F.SHAPES = SHAPES
    F.load = lambda c: Model(num_classes=len(E.NAMES), pretrain_weights=c)
    F.export(ckpt, out / tag)


def build(tag, out):
    paths = json.loads((out / tag / "onnx_paths.json").read_text())
    for k in SHAPES:
        e = out / tag / f"{k}_fp16.engine"
        if not e.exists():
            t = time.time()
            F.build_engine(paths[k], e)
            print("built", tag, k, f"{time.time() - t:.0f}s", flush=True)


class Engines:
    """All TTA engines of one model; runs every pass on one uploaded frame."""

    def __init__(self, tag, out):
        self.tag = tag
        self.dets = {k: F.TRTDetector(out / tag / f"{k}_fp16.engine", tuple(s)) for k, s in SHAPES.items()}

    def passes(self, x, w, h):
        """x: 1x3xHxW float GPU tensor in [0,1]. Yields (pass name, xyxy, scores, classes) in original pixels."""
        for k, d in self.dets.items():
            xr = TF.resize(x, list(d.shape)) if tuple(x.shape[-2:]) != d.shape else x
            xr = (xr - d.mean) / d.std
            for flip in (False, True):
                xi = (torch.flip(xr, dims=[3]) if flip else xr).contiguous()
                d.ctx.set_tensor_address(d.inp, xi.data_ptr())
                d.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
                xyxy, s, c = F.decode(d.out[d.logit_name][0], d.out[d.box_name][0], w, h, CAP)
                if flip:
                    xyxy = np.stack([w - xyxy[:, 2], xyxy[:, 1], w - xyxy[:, 0], xyxy[:, 3]], 1)
                yield f"{self.tag}{k}{'f' if flip else ''}", xyxy, s, c


def upload(im):
    return torch.from_numpy(np.asarray(im)).cuda().permute(2, 0, 1)[None].float().div_(255)


def to_rows(img_id, xyxy, s, c, n2c, pid=None):
    rows = []
    for bb, sc, cl in zip(xyxy, s, c):
        cl = int(cl)
        if 0 <= cl < len(E.NAMES) and E.NAMES[cl] in n2c:
            r = [img_id, n2c[E.NAMES[cl]], float(sc), *map(float, bb)]
            rows.append(r if pid is None else r + [pid])
    return rows


def fuse_one(rows, n_passes):
    """WBF of one image's pass detections (rows: img, cat, score, x1, y1, x2, y2, pass id), as tta_eval.fuse."""
    by = {}
    for r in rows:
        by.setdefault(r[1], []).append(r[2:])
    out = []
    for cat, rr in by.items():
        a = np.array(rr)
        B, S = T.wbf(a[:, 1:5], a[:, 0], n_passes, pids=a[:, 5])
        out += [(cat, float(sc), *map(float, b)) for b, sc in zip(B, S)]
    return sorted(out, key=lambda r: -r[1])[:CAP]


def dets(out):
    g, imgs, n2c = T.SETS["fcs"]()
    d = out / "fcs"
    d.mkdir(parents=True, exist_ok=True)
    for tag in ("M", "L"):
        names = [f"{tag}{k}{f}" for k in SHAPES for f in ("", "f")]
        if all((d / f"{n}.json").exists() for n in names):
            continue
        eng = Engines(tag, out)
        acc = {n: [] for n in names}
        for img_id, path in imgs:
            im = Image.open(path).convert("RGB")
            w, h = im.size
            for name, xyxy, s, c in eng.passes(upload(im), w, h):
                acc[name] += to_rows(img_id, xyxy, s, c, n2c)
        for n, rows in acc.items():
            (d / f"{n}.json").write_text(json.dumps(rows))
        print(tag, "dets written", {n: len(r) for n, r in acc.items()}, flush=True)
        del eng
        torch.cuda.empty_cache()


def time_all(out, n=100, warm=5):
    g, imgs, n2c = T.SETS["fcs"]()
    ims = [Image.open(p).convert("RGB") for _, p in imgs[:n]]
    M, L = Engines("M", out), Engines("L", out)

    def frame(models, fuse, im):
        w, h = im.size
        x = upload(im)
        rows = []
        pid = 0
        for m in models:
            for name, xyxy, s, c in m.passes(x, w, h):
                rows += to_rows(0, xyxy, s, c, n2c, pid=pid)
                pid += 1
        return fuse_one(rows, pid) if fuse else rows

    def ms(models, fuse):
        for im in ims[:warm]:
            frame(models, fuse, im)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for im in ims:
            frame(models, fuse, im)
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / len(ims) * 1000

    res = {"gpu": torch.cuda.get_device_name(0), "frames": n, "note": __doc__.split("Stages:")[0].strip()}
    res["M_tta8_ms"] = ms([M], True)
    res["M_tta8_passes_ms"] = ms([M], False)
    res["ML_tta16_ms"] = ms([M, L], True)
    res["ML_tta16_passes_ms"] = ms([M, L], False)
    for k in list(res):
        if k.endswith("_ms"):
            res[k.replace("_ms", "_fps")] = 1000 / res[k]
    (out / "tta_trt_time.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if k != "note"}), flush=True)


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "export":
        export(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif st == "build":
        build(sys.argv[2], Path(sys.argv[3]))
    elif st == "dets":
        dets(Path(sys.argv[2]))
    elif st == "time":
        time_all(Path(sys.argv[2]))
