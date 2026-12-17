"""Faster inference settings for the RF-DETR rows of the paper (the single pass runs at 3.9 FPS in plain FP32
PyTorch at the native 2048x1024 input).

On the native RF-DETR-M checkpoint (RF-DETR-L has the same network, so the same speed), GPU otherwise idle:
  fp32  PyTorch predict(), FP32 (paper: 253.3 ms native, 60.9 ms at 576)
  fp16  PyTorch predict() under torch.autocast(float16) (optimize_for_inference only accepts square inputs)
  trt   TensorRT FP16 engine built from the library's ONNX export at a fixed shape; timed end to end like
        predict(): PIL image -> GPU tensor -> resize -> normalise -> engine -> top-300 decode (image loading excluded)
Speed: 100 Foggy Cityscapes beta=0.02 val frames (2048x1024), batch 1, 5 warm-up frames, ms per frame.
Accuracy (VOC AP50, the paper's evaluator in cs_fog_eval.py): Foggy Cityscapes beta=0.02 val (paper FP32 56.30) and
ACDC fog val (paper FP32 72.32), each mode at the native shape.

Stages:  python fps_bench_fast.py export <ckpt> <out_dir> [sq576,...]   (ONNX export; CPU ok, CUDA_VISIBLE_DEVICES=)
         python fps_bench_fast.py check  <ckpt> <out_dir>   (CPU: onnxruntime 576 vs predict(), checks the decode)
         python fps_bench_fast.py all    <ckpt> <out_dir>   (engines + timing + accuracy; needs the idle GPU)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import cs_fog_eval as E  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
PER = {}
SHAPES = {"n2048_fcs": (1024, 2048), "n2048_acdc": (1152, 2048), "sq576": (576, 576)}


def load(ckpt):
    from rfdetr import RFDETRMedium
    kw = {} if torch.cuda.is_available() else {"device": "cpu"}
    return RFDETRMedium(num_classes=len(E.NAMES), pretrain_weights=ckpt, **kw)


def export(ckpt, out, keys=None):
    """ONNX export per input shape; keeps the paths of earlier exports (keys = subset of SHAPES)."""
    m = load(ckpt)
    pj = out / "onnx_paths.json"
    paths = json.loads(pj.read_text()) if pj.exists() else {}
    for k, shp in SHAPES.items():
        if (keys and k not in keys) or k in paths:
            continue
        d = out / f"onnx_{k}"
        # The DINOv2 position embeddings are resized with antialiased bicubic interpolation, which ONNX cannot
        # express. They depend only on the (fixed) input shape, so the resize runs eagerly outside the trace and its
        # exact PyTorch result enters the graph as a constant.
        orig = torch.nn.functional.interpolate

        def interp(input, *a, **kw):
            if not kw.get("antialias"):
                return orig(input, *a, **kw)
            state = torch._C._get_tracing_state()
            torch._C._set_tracing_state(None)
            try:
                return orig(input, *a, **kw).detach()
            finally:
                torch._C._set_tracing_state(state)

        torch.nn.functional.interpolate = interp
        try:
            p = m.export(output_dir=str(d), shape=shp, format="onnx", verbose=False)
        finally:
            torch.nn.functional.interpolate = orig
        paths[k] = str(p)
        import onnx
        g = onnx.load(str(p)).graph
        io = {"inputs": [(i.name, [x.dim_value for x in i.type.tensor_type.shape.dim]) for i in g.input],
              "outputs": [(o.name, [x.dim_value for x in o.type.tensor_type.shape.dim]) for o in g.output]}
        print(k, shp, p, io, flush=True)
        paths[k + "_io"] = io
    (out / "onnx_paths.json").write_text(json.dumps(paths, indent=1))
    return paths


def build_engine(onnx_path, engine_path):
    import tensorrt as trt
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    net = b.create_network(0)
    parser = trt.OnnxParser(net, log)
    assert parser.parse(Path(onnx_path).read_bytes()), [parser.get_error(i) for i in range(parser.num_errors)]
    cfg = b.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    ser = b.build_serialized_network(net, cfg)
    assert ser is not None, "engine build failed"
    Path(engine_path).write_bytes(bytes(ser))


class TRTDetector:
    """Runs a fixed-shape RF-DETR TensorRT engine; output names are read from the engine."""

    def __init__(self, engine_path, shape):
        import tensorrt as trt
        self.trt = trt
        self.rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = self.rt.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.ctx = self.eng.create_execution_context()
        self.shape = shape
        self.out = {}
        for i in range(self.eng.num_io_tensors):
            n = self.eng.get_tensor_name(i)
            shp = tuple(self.eng.get_tensor_shape(n))
            if self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.inp = n
            else:
                dt = torch.float16 if self.eng.get_tensor_dtype(n) == trt.DataType.HALF else torch.float32
                self.out[n] = torch.empty(shp, dtype=dt, device="cuda")
                self.ctx.set_tensor_address(n, self.out[n].data_ptr())
        # boxes = the output whose last dim is 4; logits = the other one
        self.box_name = [n for n, t in self.out.items() if t.shape[-1] == 4][0]
        self.logit_name = [n for n in self.out if n != self.box_name][0]
        self.mean, self.std = MEAN.cuda(), STD.cuda()

    def __call__(self, im, topk=300):
        w, h = im.size
        x = torch.from_numpy(np.asarray(im)).cuda().permute(2, 0, 1)[None].float().div_(255)
        if (h, w) != self.shape:
            x = TF.resize(x, list(self.shape))  # same call as RF-DETR predict()
        x = ((x - self.mean) / self.std).contiguous()
        self.ctx.set_tensor_address(self.inp, x.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return decode(self.out[self.logit_name][0], self.out[self.box_name][0], w, h, topk)


def decode(logits, boxes, w, h, topk=300):
    """RF-DETR post-processing: top-k over sigmoid(query x class), cxcywh (0-1) -> xyxy pixels."""
    prob = logits.float().sigmoid()
    nq, nc = prob.shape
    s, idx = prob.flatten().topk(min(topk, prob.numel()))
    q, c = idx // nc, idx % nc
    cx, cy, bw, bh = boxes.float()[q].unbind(-1)
    xyxy = torch.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], -1)
    return xyxy.cpu().numpy(), s.cpu().numpy(), c.cpu().numpy()


def check_onnx(ckpt, out, n=2):
    """CPU check of the export + decode path: onnxruntime vs predict() at the same shape on the same images."""
    import onnxruntime as ort
    paths = json.loads((out / "onnx_paths.json").read_text())
    m = load(ckpt)
    _, fimgs, _ = E.fcs_gt()
    for key in ("sq576", "n2048_fcs"):
        shp = list(SHAPES[key])
        sess = ort.InferenceSession(paths[key], providers=["CPUExecutionProvider"])
        names = [o.name for o in sess.get_outputs()]
        for _, p in fimgs[:n]:
            im = Image.open(p).convert("RGB")
            w, h = im.size
            x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)[None].float().div(255)
            x = ((TF.resize(x, shp) - MEAN) / STD).numpy()
            outs = dict(zip(names, sess.run(None, {sess.get_inputs()[0].name: x})))
            bn = [k for k, v in outs.items() if v.shape[-1] == 4][0]
            ln = [k for k in outs if k != bn][0]
            xyxy, s, c = decode(torch.from_numpy(outs[ln][0]), torch.from_numpy(outs[bn][0]), w, h)
            d = m.predict(im, threshold=0.001, shape=tuple(shp))
            o = np.argsort(-np.asarray(d.confidence))[:20]
            print(key, p.name[:30], "onnx top", np.round(s[:4], 3), "predict", np.round(np.asarray(d.confidence)[o][:4], 3),
                  "| top-20 classes equal:", (c[:20] == np.asarray(d.class_id)[o]).mean(),
                  "| max box diff px:", round(float(np.abs(xyxy[:20] - np.asarray(d.xyxy)[o]).max()), 3), flush=True)


def ms_per_frame(fn, ims, warm=5):
    for im in ims[:warm]:
        fn(im)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for im in ims:
        fn(im)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / len(ims) * 1000


def ap50(det_fn, gt, imgs, n2c):
    dets = []
    for img_id, path in imgs:
        im = Image.open(path).convert("RGB")
        xyxy, sc, cl = det_fn(im)
        for bb, s, c in zip(xyxy, sc, cl):
            c = int(c)
            if 0 <= c < len(E.NAMES) and E.NAMES[c] in n2c:
                dets.append(dict(image_id=img_id, category_id=n2c[E.NAMES[c]], score=float(s),
                                 bbox=[float(bb[0]), float(bb[1]), float(bb[2] - bb[0]), float(bb[3] - bb[1])]))
    v, per = E.voc_ap50(gt, dets)
    PER[len(PER)] = per  # per-class AP50 of each call, in call order (fp16 fcs, fp16 acdc, trt fcs, trt acdc)
    return v


class AMP:
    """predict() with FP16 autocast."""

    def __init__(self, m):
        self.m = m

    def predict(self, *a, **k):
        with torch.autocast("cuda", dtype=torch.float16):
            return self.m.predict(*a, **k)


def torch_fn(m, shape_of):
    def f(im):
        d = m.predict(im, threshold=0.001, shape=shape_of(im))
        if d.xyxy is None:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0)
        return np.asarray(d.xyxy, float), np.asarray(d.confidence, float), np.asarray(d.class_id)
    return f


def main():
    stage, ckpt, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    if stage == "export":
        export(ckpt, out, sys.argv[4].split(",") if len(sys.argv) > 4 else None)
        return
    if stage == "check":
        check_onnx(ckpt, out)
        return
    paths = export(ckpt, out)  # exports only the shapes that are still missing
    res = {"gpu": torch.cuda.get_device_name(0), "note": __doc__.split("Stages:")[0].strip()}
    nat = lambda im: E.native_shape(*im.size, 2048)  # noqa: E731
    fgt, fimgs, fn2c = E.fcs_gt()
    agt, aimgs, an2c = E.acdc_gt()
    ims = [Image.open(p).convert("RGB") for _, p in fimgs[:100]]

    # FP32 (sanity, reproduces the paper) and FP16 PyTorch
    m = load(ckpt)
    res["fp32_ms"] = {"sq576": ms_per_frame(lambda im: m.predict(im, threshold=0.001, shape=(576, 576)), ims),
                      "native": ms_per_frame(lambda im: m.predict(im, threshold=0.001, shape=nat(im)), ims)}
    print("fp32", res["fp32_ms"], flush=True)
    m16 = AMP(m)
    res["fp16_ms"] = {"sq576": ms_per_frame(lambda im: m16.predict(im, threshold=0.001, shape=(576, 576)), ims),
                      "native": ms_per_frame(lambda im: m16.predict(im, threshold=0.001, shape=nat(im)), ims)}
    res["fp16_ms"]["tta8_sum"] = 2 * sum(
        ms_per_frame(lambda im, L=L: m16.predict(im, threshold=0.001, shape=E.native_shape(*im.size, L)), ims[:30])
        for L in (1792, 2048, 2304, 2560))
    print("fp16", res["fp16_ms"], flush=True)
    f16 = torch_fn(m16, nat)
    res["fp16_ap50"] = {"fcs": ap50(f16, fgt, fimgs, fn2c), "acdc": ap50(f16, agt, aimgs, an2c)}
    print("fp16 ap50", res["fp16_ap50"], flush=True)
    del m, m16
    torch.cuda.empty_cache()

    # TensorRT FP16
    eng = {}
    for k, shp in SHAPES.items():
        e = out / f"rfdetr_m_{k}_fp16.engine"
        if not e.exists():
            t = time.time()
            build_engine(paths[k], e)
            print("built", e.name, f"{time.time() - t:.0f}s", flush=True)
        eng[k] = TRTDetector(e, tuple(shp))
    res["trt_fp16_ms"] = {"sq576": ms_per_frame(eng["sq576"], ims), "native": ms_per_frame(eng["n2048_fcs"], ims)}
    print("trt", res["trt_fp16_ms"], flush=True)
    res["trt_fp16_ap50"] = {"fcs": ap50(eng["n2048_fcs"], fgt, fimgs, fn2c),
                            "acdc": ap50(eng["n2048_acdc"], agt, aimgs, an2c)}
    print("trt ap50", res["trt_fp16_ap50"], flush=True)
    for grp in ("fp32_ms", "fp16_ms", "trt_fp16_ms"):
        res[grp.replace("_ms", "_fps")] = {k: 1000.0 / v for k, v in res[grp].items()}
    res["per_class_ap50"] = {k: v for k, v in zip(["fp16_fcs", "fp16_acdc", "trt_fcs", "trt_acdc"], PER.values())}
    (out / "fps_fast.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
