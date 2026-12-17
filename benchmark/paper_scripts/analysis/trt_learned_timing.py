"""TensorRT FP16 latency of the learned dehazers (same runtime as the DCP pipeline).

Same frames and resolution as retime_matched.py: 10 warm-up + 100 timed Foggy Cityscapes beta = 0.02 frames, resized
to 1024x512. For AOD-Net, DEA-Net and DehazeFormer-T, the network inside the paper's wrapper (strict checkpoint loading) is
exported to ONNX (static 1x3x512x1024) and built as a TensorRT FP16 engine. One session, median and p95:
  net_*  : GPU network time only (CUDA events): PyTorch FP32, PyTorch FP16 autocast, TensorRT FP16;
  call_* : end-to-end call as in Table speed (uint8 BGR in -> uint8 BGR out, host<->device copies included):
           the paper's PyTorch FP32 wrapper, and the same wrapper with the network replaced by the engine.
Validity: PSNR of the TensorRT output against the PyTorch FP32 output on the 100 timed frames (expected > 35 dB).
Writes benchmark/results/trt_learned_timing.csv. Engines and ONNX files go to /path/to/work/trt_learned/."""
import csv, sys, time
from pathlib import Path

import cv2, numpy as np, torch
import tensorrt as trt

PROJ = Path("/path/to/repo")
sys.path.insert(0, str(PROJ / "benchmark"))
from methods import aod_net, dea_net, dehazeformer  # noqa: E402
from methods.base import bgr_uint8_to_tensor, tensor_to_bgr_uint8  # noqa: E402

FOG = PROJ / "Foggy_CityScapes_Dataset/leftImg8bit_foggy/val"
MIXED = PROJ / "Foggy_CityScapes_Dataset/mixed_domain_v2/images/val"
keys = sorted(p.name[:-len("_clean.png")] for p in MIXED.glob("*_clean.png"))[:110]
frames = [cv2.resize(cv2.imread(str(FOG / k.split("_")[0] / f"{k}_leftImg8bit_foggy_beta_0.02.png")), (1024, 512),
                     interpolation=cv2.INTER_AREA) for k in keys]
OUTD = Path("/path/to/work/trt_learned"); OUTD.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda"); LOG = trt.Logger(trt.Logger.WARNING)
WARM = 10


def module_of(fn, depth=0):
    """The nn.Module captured by a wrapper; looks through decorators (@torch.inference_mode wraps the function)."""
    f = fn
    while hasattr(f, "__wrapped__"):
        f = f.__wrapped__
    for c in (f.__closure__ or ()):
        v = c.cell_contents
        if isinstance(v, torch.nn.Module):
            return v
        if callable(v) and depth < 3 and getattr(v, "__closure__", None):
            try:
                return module_of(v, depth + 1)
            except LookupError:
                pass
    raise LookupError(f"no nn.Module in the closure of {fn}")


SPEC = {  # name: (paper wrapper, pre, post)  -- pre/post copied from the wrappers
    "AOD-Net": (aod_net.build("cuda"), lambda t: t, lambda o: o.clamp(0.0, 1.0)),
    "DEA-Net": (dea_net.build("cuda"), lambda t: t, lambda o: o.clamp(0.0, 1.0)),
    "DehazeFormer-T": (dehazeformer.build("cuda", "t"), lambda t: t * 2.0 - 1.0,
                       lambda o: o.clamp(-1.0, 1.0) * 0.5 + 0.5),
}


def build_engine(name, model, x):
    onnx_p, plan_p = OUTD / f"{name}.onnx", OUTD / f"{name}_fp16.plan"
    if not plan_p.exists():
        try:
            torch.onnx.export(model, (x,), str(onnx_p), opset_version=17, input_names=["x"], output_names=["y"],
                              dynamo=False)
        except TypeError:
            torch.onnx.export(model, (x,), str(onnx_p), opset_version=17, input_names=["x"], output_names=["y"])
        builder = trt.Builder(LOG)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, LOG)
        if not parser.parse_from_file(str(onnx_p)):
            raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        cfg = builder.create_builder_config()
        cfg.set_flag(trt.BuilderFlag.FP16)
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
        plan = builder.build_serialized_network(network, cfg)
        if plan is None:
            raise RuntimeError("TensorRT build failed")
        plan_p.write_bytes(bytes(plan))
    engine = trt.Runtime(LOG).deserialize_cuda_engine(plan_p.read_bytes())
    return engine, engine.create_execution_context()


def make_trt_call(engine, ctx):
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    iname = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
    oname = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
    y = torch.empty(tuple(ctx.get_tensor_shape(oname)), device=DEV, dtype=torch.float32)

    def run(x):
        x = x.contiguous()
        ctx.set_tensor_address(iname, x.data_ptr()); ctx.set_tensor_address(oname, y.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return y
    return run


def gpu_ms(f, xs):
    for x in xs[:WARM]:
        f(x)
    torch.cuda.synchronize(); ts = []
    for x in xs[WARM:]:
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); f(x); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return float(np.median(ts)), float(np.percentile(ts, 95))


def call_ms(f, imgs):
    for im in imgs[:WARM]:
        f(im)
    torch.cuda.synchronize(); ts = []
    for im in imgs[WARM:]:
        t0 = time.perf_counter(); f(im); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


rows = []
with torch.inference_mode():
    for name, (wrapper, pre, post) in SPEC.items():
        model = module_of(wrapper)
        xs = [pre(bgr_uint8_to_tensor(f, DEV)).contiguous() for f in frames]
        row = dict(method=name, input="1x3x512x1024")
        row["net_fp32_ms"], row["net_fp32_p95"] = gpu_ms(lambda x: model(x), xs)
        with torch.autocast("cuda", dtype=torch.float16):
            row["net_fp16_autocast_ms"], row["net_fp16_autocast_p95"] = gpu_ms(lambda x: model(x), xs)
        row["call_fp32_ms"], row["call_fp32_p95"] = call_ms(wrapper, frames)
        try:
            engine, ctx = build_engine(name, model, xs[0])
            run = make_trt_call(engine, ctx)
            row["net_trt_fp16_ms"], row["net_trt_fp16_p95"] = gpu_ms(run, xs)

            def trt_call(img, run=run, pre=pre, post=post):
                return tensor_to_bgr_uint8(post(run(pre(bgr_uint8_to_tensor(img, DEV)))))
            row["call_trt_fp16_ms"], row["call_trt_fp16_p95"] = call_ms(trt_call, frames)
            ps = [psnr(trt_call(f), wrapper(f)) for f in frames[WARM:]]
            row["psnr_trt_vs_fp32_db"] = float(np.mean(ps)); row["status"] = "ok"
        except Exception as ex:  # a failed export is kept in the CSV
            row["status"] = f"trt failed: {type(ex).__name__}: {str(ex)[:200]}"
        rows.append(row)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        del xs; torch.cuda.empty_cache()

fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "method", k != "input", k))
with open(PROJ / "benchmark/results/trt_learned_timing.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
print("TRT_TIMING_DONE", flush=True)
