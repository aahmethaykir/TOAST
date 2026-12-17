#!/usr/bin/env python3
"""Real-time gated selective dehazing + object detection -- command-line demo.

Examples
--------
    # image in, annotated image out
    python realtime_dehaze_od.py --input assets/demo.jpg

    # video in, annotated video out (FPS + fog state burned into the frames)
    python realtime_dehaze_od.py --input assets/demo.mp4 --weights yolo26m.pt

    # use a TensorRT engine and the dependency-free transmission-proxy gate
    python realtime_dehaze_od.py --input assets/demo.mp4 --weights model.engine --gate proxy

The detector accepts any Ultralytics YOLO weight: a .pt file or a TensorRT .engine.
The fog gate decides, per frame, whether dehazing is needed, so clear frames pass straight
to the detector and only foggy frames are (selectively) dehazed.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.pipeline import RealTimeDehazeOD

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _resize_longest(frame, longest):
    if not longest:
        return frame
    h, w = frame.shape[:2]
    if max(h, w) <= longest:
        return frame
    s = longest / max(h, w)
    return cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


def run_image(pipe, inp, out, resize):
    img = cv2.imread(str(inp))
    if img is None:
        raise SystemExit(f"Could not read image: {inp}")
    img = _resize_longest(img, resize)
    pipe.process_frame(img)                 # warmup pass (model load + CUDA init)
    annotated, info = pipe.process_frame(img)   # timed pass -> steady-state FPS
    annotated = pipe.draw_overlay(annotated, info)
    cv2.imwrite(str(out), annotated)
    print(f"[image] {inp.name}: {info['n_obj']} objects, "
          f"fog={info['fog_score']}, dehaze={'ON' if info['gate_on'] else 'OFF'}, "
          f"{info['ms']:.1f} ms ({info['fps']:.1f} FPS)")
    print(f"[image] wrote {out}")


def run_video(pipe, inp, out, resize, max_frames):
    cap = cv2.VideoCapture(str(inp))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {inp}")
    in_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    ok, frame0 = cap.read()
    if not ok:
        raise SystemExit("Empty video.")
    frame0 = _resize_longest(frame0, resize)
    H, W = frame0.shape[:2]
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), in_fps, (W, H))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    n, n_timed, t_proc, fps_s = 0, 0, 0.0, None
    t_wall = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        frame = _resize_longest(frame, resize)
        annotated, info = pipe.process_frame(frame)
        n += 1
        if n > 1:                                  # exclude first frame (CUDA/model warmup)
            t_proc += info["ms"] / 1000.0; n_timed += 1
            fps_s = info["fps"] if fps_s is None else 0.9 * fps_s + 0.1 * info["fps"]
        annotated = pipe.draw_overlay(annotated, info, fps_smoothed=fps_s)
        writer.write(annotated)
        if n % 25 == 0 and n_timed:
            print(f"  {n}/{total or '?'} frames  inst={info['fps']:.1f} FPS  "
                  f"avg={n_timed / t_proc:.1f} FPS  (dehaze {'ON ' if info['gate_on'] else 'off'})", flush=True)
    cap.release(); writer.release()
    wall = time.perf_counter() - t_wall
    avg = n_timed / t_proc if t_proc > 0 else 0.0
    print(f"[video] {n} frames -> {out}")
    print(f"[video] pipeline avg {avg:.1f} FPS (compute only, steady-state); "
          f"{n / wall:.1f} FPS incl. I/O over {wall:.1f}s")


def main():
    ap = argparse.ArgumentParser(description="Real-time gated selective dehazing + object detection.")
    ap.add_argument("--input", "-i", required=True, help="image or video path")
    ap.add_argument("--output", "-o", default=None, help="output path (default: outputs/<name>_out.*)")
    ap.add_argument("--weights", "-w", default="yolo26m.pt", help="YOLO .pt or TensorRT .engine")
    ap.add_argument("--gate", default="fade", choices=["fade", "fade-cuda", "proxy", "always", "off"],
                    help="when to dehaze (default: fade; fade-cuda = CUDA-kernel FADE, ~2x faster)")
    ap.add_argument("--fade-thr", type=float, default=0.45, help="GPU-FADE / CUDA-FADE gate threshold")
    ap.add_argument("--proxy-thr", type=float, default=0.45, help="transmission-proxy gate threshold")
    ap.add_argument("--conf", type=float, default=0.25, help="detector confidence threshold")
    ap.add_argument("--imgsz", type=int, default=1024, help="detector inference size")
    ap.add_argument("--resize", type=int, default=1280, help="downscale longest side before processing (0 = native)")
    ap.add_argument("--device", default=None, help="torch device, e.g. 0 or cpu")
    ap.add_argument("--dehazer", default="selective",
                    choices=["selective", "selective-gpu", "selective-cuda", "cuda"],
                    help="selective = exact paper selective (NumPy, reproducible); "
                         "selective-gpu = real-time GPU selective (torch, ~matches reference); "
                         "selective-cuda = real-time selective as hand-tuned CUDA kernels (needs pycuda); "
                         "cuda = hand-tuned CUDA plain DCP (needs pycuda)")
    ap.add_argument("--max-frames", type=int, default=0, help="cap processed video frames (0 = all)")
    args = ap.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        raise SystemExit(f"Input not found: {inp}")
    ext = inp.suffix.lower()
    is_video = ext in VID_EXT
    if not is_video and ext not in IMG_EXT:
        raise SystemExit(f"Unsupported input type: {ext}")

    out = Path(args.output) if args.output else (
        Path(__file__).resolve().parent / "outputs" / f"{inp.stem}_out{'.mp4' if is_video else ext}")
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading detector: {args.weights}  (gate={args.gate}, dehazer={args.dehazer})")
    pipe = RealTimeDehazeOD(weights=args.weights, gate=args.gate, fade_thr=args.fade_thr,
                            proxy_thr=args.proxy_thr, conf=args.conf, imgsz=args.imgsz,
                            device=args.device, dehazer=args.dehazer)
    print(f"  dehazer: {pipe.dehazer}")
    resize = args.resize if args.resize > 0 else None
    if is_video:
        run_video(pipe, inp, out, resize, args.max_frames)
    else:
        run_image(pipe, inp, out, resize)


if __name__ == "__main__":
    main()
