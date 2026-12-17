"""Latency of the RF-DETR rows (GPU otherwise idle): RF-DETR-M at 576 (default square) and at
native 2048x1024, and the 8-pass TTA (sum of its passes; fusion time measured separately on CPU).
Usage: python fps_bench.py <M ckpt> <out.json> [n_images]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
import cs_fog_eval as E  # noqa: E402


def bench(m, ims, shape, flip=False, warm=5):
    for im in ims[:warm]:
        m.predict(im, threshold=0.001, shape=shape)
    torch.cuda.synchronize(); t = time.perf_counter()
    for im in ims:
        m.predict(ImageOps.mirror(im) if flip else im, threshold=0.001, shape=shape)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / len(ims) * 1000


def main():
    ckpt, out = sys.argv[1], Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    from rfdetr import RFDETRMedium
    m = RFDETRMedium(num_classes=len(E.NAMES), pretrain_weights=ckpt)
    _, imgs, _ = E.fcs_gt()
    ims = [Image.open(p).convert("RGB") for _, p in imgs[:n]]
    W, H = ims[0].size
    res = {"gpu": torch.cuda.get_device_name(0), "n_images": n, "note": "ms per image, rfdetr predict() incl. "
           "pre/post-processing, batch 1, fp32 default", "image_size": [W, H]}
    res["m576_square"] = bench(m, ims, (576, 576))
    for L in (1792, 2048, 2304, 2560):
        res[f"n{L}"] = bench(m, ims, E.native_shape(W, H, L))
    res["tta8_sum"] = 2 * sum(res[f"n{L}"] for L in (1792, 2048, 2304, 2560))
    for k in list(res):
        if isinstance(res[k], float):
            res[k + "_fps"] = 1000.0 / res[k]
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
