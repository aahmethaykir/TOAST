"""Convert an rfdetr PTL last.ckpt (final-epoch weights) to the legacy .pth layout {'model', 'args'} so that
load_pretrain_weights knows num_queries / group_detr (args copied from checkpoint_best_regular.pth of the same run).
Usage: python ckpt_to_pth.py <run_dir> [ema]
  default -> <run_dir>/last_model.pth      (raw final-epoch weights)
  ema     -> <run_dir>/last_ema_model.pth  (final-epoch EMA weights from the RFDETREMACallback state)"""
import sys
from pathlib import Path

import torch

d = Path(sys.argv[1])
ema = len(sys.argv) > 2 and sys.argv[2] == "ema"
ck = torch.load(d / "last.ckpt", map_location="cpu", weights_only=False)
ref = torch.load(d / "checkpoint_best_regular.pth", map_location="cpu", weights_only=False)
ref_model = ref["model"] if "model" in ref else {k[len("model."):]: v for k, v in ref["state_dict"].items()}
if ema:
    src, pre = ck["callbacks"]["RFDETREMACallback"]["average_model_state_dict"], "module.model."
else:
    src, pre = ck["state_dict"], "model."
model = {}
for k, v in src.items():
    if k.startswith(pre):
        k = k[len(pre):]
        model[k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k] = v
assert set(model) == set(ref_model), (len(model), len(ref_model), sorted(set(model) ^ set(ref_model))[:5])
assert all(model[k].shape == ref_model[k].shape for k in model)
out = d / ("last_ema_model.pth" if ema else "last_model.pth")
torch.save({"model": model, "args": ref["args"], "epoch": ck.get("epoch")}, out)
print("wrote", out, "epoch", ck.get("epoch"), "ema", ema)
