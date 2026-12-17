"""Parameter count of our fine-tuned RF-DETR checkpoints (CPU only, reads the state dict)."""
import sys

import torch

for p in sys.argv[1:]:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    n = sum(v.numel() for k, v in sd.items() if torch.is_tensor(v) and v.is_floating_point()
            and not k.endswith(("running_mean", "running_var")))
    print(p.split("/")[-2], f"{n / 1e6:.2f}M", len(sd), "tensors")
