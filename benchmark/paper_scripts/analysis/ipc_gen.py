"""IPC-Dehaze outputs for the RTTS test split, one image at a time with the GPU cache cleared (IPC-Dehaze needs
more memory than the other dehazers). Same wrapper and settings as rttsdehaze_perimage.py; skips existing files."""
import sys, time
from pathlib import Path
import cv2, torch
sys.path.insert(0, "/path/to/repo")
from benchmark.methods import ipc_dehaze
SRC = Path.home() / "dehaze_bench/abc/A_raw/images/test"; D = Path("/path/to/work/rtts_frontends/ipc/images"); D.mkdir(parents=True, exist_ok=True)
files = sorted(SRC.glob("*.png")) + sorted(SRC.glob("*.jpg")); todo = [f for f in files if not (D / f.name).exists()]
print(f"IPC: {len(todo)} of {len(files)} to generate", flush=True)
fn = ipc_dehaze.build(torch.device("cuda")); t0 = time.time()
for i, f in enumerate(todo, 1):
    with torch.inference_mode(): out = fn(cv2.imread(str(f)))
    cv2.imwrite(str(D / f.name), out); torch.cuda.empty_cache()
    if i % 50 == 0: print(f"  {i}/{len(todo)}  {(time.time()-t0)/i:.2f}s/img  mem {torch.cuda.memory_reserved()/2**30:.1f} GB", flush=True)
print("IPC_GEN_DONE", flush=True)
