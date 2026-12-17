"""Real-fog DCP control variants: is the blanket-dehazing harm caused by the gamma or
by harsh DCP parameters? From each saved `raw` variant image (already resized exactly like every other
variant), writes dcp_plain (same DCP, omega=0.97/t0=0.08, NO gamma) and dcp_he (He et al.'s
defaults omega=0.95/t0=0.1, no gamma). First checks that gg(dcp(raw)) reproduces the existing dcp_gamma."""
import shutil, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/path/to/repo/real_time_dehazing_OD")
from src.selective_dehaze import dcp, gg
H = Path.home() / "dehaze_bench"
def u8(x): return (np.clip(x, 0, 1) * 255).astype(np.uint8)
for root in (H / "rtts_strata", H / "fd_full"):
    raws = sorted((root / "raw" / "images").glob("*.png"))
    for p in raws[:5]:                                       # equivalence with the existing dcp_gamma variant
        im = cv2.imread(str(p)).astype(np.float32) / 255
        ref = cv2.imread(str(root / "dcp_gamma" / "images" / p.name)).astype(np.float64)
        mse = np.mean((u8(gg(dcp(im)[0])).astype(np.float64) - ref) ** 2)
        print(f"{root.name} {p.stem}: PSNR(recomputed dcp_gamma vs existing) = {99 if mse == 0 else 10*np.log10(255**2/mse):.1f} dB", flush=True)
    for v in ("dcp_plain", "dcp_he"):
        (root / v / "images").mkdir(parents=True, exist_ok=True)
        lab = root / v / "labels"
        if not lab.exists(): shutil.copytree(root / "raw" / "labels", lab, ignore=shutil.ignore_patterns("*.cache"))
    for p in raws:
        im = cv2.imread(str(p)).astype(np.float32) / 255
        cv2.imwrite(str(root / "dcp_plain" / "images" / p.name), u8(dcp(im)[0]))
        cv2.imwrite(str(root / "dcp_he" / "images" / p.name), u8(dcp(im, omega=0.95, t0=0.1)[0]))
    print(f"{root.name}: wrote dcp_plain + dcp_he for {len(raws)} images", flush=True)
print("DCP_VARIANTS_DONE", flush=True)
