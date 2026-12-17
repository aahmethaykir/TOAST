"""Paired image-level bootstrap for Table rttsdehaze: delta mAP50 of each front-end vs
raw for the RTTS-trained detector, 95% CI and two-sided p, B=2000 shared resamples of the 649 images."""
import csv, gzip, pickle
from pathlib import Path
import numpy as np
from ultralytics.utils.metrics import ap_per_class
RES = Path("/path/to/repo/benchmark/results"); PI = RES / "perimage"
TAGS = ["raw", "dea", "dhf_t", "selective", "coa", "dcp_gamma", "clahe", "ipc", "aod"]
per = {}
for t in TAGS:
    f = PI / f"rttsdehaze__{t}.pkl.gz"
    if f.exists():
        with gzip.open(f, "rb") as fh: per[t] = pickle.load(fh)
stems = sorted(set.intersection(*[set(p) for p in per.values()])); n = len(stems)
A = {t: [per[t][s] for s in stems] for t in per}
def m50(t, idx):
    S = [A[t][i] for i in idx]
    return 100 * float(ap_per_class(np.concatenate([s["tp"][:, :1] for s in S]), np.concatenate([s["conf"] for s in S]),
                                    np.concatenate([s["pred_cls"] for s in S]), np.concatenate([s["target_cls"] for s in S]), plot=False)[5][:, 0].mean())
rng = np.random.default_rng(0); B = 2000; idxs = [rng.integers(0, n, n) for _ in range(B)]; full = np.arange(n)
base = m50("raw", full); bb = np.array([m50("raw", ix) for ix in idxs]); out = []
for t in per:
    m = m50(t, full); mb = bb if t == "raw" else np.array([m50(t, ix) for ix in idxs]); d = mb - bb
    lo, hi = np.percentile(d, [2.5, 97.5]); p = float(2 * min((d <= 0).mean(), (d >= 0).mean())) if t != "raw" else 1.0
    out.append(dict(method=t, n=n, map50=round(m, 2), delta=round(m - base, 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2), p_two_sided=round(min(p, 1.0), 4)))
    print(out[-1], flush=True)
with open(RES / "rttsdehaze_boot.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("RTTSDEHAZE_BOOT_DONE")
