"""Offline gate + uncertainty analysis on the per-image stats.

For each dataset (RTTS test, FD33) and detector (dehazed-trained 'clean' / fog-trained / mixed):
  * always-raw / always-DCP+g / always-selective / gated variants, each as mAP50 and delta vs raw,
    with a paired image-level bootstrap 95% CI (B resamples, same resample for every config);
  * gates: test-quantile Q75 (transductive), held-out threshold (RTTS: Q75 of the RTTS
    TRAIN split; FD: Q75 of the 68 coarse FD images that are not evaluated), a threshold sweep,
    a lightest-quartile gate, the transmission-proxy gate (held-out calibrated), and a RANDOM gate
    at the same dehazing rate (R draws) as the control for "the gate only dehazes less".
Writes benchmark/results/gate_analysis.csv and gate_random_control.csv."""
import csv, gzip, pickle
from pathlib import Path
import numpy as np
from ultralytics.utils.metrics import ap_per_class

RES = Path("/path/to/repo/benchmark/results"); PI = RES / "perimage"
ENG = ["clean", "no_dcp", "mixed"]; B, R, SEED = 1000, 300, 0
FINE = set(s.strip() for s in (Path(__file__).resolve().parents[1] / "lists" / "fd_fine_stems.txt").read_text().splitlines() if s.strip())

def load(ds, v, e):
    with gzip.open(PI / f"{ds}__{v}__{e}.pkl.gz", "rb") as f: return pickle.load(f)
def score(path, col):
    return {r["stem"]: float(r[col]) for r in csv.DictReader(open(path)) if r[col] == r[col]}

class Evaluator:
    """mAP50 of any per-image composition, computed with the same ap_per_class val() uses."""
    def __init__(self, per_variant, stems):
        self.stems = stems
        self.A = {v: [per[s] for s in stems] for v, per in per_variant.items()}
    def map50(self, choice, idx=None):              # choice[i] = variant for image i; idx = (re)sampled image indices
        idx = np.arange(len(self.stems)) if idx is None else idx
        S = [self.A[choice[i]][i] for i in idx]
        tp = np.concatenate([s["tp"][:, :1] for s in S]); cf = np.concatenate([s["conf"] for s in S])
        pc = np.concatenate([s["pred_cls"] for s in S]); tc = np.concatenate([s["target_cls"] for s in S])
        return 100 * float(ap_per_class(tp, cf, pc, tc, plot=False)[5][:, 0].mean())

fade_all = {**score(RES / "rtts_test_fade.csv", "fade"), **score(RES / "fd_full_fade.csv", "fade")}
fade_train = score(RES / "rtts_train_fade.csv", "fade")
prox = {**score(RES / "rtts_test_proxy.csv", "proxy"), **score(RES / "fd_full_proxy.csv", "proxy")}
prox_train = score(RES / "rtts_train_proxy.csv", "proxy")
fd_coarse_fade = [v for s, v in score(RES / "fd_full_fade.csv", "fade").items() if s not in FINE]
fd_coarse_prox = [v for s, v in score(RES / "fd_full_proxy.csv", "proxy").items() if s not in FINE]

def work(task):
    ds, e = task
    rows, rand_rows = [], []
    rng = np.random.default_rng(["rtts", "fd33"].index(ds) * 10 + ENG.index(e))     # fixed seed per (dataset, detector)
    per = {v: load(ds, v, e) for v in ("raw", "sel_combined", "dcp_gamma", "sel_trans", "dcp_plain", "dcp_he")}
    stems = sorted(per["raw"]); n = len(stems)
    ev = Evaluator(per, stems)
    f = np.array([fade_all[s] for s in stems]); p = np.array([prox[s] for s in stems])
    held_f = np.quantile(list(fade_train.values()) if ds == "rtts" else fd_coarse_fade, [.5, .75, .9])
    held_p = np.quantile(list(prox_train.values()) if ds == "rtts" else fd_coarse_prox, [.75])
    cfgs = {"always_raw": np.array(["raw"] * n), "always_dcpg": np.array(["dcp_gamma"] * n),
            "always_sel": np.array(["sel_combined"] * n), "always_sel_trans": np.array(["sel_trans"] * n),
            "always_dcp_plain": np.array(["dcp_plain"] * n), "always_dcp_he": np.array(["dcp_he"] * n),
            "gated_testQ75": np.where(f >= np.quantile(f, .75), "sel_combined", "raw"),
            "gated_testQ50": np.where(f >= np.quantile(f, .5), "sel_combined", "raw"),
            "gated_heldQ50": np.where(f >= held_f[0], "sel_combined", "raw"),
            "gated_heldQ75": np.where(f >= held_f[1], "sel_combined", "raw"),
            "gated_heldQ90": np.where(f >= held_f[2], "sel_combined", "raw"),
            "gated_lightest25": np.where(f <= np.quantile(f, .25), "sel_combined", "raw"),
            "proxy_heldQ75": np.where(p >= held_p[0], "sel_combined", "raw")}
    idxs = [rng.integers(0, n, n) for _ in range(B)]                       # shared paired resamples
    base = ev.map50(cfgs["always_raw"]); base_b = np.array([ev.map50(cfgs["always_raw"], ix) for ix in idxs])
    for name, ch in cfgs.items():
        m = ev.map50(ch); mb = base_b if name == "always_raw" else np.array([ev.map50(ch, ix) for ix in idxs])
        d = mb - base_b; lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(dict(dataset=ds, engine=e, config=name, dehazed=int((ch != "raw").sum()), n=n,
                         map50=round(m, 2), delta=round(m - base, 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2),
                         p_two_sided=round(float(2 * min((d <= 0).mean(), (d >= 0).mean())), 4)))
        print(f"[{ds}] {e:7s} {name:17s} deh {rows[-1]['dehazed']:3d}/{n} mAP {m:5.2f}  d {m-base:+.2f} [{lo:+.2f},{hi:+.2f}]", flush=True)
    # random-gate control at the held-out-Q75 dehazing rate
    k = int((cfgs["gated_heldQ75"] != "raw").sum())
    if 0 < k < n:
        rd = []
        for _ in range(R):
            ch = np.array(["raw"] * n, dtype=object); ch[rng.choice(n, k, replace=False)] = "sel_combined"; rd.append(ev.map50(ch) - base)
        rd = np.array(rd); dg = ev.map50(cfgs["gated_heldQ75"]) - base
        rand_rows.append(dict(dataset=ds, engine=e, k=k, n=n, gated_delta=round(dg, 2), random_mean=round(rd.mean(), 2),
                              random_p2_5=round(np.percentile(rd, 2.5), 2), random_p97_5=round(np.percentile(rd, 97.5), 2),
                              frac_random_better=round(float((rd > dg).mean()), 3)))
        print(f"   random gate k={k}: gated {dg:+.2f} vs random mean {rd.mean():+.2f} [{np.percentile(rd,2.5):+.2f},{np.percentile(rd,97.5):+.2f}]", flush=True)
    print(f"   held-out thresholds FADE Q50/Q75/Q90 = {np.round(held_f,3)}, proxy Q75 = {held_p[0]:.4f}", flush=True)
    return rows, rand_rows

if __name__ == "__main__":
    from multiprocessing import Pool
    rows, rand_rows = [], []
    with Pool(6) as pool:
        for gate_part, rand_part in pool.map(work, [(ds, e) for ds in ("rtts", "fd33") for e in ENG]):
            rows += gate_part; rand_rows += rand_part
    for name, data in (("gate_analysis.csv", rows), ("gate_random_control.csv", rand_rows)):
        with open(RES / name, "w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(data[0].keys())); w.writeheader(); w.writerows(data)
    print("GATE_ANALYSIS_DONE", flush=True)
