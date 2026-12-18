"""Multi-seed evaluation (protocol fixed before any new seed existed). Seeds 1 and 2 of the in-domain RTTS detector (abc_A_raw) and of the Cityscapes detector
(yolo26m_clean_only-4, trained on Foggy Cityscapes beta 0.01 images dehazed by DCP + gamma) are evaluated with the SAME protocols as seed 0:
  * in-domain : the nine front-ends of Table rttsdehaze (best.pt, imgsz 1024, batch 8, ultralytics val defaults) and
                the FADE / proxy gated rows (held-out RTTS-train Q75 thresholds) - as rttsdehaze_perimage.py
                and rttsdehaze_boot.py;
  * real fog  : TensorRT engine of that Cityscapes detector (imgsz 1024, batch 16, conf 0.001, IoU 0.7) on RTTS 649, Foggy Driving 33
                and ACDC-fog 500, raw and selective, gated with the one pair of RTTS-train thresholds - as
                perimage_stats.py and gate_boot_analysis.py;
  * synthetic : Foggy Cityscapes val (492 scenes x 3 densities), pooled and beta = 0.02, scene-level bootstrap;
  * safety    : person / car AP of the Cityscapes detector on the FADE-gated RTTS frames.
Seed 0 is re-run on exactly the same inputs (a reproduction check against the paper's per-image files, and the
consistent base for the three-seed means). Per-image stats go to benchmark/results/perimage/seeds/ (the seed-0 files
of the paper are never written). The learned dehazers' RTTS outputs were deleted after the paper runs; `gen`
regenerates them with the same (fixed) wrappers into /path/to/work/seed_eval/rtts_dehazed.
Usage: python seed_eval.py export|gen|indomain|realfog|fc|post   (comma lists allowed)"""
import csv, gc, glob, gzip, importlib, os, pickle, shutil, sys, time
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import yaml

PROJ = Path("/path/to/repo"); H = Path.home() / "dehaze_bench"
RES = PROJ / "benchmark/results"; PI = RES / "perimage"; PS = PI / "seeds"
PSC = PROJ / "benchmark/paper_scripts"; LISTS = PSC / "lists"; RUNS = PROJ / "dehazing_app/runs/detect"
WORK = Path("/path/to/work/seed_eval"); GENDIR = WORK / "rtts_dehazed"; FC = WORK / "fc"
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(PSC / "analysis")); sys.path.insert(0, str(PSC / "synthetic_gate"))
NAMES = ["person", "car", "train", "rider", "bicycle", "motorcycle", "bus", "truck"]
SEEDS = [0, 1, 2]
INDOMAIN, FOGNAIVE = "abc_A_raw", "yolo26m_clean_only-4"
ABC = H / "abc"; SRC_IMG, SRC_LBL = ABC / "A_raw/images/test", ABC / "A_raw/labels/test"
INDOM_DIRS = {"raw": ABC / "A_raw/images/test", "dcp_gamma": ABC / "B_uniform/images/test",
              "selective": ABC / "C_selective/images/test",
              **{t: GENDIR / t / "images" for t in ("clahe", "aod", "dea", "coa", "dhf_t", "ipc")}}
GEN = {"clahe": ("clahe", {}), "aod": ("aod_net", {}), "dea": ("dea_net", {}), "coa": ("coa", {}),
       "dhf_t": ("dehazeformer", {"variant": "t"}), "ipc": ("ipc_dehaze", {})}
TAGS = ["raw", "selective", "dcp_gamma", "clahe", "aod", "dea", "coa", "dhf_t", "ipc"]
FINE = set(s.strip() for s in (LISTS / "fd_fine_stems.txt").read_text().splitlines() if s.strip())
REALFOG = {"rtts": (H / "rtts_strata", None), "fd33": (H / "fd_full", FINE), "acdc": (H / "acdc_strata", None)}
BETAS = {"005": "0.005", "010": "0.01", "020": "0.02"}


def run_dir(base, s):
    return RUNS / (base if s == 0 else f"{base}_s{s}")


def dump(path, per):
    with gzip.open(path, "wb") as f:
        pickle.dump(per, f)


def load(path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def rtts_files():
    return sorted(SRC_IMG.glob("*.png")) + sorted(SRC_IMG.glob("*.jpg"))


def val_perimage(model, root, img_paths, tag, batch, names, **kw):
    """One ultralytics val() over an explicit image list, capturing per-image stats (perimage_common)."""
    from perimage_common import PerImageValidator, STORE
    tmp = WORK / "_val" / tag
    tmp.mkdir(parents=True, exist_ok=True)
    lp = tmp / "list.txt"; lp.write_text("\n".join(str(p) for p in img_paths) + "\n")
    yp = tmp / "data.yaml"
    yp.write_text(yaml.safe_dump({"path": str(root), "train": str(lp), "val": str(lp), "nc": 8, "names": names}))
    STORE.clear()
    r = model.val(validator=PerImageValidator, data=str(yp), imgsz=1024, batch=batch, plots=False, verbose=False,
                  project=str(tmp), name="run", exist_ok=True, **kw)
    per = {Path(x["im_name"]).stem: x for x in STORE}
    shutil.rmtree(tmp, ignore_errors=True)
    return per, 100 * float(r.box.map50)


def m50_of(per):
    from perimage_common import map50
    return 100 * map50(list(per.values()))


# ------------------------------------------------------------------------------------------------- GPU steps
def step_export():
    from ultralytics import YOLO
    for s in (1, 2):
        w = run_dir(FOGNAIVE, s) / "weights"
        if (w / "best.engine").exists():
            print(f"[export] s{s}: engine exists", flush=True); continue
        # the exact settings stored in the seed-0 engine's metadata: imgsz 1024, batch 1, half, static, simplify
        out = YOLO(str(w / "best.pt")).export(format="engine", imgsz=1024, half=True, batch=1, dynamic=False,
                                              simplify=True, nms=False, device=0)
        print(f"[export] s{s}: {out}", flush=True)


def step_gen():
    import cv2, torch
    files = rtts_files()
    for tag in ("clahe", "aod", "dea", "coa", "dhf_t", "ipc"):        # cheapest first; IPC ~4.6 s/frame
        d = INDOM_DIRS[tag]; d.mkdir(parents=True, exist_ok=True)
        lbl = d.parent / "labels"
        if not lbl.exists():
            os.symlink(str(SRC_LBL), str(lbl))
        todo = [f for f in files if not (d / f.name).exists()]
        print(f"[gen] {tag}: {len(todo)} of {len(files)} to generate", flush=True)
        if not todo:
            continue
        mod, kw = GEN[tag]
        M = importlib.import_module(f"benchmark.methods.{mod}")
        fn = M.build(**kw) if mod == "clahe" else M.build(torch.device("cuda"), **kw)
        t0 = time.time()
        for i, f in enumerate(todo, 1):
            with torch.inference_mode():
                out = fn(cv2.imread(str(f)))
            cv2.imwrite(str(d / f.name), out)
            if tag == "ipc":
                torch.cuda.empty_cache()
            if i % 100 == 0:
                print(f"   {tag} {i}/{len(todo)}  {(time.time() - t0) / i:.2f} s/img", flush=True)
        del fn; gc.collect(); torch.cuda.empty_cache()
    print("GEN_DONE", flush=True)


def step_indomain():
    from ultralytics import YOLO
    files = rtts_files()
    for s in SEEDS:
        det = YOLO(str(run_dir(INDOMAIN, s) / "weights/best.pt"))
        for tag in TAGS:
            out = PS / f"rttsdehaze__{tag}__s{s}.pkl.gz"
            if out.exists():
                continue
            d = INDOM_DIRS[tag]
            if not d.exists() or sum(1 for f in files if (d / f.name).exists()) < len(files):
                print(f"[indomain] s{s} {tag}: inputs not complete yet, skipped", flush=True); continue
            per, val = val_perimage(det, d.parent, [d / f.name for f in files], f"rd_{tag}_s{s}", 8,
                                    dict(enumerate(NAMES)))
            dump(out, per)
            ref = ""
            if s == 0 and (PI / f"rttsdehaze__{tag}.pkl.gz").exists():
                ref = f"  paper-file {m50_of(load(PI / f'rttsdehaze__{tag}.pkl.gz')):.2f}"
            print(f"[indomain] s{s} {tag:12s} n={len(per)} val {val:.2f} offline {m50_of(per):.2f}{ref}", flush=True)
        del det; gc.collect()
    print("INDOMAIN_DONE", flush=True)


def step_realfog():
    from ultralytics import YOLO
    for s in SEEDS:
        m = YOLO(str(run_dir(FOGNAIVE, s) / "weights/best.engine"), task="detect")
        for ds, (root, keep) in REALFOG.items():
            stems = [p.stem for p in sorted((root / "raw/images").glob("*.png")) if keep is None or p.stem in keep]
            for v in ("raw", "sel_combined"):
                out = PS / f"{ds}__{v}__clean_s{s}.pkl.gz"
                if out.exists():
                    continue
                per, val = val_perimage(m, root, [root / v / "images" / f"{t}.png" for t in stems],
                                        f"rf_{ds}_{v}_s{s}", 16, NAMES, conf=0.001, iou=0.7)
                dump(out, per)
                ref = ""
                if s == 0 and (PI / f"{ds}__{v}__clean.pkl.gz").exists():
                    ref = f"  paper-file {m50_of(load(PI / f'{ds}__{v}__clean.pkl.gz')):.2f}"
                print(f"[realfog] s{s} {ds:5s} {v:12s} n={len(per)} val {val:.2f} offline {m50_of(per):.2f}{ref}",
                      flush=True)
        del m; gc.collect()
    print("REALFOG_DONE", flush=True)


def fc_items():
    items = []
    for bk, bv in BETAS.items():
        for ip in sorted(glob.glob(str(H / f"foggy_cs_native/leftImg8bit_foggy/val/*/*_leftImg8bit_foggy_beta_{bv}.png"))):
            stem = Path(ip).stem.replace(f"_leftImg8bit_foggy_beta_{bv}", "")
            lp = H / f"dcp_gamma/foggy{bk}/labels/val/{stem}.txt"
            if lp.exists():
                items.append((f"{stem}__b{bk}", ip, str(lp)))
    return items


def fc_make(item):
    """Foggy Cityscapes inputs of the synthetic block, written into WORK/fc."""
    import cv2
    import fc_gated_test_comb as G
    key, ip, lp = item
    if (FC / "sel_combined/images" / f"{key}.png").exists():
        return key
    im = G.load(ip)
    cv2.imwrite(str(FC / "raw/images" / f"{key}.png"), (np.clip(im, 0, 1) * 255).astype(np.uint8))
    cv2.imwrite(str(FC / "sel_combined/images" / f"{key}.png"), (np.clip(G.sel_combined(im), 0, 1) * 255).astype(np.uint8))
    for v in ("raw", "sel_combined"):
        shutil.copy(lp, FC / v / "labels" / f"{key}.txt")
    return key


def step_fc():
    from ultralytics import YOLO
    items = fc_items(); keys = [k for k, _, _ in items]
    print(f"[fc] {len(items)} val images", flush=True)
    for v in ("raw", "sel_combined"):
        (FC / v / "images").mkdir(parents=True, exist_ok=True); (FC / v / "labels").mkdir(parents=True, exist_ok=True)
    with Pool(6) as pool:
        pool.map(fc_make, items, chunksize=8)
    for s in SEEDS:
        m = YOLO(str(run_dir(FOGNAIVE, s) / "weights/best.engine"), task="detect")
        for v in ("raw", "sel_combined"):
            out = PS / f"fc__{v}__clean_s{s}.pkl.gz"
            if out.exists():
                continue
            per, val = val_perimage(m, FC, [FC / v / "images" / f"{k}.png" for k in keys], f"fc_{v}_s{s}", 16, NAMES,
                                    conf=0.001, iou=0.7)
            dump(out, per)
            ref = ""
            if s == 0:
                ref = f"  paper-file {m50_of(load(PI / f'fc__{v}__clean.pkl.gz')):.2f}"
            print(f"[fc] s{s} {v:12s} n={len(per)} val {val:.2f} offline {m50_of(per):.2f}{ref}", flush=True)
        del m; gc.collect()
    if all((PS / f"fc__{v}__clean_s{s}.pkl.gz").exists() for v in ("raw", "sel_combined") for s in SEEDS):
        shutil.rmtree(FC, ignore_errors=True)                  # ~9 GB of PNGs; regenerable
    print("FC_DONE", flush=True)


# ------------------------------------------------------------------------------------------------- analysis (CPU)
def score(path, col, key="stem", split=None):
    return {r[key]: float(r[col]) for r in csv.DictReader(open(path))
            if r[col] not in ("", "nan") and (split is None or r.get("split") == split)}


def ap_vec(S, classes=()):
    from ultralytics.utils.metrics import ap_per_class
    tp = np.concatenate([s["tp"][:, :1] for s in S]); cf = np.concatenate([s["conf"] for s in S])
    pc = np.concatenate([s["pred_cls"] for s in S]); tc = np.concatenate([s["target_cls"] for s in S])
    r = ap_per_class(tp, cf, pc, tc, plot=False); a = r[5][:, 0]; uc = [int(c) for c in r[6]]
    return np.array([100 * float(a.mean())] + [100 * float(a[uc.index(c)]) if c in uc else np.nan for c in classes])


def boot_rows(A, base, cfgs, idxs, sub, extra, classes=()):
    """Paired bootstrap of compositions: A[variant][i] per-image stats; cfgs name -> choice array; idxs resamples."""
    comp = lambda ch, ix: ap_vec([A[ch[i]][i] for i in ix], classes)
    n = len(A[base]); raw = np.array([base] * n, dtype=object)
    b = comp(raw, sub); bb = np.array([comp(raw, ix) for ix in idxs]); rows = []
    for name, ch in cfgs.items():
        m = comp(ch, sub); d = np.array([comp(ch, ix) for ix in idxs]) - bb
        lo, hi = np.nanpercentile(d, [2.5, 97.5], axis=0)
        p = [float(2 * min((d[:, j] <= 0).mean(), (d[:, j] >= 0).mean())) for j in range(d.shape[1])]
        for j, met in enumerate(["map50"] + [f"ap_{NAMES[c]}" for c in classes]):
            rows.append(dict(**extra, config=name, metric=met, dehazed=int(sum(1 for i in sub if ch[i] != base)),
                             n=len(sub), raw=float(b[j]), value=float(m[j]), delta=float(m[j] - b[j]),
                             ci_lo=float(lo[j]), ci_hi=float(hi[j]), p_two_sided=min(p[j], 1.0)))
    return rows


def task_indomain(s):
    per = {t: load(PS / f"rttsdehaze__{t}__s{s}.pkl.gz") for t in TAGS if (PS / f"rttsdehaze__{t}__s{s}.pkl.gz").exists()}
    stems = sorted(set.intersection(*[set(p) for p in per.values()])); n = len(stems)
    A = {t: [p[x] for x in stems] for t, p in per.items()}
    fade = score(RES / "rtts_test_fade.csv", "fade"); prox = score(RES / "rtts_test_proxy.csv", "proxy")
    f = np.array([fade[x] for x in stems]); pr = np.array([prox[x] for x in stems])
    rng = np.random.default_rng(0); idxs = [rng.integers(0, n, n) for _ in range(2000)]   # as rttsdehaze_boot.py
    cfgs = {t: np.array([t] * n, dtype=object) for t in A if t != "raw"}
    cfgs["gated_fade"] = np.where(f >= T_F, "selective", "raw").astype(object)
    cfgs["gated_proxy"] = np.where(pr >= T_P, "selective", "raw").astype(object)
    return boot_rows(A, "raw", cfgs, idxs, np.arange(n), dict(block="indomain", seed=s, dataset="rtts"))


def task_realfog(args):
    s, ds = args
    per = {v: load(PS / f"{ds}__{v}__clean_s{s}.pkl.gz") for v in ("raw", "sel_combined")}
    stems = sorted(per["raw"]); n = len(stems); A = {v: [p[x] for x in stems] for v, p in per.items()}
    if ds == "rtts":
        fade, prox = score(RES / "rtts_test_fade.csv", "fade"), score(RES / "rtts_test_proxy.csv", "proxy")
    elif ds == "fd33":
        fade, prox = score(RES / "fd_full_fade.csv", "fade"), score(RES / "fd_full_proxy.csv", "proxy")
    else:
        fade = score(RES / "acdc_fog_fade_proxy.csv", "fade", split="eval")
        prox = score(RES / "acdc_fog_fade_proxy.csv", "proxy", split="eval")
    f = np.array([fade[x] for x in stems]); pr = np.array([prox[x] for x in stems])
    rng = np.random.default_rng(100 + list(REALFOG).index(ds)); idxs = [rng.integers(0, n, n) for _ in range(1000)]
    cfgs = {"always_sel": np.array(["sel_combined"] * n, dtype=object),
            "gated_fade": np.where(f >= T_F, "sel_combined", "raw").astype(object),
            "gated_proxy": np.where(pr >= T_P, "sel_combined", "raw").astype(object)}
    rows = boot_rows(A, "raw", cfgs, idxs, np.arange(n), dict(block="realfog", seed=s, dataset=ds))
    if ds == "rtts":                                            # Table safety: person / car AP on the FADE-gated frames
        D = np.where(f >= T_F)[0]; rng2 = np.random.default_rng(700)
        idd = [D[rng2.integers(0, len(D), len(D))] for _ in range(1000)]
        rows += boot_rows(A, "raw", {"sel_on_gated_frames": cfgs["always_sel"]}, idd, D,
                          dict(block="safety", seed=s, dataset="rtts_gated"), classes=(0, 1))
    return rows


def task_fc(s):
    per = {v: load(PS / f"fc__{v}__clean_s{s}.pkl.gz") for v in ("raw", "sel_combined")}
    keys = sorted(per["raw"]); n = len(keys); A = {v: [p[k] for k in keys] for v, p in per.items()}
    scene = np.array([k.split("__b")[0] for k in keys]); beta = np.array([k.split("__b")[1] for k in keys])
    uniq = np.unique(scene); pos = {u: np.where(scene == u)[0] for u in uniq}
    rng = np.random.default_rng(500)                            # scene-level bootstrap, fixed seed
    draws = [rng.integers(0, len(uniq), len(uniq)) for _ in range(1000)]
    pooled = [np.concatenate([pos[uniq[j]] for j in d]) for d in draws]
    pos020 = {u: [i for i in pos[u] if beta[i] == "020"] for u in uniq}
    dense = [np.array([i for j in d for i in pos020[uniq[j]]]) for d in draws]
    cfg = {"always_sel": np.array(["sel_combined"] * n, dtype=object)}
    rows = boot_rows(A, "raw", cfg, pooled, np.arange(n), dict(block="synthetic", seed=s, dataset="fc_pooled"))
    rows += boot_rows(A, "raw", cfg, dense, np.where(beta == "020")[0], dict(block="synthetic", seed=s, dataset="fc_beta0.02"))
    return rows


T_F = float(np.quantile(list(score(RES / "rtts_train_fade.csv", "fade").values()), .75))
T_P = float(np.quantile(list(score(RES / "rtts_train_proxy.csv", "proxy").values()), .75))


def step_post():
    print(f"[post] thresholds FADE {T_F:.4f}, proxy {T_P:.4f}", flush=True)
    tasks = [("indomain", s) for s in SEEDS] + [("realfog", (s, ds)) for s in SEEDS for ds in REALFOG] + \
            [("fc", s) for s in SEEDS]
    with Pool(6) as pool:
        parts = pool.starmap(_dispatch, [(k, a) for k, a in tasks])
    rows = [r for p in parts for r in p]
    with open(RES / "seeds_detail.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # three-seed summary of every (block, dataset, config, metric)
    groups = {}
    for r in rows:
        groups.setdefault((r["block"], r["dataset"], r["config"], r["metric"]), {})[r["seed"]] = r
    summ = []
    for (blk, ds, cfg, met), by in sorted(groups.items()):
        d = np.array([by[s]["delta"] for s in SEEDS if s in by]); v = np.array([by[s]["value"] for s in SEEDS if s in by])
        summ.append(dict(block=blk, dataset=ds, config=cfg, metric=met, seeds=len(d),
                         **{f"delta_s{s}": round(by[s]["delta"], 3) if s in by else "" for s in SEEDS},
                         delta_mean=round(float(d.mean()), 3), delta_sd=round(float(d.std(ddof=1)), 3) if len(d) > 1 else "",
                         value_mean=round(float(v.mean()), 3), value_sd=round(float(v.std(ddof=1)), 3) if len(v) > 1 else "",
                         dehazed=by[SEEDS[0]]["dehazed"] if SEEDS[0] in by else ""))
    with open(RES / "seeds_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    # readings, on unrounded per-seed deltas
    U = {}
    for r in rows:
        U.setdefault((r["block"], r["dataset"], r["config"], r["metric"]), {})[r["seed"]] = r["delta"]
    um = lambda b, d, c: float(np.mean([U[(b, d, c, "map50")][s] for s in SEEDS]))
    r1_sel = um("indomain", "rtts", "selective"); r1_o = {t: um("indomain", "rtts", t) for t in ("dcp_gamma", "clahe", "aod")}
    ok1 = r1_sel >= -1.0 and all(v <= -1.0 for v in r1_o.values())
    gated = {(ds, c): um("realfog", ds, c) for ds in REALFOG for c in ("gated_fade", "gated_proxy")}
    ok2 = all(abs(v) <= 1.2 for v in gated.values())
    pooled = {s: U[("synthetic", "fc_pooled", "always_sel", "map50")][s] for s in SEEDS}
    ok3 = all(v > 0 for v in pooled.values())
    lines = ["# Multi-seed check: readings (protocol fixed before the new seeds were trained)", "",
             f"Seeds 0, 1, 2. Deltas in mAP@0.5 points vs raw; means over three seeds, computed from unrounded values.",
             "", "| # | Reading | Values | Result |", "|---|---|---|---|",
             f"| 1 | Selective is the only real-time dehazer within 1 mAP point of raw (in-domain) | selective {r1_sel:+.3f}; "
             + "; ".join(f"{k} {v:+.3f}" for k, v in r1_o.items()) + f" | {'HOLDS' if ok1 else 'FAILS'} |",
             "| 2 | The gate keeps the Cityscapes detector within 1.2 points (RTTS, ACDC, Foggy Driving) | "
             + "; ".join(f"{ds} {c.replace('gated_', '')} {v:+.3f}" for (ds, c), v in gated.items())
             + f" | {'HOLDS' if ok2 else 'FAILS'} |",
             "| 3 | Selective dehazing helps the Cityscapes detector on synthetic fog (pooled delta > 0 for every seed) | "
             + "; ".join(f"s{s} {v:+.3f}" for s, v in pooled.items()) + f" | {'HOLDS' if ok3 else 'FAILS'} |", "",
             "Per-seed values and SDs: benchmark/results/seeds_summary.csv; per-seed CIs: seeds_detail.csv."]
    (RES / "seeds_readings.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print("POST_DONE", flush=True)


def _dispatch(kind, arg):
    return {"indomain": task_indomain, "realfog": task_realfog, "fc": task_fc}[kind](arg)


if __name__ == "__main__":
    PS.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
    steps = {"export": step_export, "gen": step_gen, "indomain": step_indomain, "realfog": step_realfog,
             "fc": step_fc, "post": step_post}
    for name in sys.argv[1].split(","):
        print(f"===== {name} {time.strftime('%F %T')}", flush=True); steps[name]()
