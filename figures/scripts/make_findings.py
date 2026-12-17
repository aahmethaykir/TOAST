"""Finding figures of the paper (plain-message figures that back the main findings).
Run in WSL:  ~/dehaze_bench/venv/bin/python make_findings.py [name ...] [--collect]
  no name    -> every figure in FIGS;  a name -> only that figure (e.g. fade_dist)
  --collect  -> rebuild the small cached CSVs in ../data from benchmark/results first
Each figure is one function; register it in FIGS at the bottom."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import style as S

S.setup()
D = S.DATA
RES = Path("/path/to/repo") / "benchmark" / "results"


def read_col(path, key, val, filt=None):
    with open(path, newline="") as f:
        return {r[key]: float(r[val]) for r in csv.DictReader(f) if filt is None or filt(r)}


# ------------------------------------------------------------------ fig_fade_dist
# What it shows: the fog-density score FADE cannot
# separate most real haze from clear frames. On RTTS, 371 of 649 test frames (57 %) score no higher than the foggiest
# of 1,000 clear frames, although most look hazy; even the densest synthetic fog (Foggy Cityscapes beta=0.02) falls
# below that line for 326 of 500 frames, so "below the line" does not mean "light fog".
# Sources (all FADE from pyfade; higher = more fog):
#   clear  : benchmark/results/clear_frames_fade.csv  (500 ACDC clear reference + 500 Cityscapes val, 1,024 px)
#   rtts   : benchmark/results/rtts_test_fade.csv     (our 649-frame RTTS test split, native size, as in the paper;
#            about 3 % of RTTS frames are larger than 1,024 px)
#   acdc   : benchmark/results/acdc_fog_fade_proxy.csv, split == eval (the paper's 500 labelled fog frames,
#            ACDC train + val, 1,024 px)
#   fd     : ../data/fade_fd33_1024.csv (collect_fade_fd1024.py; the 33 fine-label test frames rescored at 1,024 px;
#            benchmark/results/fd_full_fade.csv scored them at native 1280x960: 32 of 33 below the line there)
#   fcs    : ../data/fade_fcs002_val.csv (collect_fade_fcs.py; 500 val frames, beta=0.02, 1,024 px, same scorer)
# The line is the single foggiest clear frame (ACDC clear reference GOPR0479_frame_000406, 2.396); the next clear
# values are 2.31 and 2.03. The figure recomputes the RTTS count and stops if it differs from the paper.
FADE_CACHE = D / "fade_dist.csv"
# rows ordered clear, synthetic, real fog, real haze; no in-figure title (the caption describes it)
FADE_SETS = [  # key, row label, colour
    ("clear", "Clear frames\n(Cityscapes + ACDC)", S.GREY),
    ("fcs", "Foggy Cityscapes\n(synthetic, densest)", S.BLUE),
    ("acdc", "ACDC fog\n(real fog)", S.ORANGE),
    ("fd", "Foggy Driving\n(real fog)", S.PURPLE),
    ("rtts", "RTTS test split\n(real haze)", S.VERMIL),
]
PAPER_RTTS = (371, 649)


def collect_fade_dist():
    fd33 = set((Path(__file__).resolve().parents[2] / "benchmark/paper_scripts/lists/fd_fine_stems.txt").read_text().split())
    sets = {
        "clear": read_col(RES / "clear_frames_fade.csv", "stem", "fade"),
        "rtts": read_col(RES / "rtts_test_fade.csv", "stem", "fade"),
        "acdc": read_col(RES / "acdc_fog_fade_proxy.csv", "stem", "fade", lambda r: r["split"] == "eval"),
        "fd": read_col(D / "fade_fd33_1024.csv", "stem", "fade", lambda r: r["stem"] in fd33),
        "fcs": read_col(D / "fade_fcs002_val.csv", "stem", "fade"),
    }
    assert len(sets["fd"]) == 33, len(sets["fd"])
    with open(FADE_CACHE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "stem", "fade"])
        for k, v in sets.items():
            w.writerows((k, s, f"{x:.6f}") for s, x in v.items())
    print("wrote", FADE_CACHE)


def fig_fade_dist():
    from matplotlib.transforms import blended_transform_factory

    if not FADE_CACHE.exists():
        collect_fade_dist()
    vals = {k: [] for k, _, _ in FADE_SETS}
    with open(FADE_CACHE, newline="") as f:
        for r in csv.DictReader(f):
            vals[r["set"]].append(float(r["fade"]))
    vals = {k: np.array(v) for k, v in vals.items()}
    assert len(vals["fd"]) == 33 and len(vals["fcs"]) == 500 and len(vals["clear"]) == 1000
    thr = vals["clear"].max()  # the single foggiest clear frame (2.3961)
    n_rtts = int((vals["rtts"] <= thr).sum())
    if (n_rtts, len(vals["rtts"])) != PAPER_RTTS:
        sys.exit(f"RTTS count {n_rtts}/{len(vals['rtts'])} differs from the paper's {PAPER_RTTS}: not drawing")

    rows = FADE_SETS
    n_rows = len(rows)
    fig, ax = plt.subplots(figsize=(S.COL1, 0.44 * n_rows + 0.95))
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    lo, hi = 0.2, 12.0
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.axvspan(lo, thr, color="#EDEDED", zorder=0, lw=0)
    ax.axvline(thr, color="black", lw=0.8, ls="--", zorder=1)
    rng = np.random.default_rng(0)
    for i, (k, lab, col) in enumerate(rows):
        y0 = n_rows - 1 - i
        v = vals[k]
        jit = rng.uniform(-0.27, 0.27, len(v))
        if k == "clear":
            jit[np.argmax(v)] = 0.0  # the line-setting frame sits on the row centre, ringed below
        small = len(v) < 100
        ax.scatter(v, y0 + jit, s=6 if small else 1.6, color=col, alpha=0.9 if small else 0.45, lw=0,
                   zorder=2, rasterized=True)
        ax.plot([np.median(v)] * 2, [y0 - 0.36, y0 + 0.36], color="black", lw=1.3, zorder=3,
                solid_capstyle="butt")
        bold = False
        if k == "clear":
            ax.text(1.04, y0, "–", transform=tr, ha="left", va="center", fontsize=7, color="#555555")
            continue
        n_in = int((v <= thr).sum())
        ax.text(1.04, y0 + 0.14, f"{100.0 * n_in / len(v):.0f} %", transform=tr, ha="left", va="center",
                fontsize=8 if bold else 7, fontweight="bold" if bold else "normal", color="#111111")
        ax.text(1.04, y0 - 0.2, f"{n_in} of {len(v)}", transform=tr, ha="left", va="center", fontsize=6.5,
                color="#444444")
    # ring the single clear frame that sets the line
    ax.scatter([thr], [n_rows - 1], s=26, facecolor="none", edgecolor="black", lw=0.7, zorder=4)
    ax.annotate(f"line = the single\nfoggiest clear\nframe ({thr:.2f})", xy=(thr * 1.06, n_rows - 1),
                xytext=(thr * 1.45, n_rows - 1), ha="left", va="center", fontsize=6.5, linespacing=1.0,
                arrowprops=dict(arrowstyle="-", color="black", lw=0.5, shrinkA=1, shrinkB=0))
    ax.text(lo * 1.08, n_rows - 0.42, "no foggier than\nclear weather", ha="left", va="bottom", fontsize=6.5,
            color="#555555", linespacing=1.0)
    ax.text(1.04, n_rows - 0.42, "share in\ngrey zone", transform=tr, ha="left", va="bottom", fontsize=6.5,
            color="#222222", linespacing=1.0)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([lab for _, lab, _ in rows][::-1], fontsize=6.5, linespacing=1.05)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.55, n_rows - 0.45)
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel(r"Fog score, FADE (log scale; higher = more fog) $\rightarrow$")
    return fig



# ------------------------------------------------------------------ fig_dehaze_grid
# Data: ../data/dehaze_grid.json + ../data/dehaze_grid/*.png, written by collect_dehaze_grid.py (GPU, a few seconds).
#   Frames: one RTTS test frame per FADE band (rule in collect_dehaze_grid.py; picked before seeing any output).
#   Per panel: FADE (pyfade) of the front-end output, YOLO26-m (abc_A_raw, the detector of tab:rttsdehaze) boxes at
#   score > 0.5 and how many labelled objects they find (IoU >= 0.5, same class). Drawn: matched detections (solid)
#   and missed labelled objects (dashed); unmatched detections and the per-panel FADE are not drawn (FADE is
#   unreliable on RTTS; the per-panel values stay in the JSON).
# Column numbers: change of mAP@0.5 vs raw on the 649-frame RTTS test split, tab:rttsdehaze
#   (= paper_numbers.DEHAZE_FRONT); raw 78.4 from the same table.
# Band sizes: light 371 (paper: 371 of 649 no foggier than the foggiest clear frame), dense 163 (paper: fog gate
#   fires on 163 of 649), medium = the other 115. The figure stops if the cached rule data disagree.
GRID_COLS = [  # tag, header, key in paper_numbers.DEHAZE_FRONT (None = raw)
    ("raw", "Raw input", None),
    ("dcp_gamma", "DCP + gamma", "Dark channel prior + gamma"),
    ("clahe", "CLAHE", "CLAHE contrast enhancement"),
    ("selective", "Selective (ours)", "Selective dehazing (ours)"),
    ("dea", "DEA-Net", "DEA-Net"),
    ("dhf_t", "DehazeFormer-T", "DehazeFormer-T"),
]
# Row labels name the FADE band, not the haze: the paper says FADE is unreliable on RTTS, and the
# frame of the first band does show visible haze. The caption defines the bands.
GRID_ROWS = [("light", "low", 371), ("medium", "middle", 115), ("dense", "high", 163)]
RAW_MAP = 78.4  # tab:rttsdehaze row "raw"
MINUS = "−"


def _greedy_missed(preds, gts):
    """Indices of labelled boxes left unmatched, with the same greedy rule as collect_dehaze_grid.match."""
    def iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)
    used = [False] * len(gts)
    for p in sorted(preds, key=lambda p: -p[1]):
        best, bj = 0.5, -1
        for j, g in enumerate(gts):
            if not used[j] and g[0] == p[0]:
                v = iou(p[2:6], g[1:])
                if v >= best:
                    best, bj = v, j
        if bj >= 0:
            used[bj] = True
    return [j for j, u in enumerate(used) if not u]


def fig_dehaze_grid():
    import json

    from matplotlib.patches import Rectangle
    from PIL import Image

    import paper_numbers as N

    q = json.loads((D / "dehaze_grid.json").read_text())
    front = {r[0]: r[1:] for r in N.DEHAZE_FRONT}  # name -> (delta, lo, hi, ms)
    for b, _, n in GRID_ROWS:
        if q["frames"][b]["band_n"] != n:
            sys.exit(f"band {b}: {q['frames'][b]['band_n']} frames in the cache, paper says {n}: not drawing")
    assert sum(n for _, _, n in GRID_ROWS) == 649
    C_HIT, C_MISS, C_SIG = S.BLUE, S.YELLOW, S.VERMIL  # box colours differ from the header's "CI below zero" colour
    show_w = 560
    ratios = [q["frames"][b]["size"][1] / q["frames"][b]["size"][0] for b, _, _ in GRID_ROWS]
    left, right, wsp, hsp = 0.05, 0.998, 0.025, 0.04
    col_w = (right - left) * S.COL2 / (6 + 5 * wsp)
    grid_h = col_w * sum(ratios) + hsp * col_w * np.mean(ratios) * 2
    head_in, foot_in = 0.56, 0.02
    H = grid_h + head_in + foot_in
    fig = plt.figure(figsize=(S.COL2, H))
    gs = fig.add_gridspec(3, 6, height_ratios=ratios, wspace=wsp, hspace=hsp, left=left, right=right,
                          top=1 - head_in / H, bottom=foot_in / H)
    for i, (b, rlab, n_band) in enumerate(GRID_ROWS):
        fr = q["frames"][b]
        for j, (tag, head, key) in enumerate(GRID_COLS):
            ax = fig.add_subplot(gs[i, j])
            p = fr["panels"][tag]
            im = Image.open(D / "dehaze_grid" / p["file"]).convert("RGB")
            s = show_w / im.size[0]
            ax.imshow(np.asarray(im.resize((show_w, int(round(im.size[1] * s))), Image.LANCZOS)))
            # found objects: the matched detection (solid); missed labelled objects: the label box (dashed);
            # unmatched detections are not drawn (counts stay those of collect_dehaze_grid.py)
            missed = _greedy_missed(p["pred"], p["gt"])
            n_hit = sum(1 for r in p["pred"] if r[6])
            assert n_hit == p["n_tp"] and len(missed) == p["n_gt"] - p["n_tp"], (b, tag)
            for c, sc, x1, y1, x2, y2, hit in p["pred"]:
                if hit:
                    ax.add_patch(Rectangle((x1 * s, y1 * s), (x2 - x1) * s, (y2 - y1) * s, fill=False,
                                           ec=C_HIT, lw=0.7))
            for k in missed:
                _, x1, y1, x2, y2 = p["gt"][k]
                for ec, lw, ls in (("black", 1.5, "-"), (C_MISS, 0.9, (0, (2.2, 1.4)))):  # dark underlay
                    ax.add_patch(Rectangle((x1 * s, y1 * s), (x2 - x1) * s, (y2 - y1) * s, fill=False,
                                           ec=ec, lw=lw, ls=ls))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.text(0.02, 0.03, f"found {p['n_tp']} of {p['n_gt']}", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=6.8, color="black",
                    bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.88))
            if i == 0:
                ours = tag == "selective"
                if key is None:
                    sub, col = f"mAP {RAW_MAP:.1f}", "black"
                else:
                    d, lo, hi, _ = front[key]
                    sig = hi < 0  # 95 % CI entirely below zero -> significant loss
                    num = f"{abs(d):.1f}" if d == 0 else f"{MINUS if d < 0 else '+'}{abs(d):.1f}"
                    sub = f"Δ {num}" + (" *" if sig else "")
                    col = C_SIG if sig else "black"
                # no bold header for our dehazer (a pilot, not a contribution of this paper)
                ax.text(0.5, 1.22, head, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5,
                        fontweight="normal")
                ax.text(0.5, 1.04, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5,
                        color=col, fontweight="bold")
            if j == 0:
                # band counts are not printed (GRID_ROWS still checks them)
                ax.text(-0.05, 0.5, f"{rlab}", transform=ax.transAxes, ha="right",
                        va="center", rotation=90, fontsize=6.8, linespacing=1.2)
                if i == 0:
                    ax.text(-0.03, 1.04, "FADE\nband", transform=ax.transAxes, ha="right", va="bottom",
                            fontsize=6.8, fontweight="bold", linespacing=1.1)
    fig.text(left, 1 - 0.02 / H, "Dehazed frames look clearer, but the detector does not find more objects",
             ha="left", va="top", fontsize=8.5, fontweight="bold")
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    hand = [Line2D([], [], color=C_HIT, lw=1.2, label="found"),
            Line2D([], [], color=C_MISS, lw=1.2, ls=(0, (2.2, 1.4)), label="missed",
                   path_effects=[pe.Stroke(linewidth=2.2, foreground="black"), pe.Normal()])]
    fig.legend(handles=hand, loc="upper right", bbox_to_anchor=(right, 1 - 0.005 / H), ncol=2, frameon=False,
               fontsize=6.8, handlelength=1.8, columnspacing=1.0, borderaxespad=0.0)
    return fig


# ------------------------------------------------------------------ fig_fade_examples
# What the FADE count looks like: one clear-weather frame and five RTTS test frames in order of FADE.
# Sources: FADE values from benchmark/results/rtts_test_fade.csv (pyfade, native size) and clear_frames_fade.csv
#   (pyfade, 1,024-px long side); the reference is the max of clear_frames_fade.csv (ACDC clear reference drive,
#   GOPR0479_frame_000406, FADE 2.3961). Paper: 371 of 649 (57 %) at or below it.
# Frame rule (fixed before drawing): sort the 649 frames by FADE; for quantile q take the five frames nearest rank
#   round(q*648) and keep the lowest-FADE landscape street scene among them (RTTS also holds portraits, people
#   close-ups and sports scenes). "rank 371" = the foggiest frame still counted as no foggier than clear (no choice).
# What it shows: FADE does not transfer to web photos; frames that score
#   no higher than a clear frame still look hazy (b-d).
# Size note: clear frames are scored at a 1,024-px long side, RTTS at native size (median long side 690 px).
#   Re-scored at 1,024 px the count is 285 of 649 (44 %), not 371.
#   The figure uses the native-size count (371/649), as in the paper, and notes the size difference.
# Cache: ../data/fade_examples.json + ../data/fade_examples/*.jpg (3:2 centre crops, 480x320), from collect_fade_examples.
EX_DIR = D / "fade_examples"
EX_JSON = D / "fade_examples.json"
EX_H = "/home/user/dehaze_bench/"
EX_REF = ("acdc_fog_ref", "GOPR0479_frame_000406_rgb_ref_anon",
          EX_H + "acdc/rgb_anon/fog/train_ref/GOPR0479/GOPR0479_frame_000406_rgb_ref_anon.png")
EX_PICK = [  # (quantile or None = rank 371, stem, short label)
    (0.10, "BJ_Bing_461", "RTTS, 10th percentile"),
    (0.50, "HEB_Google_442", "RTTS, median"),
    (None, "QD_Bing_144", "RTTS, rank 371 of 649"),
    (0.75, "CD_Baidu_269", "RTTS, 75th percentile"),
    (0.95, "HazeDr_Google_450", "RTTS, 95th percentile"),
]
EX_W, EX_HGT = 480, 320


def _crop32(im):
    w, h = im.size
    if w / h > 1.5:
        nw = int(round(h * 1.5)); x0 = (w - nw) // 2
        im = im.crop((x0, 0, x0 + nw, h))
    else:
        nh = int(round(w / 1.5)); y0 = (h - nh) // 2
        im = im.crop((0, y0, w, y0 + nh))
    return im


def collect_fade_examples():
    import json

    from PIL import Image

    rt = read_col(RES / "rtts_test_fade.csv", "stem", "fade")
    clear = read_col(RES / "clear_frames_fade.csv", "stem", "fade")
    ref_stem = max(clear, key=clear.get)
    assert ref_stem == EX_REF[1], ref_stem
    thr = clear[ref_stem]
    order = sorted(rt, key=rt.get)
    n_le = sum(v <= thr for v in rt.values())
    EX_DIR.mkdir(exist_ok=True)
    frames = []
    for q, stem, lab in EX_PICK:
        rank = order.index(stem) + 1  # 1 = clearest
        if q is None:
            assert rank == n_le, (stem, rank, n_le)  # the foggiest frame still counted as no foggier
        else:
            c = int(round(q * (len(order) - 1)))
            assert stem in order[max(0, c - 2):c + 3], (stem, q)
        im = Image.open(f"{EX_H}abc/A_raw/images/test/{stem}.png").convert("RGB")
        frames.append(dict(stem=stem, label=lab, q=q, rank=rank, fade=rt[stem], size=im.size))
        _crop32(im).resize((EX_W, EX_HGT), Image.LANCZOS).save(EX_DIR / f"{stem}.jpg", quality=92)
    im = Image.open(EX_REF[2]).convert("RGB")
    _crop32(im).resize((EX_W, EX_HGT), Image.LANCZOS).save(EX_DIR / f"{ref_stem}.jpg", quality=92)
    out = dict(threshold=thr, ref=dict(stem=ref_stem, source=EX_REF[0], fade=thr, size=im.size, n_clear=len(clear)),
               n_rtts=len(rt), n_le=n_le, frames=frames, fade_all=sorted(rt.values()))
    EX_JSON.write_text(json.dumps(out, indent=1))
    print("wrote", EX_JSON)


def fig_fade_examples():
    import json

    from PIL import Image

    if not EX_JSON.exists():
        collect_fade_examples()
    q = json.loads(EX_JSON.read_text())
    thr, n, n_le = q["threshold"], q["n_rtts"], q["n_le"]
    if (n_le, n) != PAPER_RTTS or q["ref"]["n_clear"] != 1000:
        sys.exit(f"RTTS count {n_le}/{n} (clear n={q['ref']['n_clear']}) differs from the paper: not drawing")
    panels = [dict(stem=q["ref"]["stem"], label="Clear weather (ACDC drive)", fade=thr, ref=True)]
    panels += [dict(f, ref=False) for f in q["frames"]]
    letters = "abcdef"
    C_LE, C_GT = S.BLUE, S.VERMIL

    W = S.COL2
    img_w = (W - 0.10) / 3 - 0.06
    img_h = img_w / 1.5
    lab_h, ruler_h, top_h, gap = 0.19, 1.15, 0.04, 0.02  # no title
    H = top_h + 2 * (img_h + lab_h) + gap + ruler_h + 0.35
    fig = plt.figure(figsize=(W, H))
    for i, p in enumerate(panels):
        r, c = divmod(i, 3)
        x0 = 0.05 + c * (img_w + 0.06)
        y0 = H - top_h - (r + 1) * (img_h + lab_h) + 0.02
        ax = fig.add_axes([x0 / W, y0 / H, img_w / W, img_h / H])
        ax.imshow(np.asarray(Image.open(EX_DIR / f"{p['stem']}.jpg")))
        ax.set_xticks([]); ax.set_yticks([])
        col = C_LE if p["fade"] <= thr else C_GT
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(col); sp.set_linewidth(2.2 if p["ref"] else 1.6)
        ax.text(0.0, 1.0 + 0.05 / img_h, f"({letters[i]}) {p['label']}", transform=ax.transAxes, ha="left",
                va="bottom", fontsize=7, fontweight="bold" if p["ref"] else "normal")
        ax.text(1.0, 1.0 + 0.05 / img_h, f"FADE {p['fade']:.2f}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7.5, color=col, fontweight="bold")
        if p["ref"]:
            ax.text(0.02, 0.04, "the foggiest of 1,000 clear Cityscapes and ACDC frames", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=6, color="black",
                    bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85))
    # no in-graphic title (the caption describes it)

    # ruler: all 649 RTTS test frames on the same FADE axis, letters mark the frames above
    ax = fig.add_axes([0.32 / W, 0.42 / H, (W - 0.37) / W, (ruler_h - 0.25) / H])
    v = np.array(q["fade_all"])
    lo, hi = 0.25, 12.0
    step = np.log(hi / lo) / 40
    k = np.arange(np.floor(np.log(lo / thr) / step), np.ceil(np.log(hi / thr) / step) + 1)
    edges = thr * np.exp(step * k)  # one bin edge sits exactly on the clear maximum
    cnt, _ = np.histogram(v, edges)
    assert cnt.sum() == n and cnt[edges[1:] <= thr * (1 + 1e-12)].sum() == n_le
    cols = [C_LE if e <= thr * (1 + 1e-12) else C_GT for e in edges[1:]]
    ax.bar(edges[:-1], cnt, width=np.diff(edges), align="edge", color=cols, edgecolor="white", lw=0.3, alpha=0.85)
    ax.set_xscale("log"); ax.set_xlim(lo, hi)
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.axvline(thr, color="black", lw=0.8, ls="--")
    ymax = cnt.max()
    ax.set_ylim(0, ymax * 2.0)
    tick = 20 if ymax >= 40 else 10
    ax.set_yticks(np.arange(0, ymax + 1, tick)); ax.tick_params(axis="y", labelsize=6, length=2, pad=1)
    ax.spines["left"].set_bounds(0, (ymax // tick) * tick)
    ax.set_ylabel("frames", fontsize=6.5, labelpad=1)
    ax.set_xlabel(r"Fog density, FADE (log scale; higher = more fog) $\rightarrow$", labelpad=1)
    for i, p in enumerate(panels):
        if p["ref"] or letters[i] == "d":
            continue
        ax.plot(p["fade"], ymax * 1.12, marker="v", ms=4, color="black", lw=0)
        ax.text(p["fade"], ymax * 1.2, letters[i], ha="center", va="bottom", fontsize=7, fontweight="bold")
    # (a) and (d) differ by 0.004 in FADE: one shared marker on the clear maximum, label set off the dashed line
    ax.plot(thr, ymax * 1.12, marker="v", ms=4, color="black", lw=0)
    ax.text(thr, ymax * 1.2, "a, d", ha="center", va="bottom", fontsize=7, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    pct = 100.0 * n_le / n
    ax.text(0.27, ymax * 1.97, f"{n_le} of {n} RTTS test frames ({pct:.0f} %) score\nno higher than clear frame (a), "
            "yet look hazy (b–d)", ha="left", va="top", fontsize=7, color=C_LE, fontweight="bold", linespacing=1.1)
    ax.text(0.27, ymax * 0.98, "RTTS scored at native size, clear frames at 1,024 px", ha="left", va="top",
            fontsize=5.8, color="0.35")
    ax.text(11.5, ymax * 1.97, f"{n - n_le} of {n} ({100 - pct:.0f} %)\nscore higher", ha="right", va="top",
            fontsize=7, color=C_GT, fontweight="bold", linespacing=1.1)
    return fig


FIGS = {
    "fade_examples": (fig_fade_examples, "fig_fade_examples", collect_fade_examples),
    "dehaze_grid": (fig_dehaze_grid, "fig_dehaze_grid", None),
    "fade_dist": (fig_fade_dist, "fig_fade_dist", collect_fade_dist),
}

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    names = args or list(FIGS)
    for n in names:
        fn, out, coll = FIGS[n]
        if "--collect" in sys.argv and coll is not None:
            coll()
        S.save(fn(), out)
