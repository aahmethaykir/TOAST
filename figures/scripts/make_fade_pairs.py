"""fig_fade_pairs: a clear frame that FADE rates foggier than visibly foggy frames of the three fog sets.

(a) the foggiest of the 1,000 clear reference frames (ACDC clear-weather reference drive), FADE 2.40;
(b) Foggy Cityscapes val at the densest fog (beta=0.02), (c) ACDC fog, (d) our RTTS test split. Each of (b)-(d) was
picked by eye from frames scoring below (a) (contact sheets of 8 candidates per set).
FADE values are the paper's: benchmark/results/clear_frames_fade.csv, acdc_fog_fade_proxy.csv (1,024-px long side),
rtts_test_fade.csv (native size), ../data/fade_fcs002_val.csv (1,024-px long side). Higher FADE = foggier.
Run in WSL: ~/dehaze_bench/venv/bin/python make_fade_pairs.py"""
import csv
import glob
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

import style as S

PROJ = Path("/path/to/repo")
H = Path.home() / "dehaze_bench"
RES = PROJ / "benchmark/results"
ASPECT = 16 / 9


def rd(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def one(pattern, exclude=None):
    hits = sorted(p for p in glob.glob(str(pattern)) if not (exclude and exclude in p))
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


def crop(im):
    w, h = im.size
    if w / h > ASPECT:
        nw = int(h * ASPECT); x = (w - nw) // 2
        return im.crop((x, 0, x + nw, h))
    nh = int(w / ASPECT); y = (h - nh) // 2
    return im.crop((0, y, w, y + nh))


clear = {r["stem"]: float(r["fade"]) for r in rd(RES / "clear_frames_fade.csv")}
acdc = {r["stem"]: float(r["fade"]) for r in rd(RES / "acdc_fog_fade_proxy.csv") if r["split"] == "eval"}
rtts = {r["stem"]: float(r["fade"]) for r in rd(RES / "rtts_test_fade.csv")}
fcs = {r["stem"]: float(r["fade"]) for r in rd(S.DATA / "fade_fcs002_val.csv")}

panels = [
    (one(H / "acdc/rgb_anon/fog/*_ref/*/GOPR0479_frame_000406_rgb_ref_anon.png"),
     clear["GOPR0479_frame_000406_rgb_ref_anon"], "(a) Clear weather"),
    (one(H / "foggy_cs_native/leftImg8bit_foggy/val/*/frankfurt_000000_016005_leftImg8bit_foggy_beta_0.02.png"),
     fcs["frankfurt_000000_016005"], "(b) Foggy Cityscapes, densest"),
    (one(H / "acdc/rgb_anon/fog/*/*/GOPR0476_frame_001055_rgb_anon.png", exclude="_ref"),
     acdc["GOPR0476_frame_001055"], "(c) ACDC fog"),
    (one(PROJ / "RTTS/JPEGImages/MLS_Google_468.*"), rtts["MLS_Google_468"], "(d) RTTS haze"),
]
assert all(s < panels[0][1] for _, s, _ in panels[1:])

S.setup()
fig, axes = plt.subplots(1, 4, figsize=(S.COL2, S.COL2 / 4 / ASPECT * 1.22))
for ax, (path, score, title) in zip(axes, panels):
    im = crop(Image.open(path).convert("RGB"))
    im.thumbnail((900, 900))
    ax.imshow(im)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", pad=2)
    ax.text(0.03, 0.06, f"FADE {score:.2f}", transform=ax.transAxes, fontsize=7.5, fontweight="bold",
            color="white", bbox=dict(boxstyle="round,pad=0.25", fc=S.BLACK, ec="none", alpha=0.75))
    print(f"{title}: {Path(path).name} FADE {score:.4f}")
fig.subplots_adjust(left=0.003, right=0.997, top=0.86, bottom=0.01, wspace=0.03)
S.save(fig, "fig_fade_pairs")
