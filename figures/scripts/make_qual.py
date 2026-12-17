"""Qualitative figures from cached single-pass detections (RF-DETR-M, long side 2048, score > 0.5):
fig_qual_fcs, fig_qual_acdc, fig_qual_rtts_gt (ground truth only), fig_teaser, fig_extra_det_counts.
Reads only the few images that are drawn. Run in WSL: ~/dehaze_bench/venv/bin/python make_qual.py"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image

import paper_numbers as N
import style as S

S.setup()
D = S.DATA
PRED_C = S.ORANGE
GT_C = S.SKY
SHOW_W = 1280  # display width of the drawn images (pixels)


def load(name):
    return json.loads((D / name).read_text())


def draw(ax, im_info, cats, show_labels=True, gt_key="gt", crowd=True):
    im = Image.open(im_info["path"]).convert("RGB")
    W, H = im.size
    s = SHOW_W / W
    im = im.resize((SHOW_W, int(round(H * s))), Image.BILINEAR)
    ax.imshow(np.asarray(im))
    for g in im_info.get(gt_key, []):
        x1, y1, x2, y2 = [v * s for v in g[1:5]]
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=GT_C, lw=0.7, ls=(0, (2.5, 1.5))))
    if crowd:
        for g in im_info.get("crowd", []):
            x1, y1, x2, y2 = [v * s for v in g[1:5]]
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=GT_C, lw=0.5, ls=":"))
    for p in im_info.get("pred", []):
        c, sc = p[0], p[1]
        x1, y1, x2, y2 = [v * s for v in p[2:6]]
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=PRED_C, lw=0.9))
        if show_labels:
            ax.text(x1, y1 - 2, f"{cats[str(c)]} {sc:.2f}", fontsize=3.6, color="black", va="bottom",
                    bbox=dict(boxstyle="square,pad=0.08", fc=PRED_C, ec="none", alpha=0.85))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return W, H


def caption(info):
    fp = info["n_pred"] - info["n_tp"]
    return (f"found {info['n_tp']} of {info['n_gt']} labelled objects; "
            f"{fp} box{'es' if fp != 1 else ''} without a match")


def short_cap(info):
    fp = info["n_pred"] - info["n_tp"]
    return f"found {info['n_tp']} of {info['n_gt']} objects, {fp} unmatched box{'es' if fp != 1 else ''}"


LEGEND = [Line2D([0], [0], color=PRED_C, lw=1.2, label="RF-DETR-M detection (trained by us, one pass, score above 0.5)"),
          Line2D([0], [0], color=GT_C, lw=1.0, ls=(0, (2.5, 1.5)), label="Ground-truth box")]


def fig_grid(name, title_fn, note):
    q = load(name)
    imgs = q["images"][:4]
    fig, axs = plt.subplots(2, 2, figsize=(S.COL2, 4.25 if "fcs" in name else 4.6),
                            gridspec_kw=dict(wspace=0.03, hspace=0.16))
    for ax, info in zip(axs.flat, imgs):
        W, H = draw(ax, info, q["categories"])
        ax.set_title(f"{title_fn(info)}: {caption(info)}", fontsize=5.8, loc="left", pad=2)
        if "fcs" in name:
            assert (W, H) == (2048, 1024), (W, H)
    fig.legend(handles=LEGEND, loc="upper center", bbox_to_anchor=(0.5, 0.085), ncol=2, frameon=False, fontsize=6)
    fig.text(0.5, 0.04, note, ha="center", va="top", fontsize=5.4, color="#444444")
    return fig


def fig_qual_fcs():
    return fig_grid("qual_fcs.json", lambda i: f"{i['city'].capitalize()}",
                    "Foggy Cityscapes validation, densest fog. The detector never saw a fog image. Images drawn at random among\n"
                    "those with 6 to 15 labelled objects; a match needs 50% box overlap and the same class.")


def fig_qual_acdc():
    return fig_grid("qual_acdc.json", lambda i: "ACDC fog",
                    "ACDC fog validation (real fog). The detector never saw a fog image. Images drawn at random among those\n"
                    "with 6 to 15 labelled objects; dotted boxes are crowd regions, ignored in scoring.")


def draw_rtts(ax, show_labels=False):
    r = load("qual_rtts_gt.json")
    im = Image.open(r["path"]).convert("RGB")
    ax.imshow(np.asarray(im))
    for n, diff, x1, y1, x2, y2 in r["gt"]:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=GT_C, lw=0.8,
                               ls=":" if diff else (0, (2.5, 1.5))))
    for c, sc, x1, y1, x2, y2 in r.get("pred", []):
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=PRED_C, lw=0.9))
        if show_labels:
            ax.text(x1, y1 - 2, f"{r['categories'][str(c)]} {sc:.2f}", fontsize=3.6, color="black", va="bottom",
                    bbox=dict(boxstyle="square,pad=0.08", fc=PRED_C, ec="none", alpha=0.85))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return r


def fig_qual_rtts_gt():
    fig, ax = plt.subplots(figsize=(S.COL1, 2.4))
    r = draw_rtts(ax, show_labels=True)
    if "pred" in r:
        ax.set_title(f"RTTS (real haze): {caption(r)}", fontsize=5.6, loc="left")
        txt = ("Orange: RF-DETR-M detections (trained by us on synthetic fog, one pass, score above 0.5).\n"
               "Blue dashed: ground truth (dotted: marked difficult, ignored in scoring).")
    else:
        nd = sum(1 for g in r["gt"] if not g[1])
        ax.set_title(f"RTTS (real haze): {nd} labelled objects", fontsize=6, loc="left")
        txt = "Ground-truth boxes only (dotted: marked difficult)."
    fig.text(0.5, 0.02, txt, ha="center", va="top", fontsize=5.3, color="#444444")
    return fig


def fig_teaser():
    qf, qa = load("qual_fcs.json"), load("qual_acdc.json")
    fig = plt.figure(figsize=(S.COL2, 3.55))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.38, wspace=0.05)
    a0, a1, a2 = (fig.add_subplot(gs[0, k]) for k in range(3))
    i0 = max(qf["images"], key=lambda i: i["n_gt"])  # rule: the drawn image with the most labelled objects
    i1 = max(qa["images"], key=lambda i: i["n_gt"])
    draw(a0, i0, qf["categories"], show_labels=False)
    # panel titles name the benchmark only; the per-image counts are in the supplementary example figures
    a0.set_title("Foggy Cityscapes (synthetic fog)", fontsize=5.6, loc="left")
    draw(a1, i1, qa["categories"], show_labels=False)
    a1.set_title("ACDC (real fog)", fontsize=5.6, loc="left")
    draw_rtts(a2)
    a2.set_title("RTTS (real haze)", fontsize=5.6, loc="left")
    a2.set_anchor("N"); a0.set_anchor("N"); a1.set_anchor("N")
    # compact bar summary
    ax = fig.add_subplot(gs[1, :])
    o = N.OURS
    groups = [
        ("Foggy Cityscapes, densest fog", [("Best domain\nadaptation\n(DA-F2F)", N.BEST_DA["fcs"], "da"),
                                           ("RF-DETR-M,\none pass", o["M"][0][1], "ours"),
                                           ("RF-DETR\nensemble", o["ML"][0][1], "ours_tta")]),
        ("ACDC, real fog", [("Best domain\nadaptation\n(HieraJEPA)", N.BEST_DA["acdc"], "da"),
                            ("Best\npublished\n(CO-DETR)", N.BEST_ANY["acdc"], "src"),
                            ("RF-DETR-M,\none pass", o["M"][0][2], "ours"),
                            ("RF-DETR\nensemble", o["ML"][0][2], "ours_tta")]),
        ("RTTS, real haze", [("Best joint\ndehazing and\ndetection\n(TogetherNet)", N.BEST_DA["rtts"], "joint"),
                             ("RF-DETR-M,\none pass", N.RTTS_OURS["M_576"][0], "ours"),
                             ("RF-DETR\nensemble", N.RTTS_OURS["ML"][0], "ours_tta")]),
    ]
    x = 0; ticks = []; tl = []; centers = []
    for g, bars in groups:
        start = x
        for lab, v, p in bars:
            face, hatch, _ = S.PROTO[p]
            ax.bar(x, v, 0.8, color=face, hatch=hatch, edgecolor="black", lw=0.5)
            ax.text(x, v + 1, f"{v:.2f}" if p.startswith("ours") else f"{v:g}", ha="center", fontsize=5.6,
                    fontweight="bold" if p.startswith("ours") else "normal")
            ticks.append(x); tl.append(lab); x += 1
        centers.append(((start + x - 1) / 2, g))
        x += 0.8
    ax.set_xticks(ticks); ax.set_xticklabels(tl, fontsize=5.0)
    ax.set_ylim(40, 90)
    ax.set_ylabel("AP50 (%), axis\nstarts at 40")
    for c, g in centers:
        ax.text(c, 88, g, ha="center", va="top", fontsize=6.2, fontweight="bold")
    fig.legend(handles=LEGEND[:1] + [LEGEND[1]], loc="upper center", bbox_to_anchor=(0.5, 0.545), ncol=2, frameon=False,
               fontsize=5.6)
    fig.text(0.5, -0.04, "Cityscapes RF-DETR runs: no fog image in training or selection. "
                         "RTTS runs: trained on synthetic fog (VOC-FOG), like TogetherNet.",
             ha="center", fontsize=5.3, color="#444444")
    return fig


def fig_det_counts():
    fig, axs = plt.subplots(1, 3, figsize=(S.COL2, 2.2), gridspec_kw=dict(wspace=0.35))
    for ax, name, lab, c in [(axs[0], "qual_fcs.json", "Foggy Cityscapes (500 images)", S.BLUE),
                             (axs[1], "qual_acdc.json", "ACDC fog (100 images)", S.VERMIL)]:
        st = load(name)["stats"].values()
        g = np.array([s["n_gt"] for s in st]); p = np.array([s["n_pred"] for s in st])
        tp = np.array([s["n_tp"] for s in st])
        m = max(g.max(), p.max()) + 2
        ax.scatter(g, p, s=6, color=c, alpha=0.6, edgecolor="none")
        ax.plot([0, m], [0, m], color="black", lw=0.6, ls="--")
        ax.set_xlim(0, m); ax.set_ylim(0, m)
        ax.set_xlabel("Labelled objects per image")
        ax.set_ylabel("RF-DETR boxes per image (score above 0.5)")
        ax.set_title(lab, loc="left", fontweight="bold", fontsize=6.4)
        rec = tp.sum() / max(g.sum(), 1) * 100
        prec = tp.sum() / max(p.sum(), 1) * 100
        ax.text(0.03, 0.97, f"found {tp.sum()} of {g.sum()} objects ({rec:.1f}%)\n"
                            f"{prec:.1f}% of the boxes match an object", transform=ax.transAxes, fontsize=5.2, va="top")
        r = (tp / np.maximum(g, 1) * 100)[g > 0]
        axs[2].hist(r, bins=np.linspace(0, 100, 11), weights=np.full(len(r), 100.0 / len(r)),
                    histtype="step", lw=1.1, color=c, label=lab.split(" (")[0])
    axs[2].set_xlabel("Objects found per image (%)")
    axs[2].set_ylabel("Share of images (%)")
    axs[2].set_title("Per-image recall at score 0.5", loc="left", fontweight="bold", fontsize=6.4)
    axs[2].legend(frameon=False, fontsize=5.4, loc="upper left")
    fig.text(0.5, -0.08, "RF-DETR-M, one pass at full size, trained on clear images only. A match needs 50% box overlap and "
                         "the same class. Dashed line: as many boxes as labelled objects.", ha="center", fontsize=5.3,
             color="#444444")
    return fig


if __name__ == "__main__":
    S.save(fig_qual_fcs(), "fig_qual_fcs")
    S.save(fig_qual_acdc(), "fig_qual_acdc")
    S.save(fig_qual_rtts_gt(), "fig_qual_rtts_gt")
    S.save(fig_teaser(), "fig_teaser")
    S.save(fig_det_counts(), "fig_extra_det_counts")
