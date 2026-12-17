"""Benchmark bar charts (ours vs verified literature) + extra summary charts.
Outputs: fig_bars_fcs, fig_bars_acdc, fig_bars_rtts, fig_bars_all (three panels side by side),
         fig_extra_gap, fig_extra_timeline, fig_extra_dehaze_front.
Run in WSL: ~/dehaze_bench/venv/bin/python make_bars.py"""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import paper_numbers as N
import style as S

S.setup()


SHORT = {  # long literature labels -> compact labels; '*' = result reported inside another paper
    "SSDA-YOLO (reported by GCHQ)": "SSDA-YOLO*",
    "Source only (reported by GCHQ)": "Clear images only*",
    "Oracle (reported by GCHQ)": "Oracle*",
    "CO-DETR + frozen DINOv3 (reported by HieraJEPA)": "CO-DETR + DINOv3*",
    "Source only (reported by HieraJEPA)": "Clear images only*",
    "Oracle (reported by HieraJEPA)": "Oracle*",
    "FogTTA (test-time adaptation)": "FogTTA†",
    "Source only (reported by FogTTA)": "Clear images only*†",
    "He et al. (diffusion-guided)": "He et al.",
    "He et al., clear images only": "He et al., clear only",
    "ViT-L, clear images only (reported by ALDI)": "Clear images only*",
    "DINO Teacher (reported by HieraJEPA)": "DINO Teacher*",
    "SLE labeller (preprint)": "SLE labeller",
    "SLE-T (preprint)": "SLE-T",
    "YOLOv7 (reported by GCHQ)": "Clear images only*",
}
SUB = {
    "YOLOv7, Foggy Cityscapes labels": "YOLOv7, fog labels",
    "Faster R-CNN, Cityscapes + ACDC fog labels": "Faster R-CNN, + fog labels",
    "CO-DETR, ViT-H+": "frozen ViT-H+ backbone",
}


def lit(rows, keep):
    out = [dict(label=SHORT.get(a, a), sub=SUB.get(b, b), v=v, p=p) for a, b, p, v, _, _ in rows if p in keep]
    order = {k: i for i, k in enumerate(keep)}
    return sorted(out, key=lambda r: (order[r["p"]], -r["v"]))


def ours_rows(k):
    o = N.OURS
    return [
        dict(label="RF-DETR M + L ensemble", sub="16 test passes", v=o["ML"][0][k], p="ours_tta", bold=True),
        dict(label="RF-DETR-L (trained by us)", sub="8 test passes", v=o["L_tta"][0][k], p="ours_tta", bold=True),
        dict(label="RF-DETR-M (trained by us)", sub="8 test passes", v=o["M_tta"][0][k], p="ours_tta", bold=True),
        dict(label="RF-DETR-L (trained by us)", sub="single pass", v=o["L"][0][k], p="ours", bold=True),
        dict(label="RF-DETR-M (trained by us)", sub="single pass", v=o["M"][0][k], p="ours", bold=True),
    ]


def rows_fcs():
    r = ours_rows(1) + lit(N.LIT_FCS, ("da", "src"))
    r.append(dict(sep="With fog labels (reference)"))
    r.append(dict(label="RF-DETR-M (trained by us)", sub="fine-tuned, fog labels", v=N.OURS_INDOMAIN["fcs_ft_on_fcs"][0],
                  p="indomain", bold=True))
    r += lit(N.LIT_FCS, ("indomain",))
    r.append(dict(sep="Other protocol: 3 fog levels, 1,500 images"))
    for a, b, p, v, _, _ in N.LIT_FCS_POOLED:
        r.append(dict(label=SHORT.get(a, a), sub=SUB.get(b, b), v=v, p="other", edge=S.PROTO[p][0]))
    r.append(dict(label="RF-DETR M + L ensemble", sub="16 test passes", v=N.OURS_FCS_POOLED["ML"][0], p="other",
                  edge=S.PROTO["ours"][0], bold=True))
    r.append(dict(label="RF-DETR-M (trained by us)", sub="single pass", v=N.OURS_FCS_POOLED["M"][0], p="other",
                  edge=S.PROTO["ours"][0], bold=True))
    return r


def rows_acdc():
    r = ours_rows(2) + lit(N.LIT_ACDC, ("da", "src"))
    r.append(dict(sep="With fog labels (reference)"))
    r += lit(N.LIT_ACDC, ("indomain",))
    r.append(dict(label="RF-DETR-M (trained by us)", sub="fine-tuned, ACDC fog labels",
                  v=N.OURS_INDOMAIN["acdc_ft_on_acdc"][0], p="indomain", bold=True))
    r.append(dict(label="RF-DETR-M (trained by us)", sub="fine-tuned, synthetic fog labels",
                  v=N.OURS_INDOMAIN["fcs_ft_on_acdc"][0], p="indomain", bold=True))
    return r


def rows_rtts():
    r = [dict(label="RF-DETR-M (trained by us)", sub="8 test passes", v=N.RTTS_OURS["M_tta"][0], p="ours_syn_tta", bold=True),
         dict(label="RF-DETR-M (trained by us)", sub="single pass, 576 px", v=N.RTTS_OURS["M_576"][0], p="ours_syn", bold=True)]
    r += lit(N.LIT_RTTS, ("joint",))
    r.append(dict(sep="Other training data (not ranked)"))
    r += [dict(label=SHORT.get(a, a), sub=b, v=v, p="other", edge=S.GREEN if "C2FX" in a else S.ORANGE)
          for a, b, p, v, _, _ in N.LIT_RTTS if p == "other"]
    return r


def n_units(rows):
    return sum(1.6 if "sep" in r else 1 for r in rows)


def hbar(ax, rows, x0, x1, bar, bar_text, title=None, units=None, xlabel=True):
    y = 0
    ys, labels = [], []
    for r in rows:
        if "sep" in r:
            ax.axhline(y - 0.3, color=S.LIGHT, lw=0.6)
            ax.text(x0 + 0.3, y + 0.15, r["sep"], fontsize=5.4, style="italic", color="#555555", va="center")
            y += 0.6 + 0.4
            continue
        face, hatch, _ = S.PROTO[r["p"]]
        edge = r.get("edge", "black" if r["p"] != "other" else S.GREY)
        ax.barh(y, r["v"] - x0, left=x0, height=0.7, color=face, hatch=hatch, edgecolor=edge, lw=0.6,
                ls="--" if r["p"] == "other" else "-")
        txt = f"{r['v']:.2f}" if r.get("bold") else f"{r['v']:g}"
        ax.text(r["v"] + 0.3, y, txt, va="center", fontsize=5.8, fontweight="bold" if r.get("bold") else "normal")
        ys.append(y)
        labels.append((r["label"], r["sub"], r.get("bold", False)))
        y += 1
    ax.set_ylim((units if units else y) - 0.45, -0.6)
    ax.set_xlim(x0, x1)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{a}\n{b}" for a, b, _ in labels], fontsize=5.6, linespacing=0.95)
    for t, (_, _, b) in zip(ax.get_yticklabels(), labels):
        if b:
            t.set_fontweight("bold")
    ax.axvline(bar, color=S.VERMIL, ls="--", lw=0.9, zorder=0)
    ax.text(bar, 1.005, bar_text, color=S.VERMIL, fontsize=5.4, ha="center", va="bottom",
            transform=ax.get_xaxis_transform())
    if xlabel:
        ax.set_xlabel(f"AP50 (%), axis starts at {x0}")
    ax.tick_params(axis="y", length=0, pad=2)
    if title:
        ax.set_title(title, loc="left", fontweight="bold", pad=15, linespacing=1.0)


LEG = {
    "ours": "RF-DETR trained by us, single pass",
    "ours_tta": "RF-DETR trained by us, test-time augmentation / ensemble",
    "da": "Domain adaptation (unlabeled fog images)",
    "joint": "Joint dehazing and detection",
    "src": "Published, clear images only",
    "indomain": "Uses fog labels (reference only)",
    "other": "Other protocol (not ranked)",
}


def legend(fig, keys, ncol=2, y=0.0, x=0.5, loc="upper center", fontsize=5.6):
    h = []
    for k in keys:
        face, hatch, _ = S.PROTO[k]
        h.append(Patch(facecolor=face, hatch=hatch, edgecolor="black" if k != "other" else S.GREY,
                       ls="--" if k == "other" else "-", lw=0.6, label=LEG[k]))
    fig.legend(handles=h, loc=loc, bbox_to_anchor=(x, y), ncol=ncol, frameon=False,
               handlelength=1.5, columnspacing=0.8, fontsize=fontsize)


def note(fig, text, y, x=0.5, ha="center"):
    fig.text(x, y, text, ha=ha, va="top", fontsize=5.3, color="#444444")


DEF_AP = "AP50: average precision at 50% box overlap (VOC rule), in percent."


def fig_fcs():
    fig, ax = plt.subplots(figsize=(S.COL1 * 0.55, 5.6))
    hbar(ax, rows_fcs(), 40, 80, N.BEST_DA["fcs"], "best domain adaptation 60.5",
         "Foggy Cityscapes, densest fog (500 images)")
    legend(fig, ["ours", "ours_tta", "da", "src", "indomain", "other"], y=0.02, x=0.25)
    note(fig, DEF_AP + "\n* reported inside another paper. † fog density not stated. Our clear-image RF-DETR runs never see a fog image.",
         -0.06, x=0.25)
    return fig


def fig_acdc():
    fig, ax = plt.subplots(figsize=(S.COL1 * 0.55, 4.2))
    hbar(ax, rows_acdc(), 60, 86, N.BEST_ANY["acdc"], "best published 73.7",
         "ACDC, real fog (100 validation images)")
    ax.axvline(N.BEST_DA["acdc"], color=S.ORANGE, ls=":", lw=1.0, zorder=0)
    legend(fig, ["ours", "ours_tta", "da", "src", "indomain"], y=0.02, x=0.25)
    note(fig, DEF_AP + "\nDotted orange line: best domain adaptation (HieraJEPA, 70.5). * reported in the HieraJEPA paper.",
         -0.09, x=0.25)
    return fig


def fig_rtts():
    fig, ax = plt.subplots(figsize=(S.COL1 * 0.55, 2.3))
    hbar(ax, rows_rtts(), 45, 80, N.BEST_DA["rtts"], "best joint method 61.55", "RTTS, real haze (4,322 images)")
    h = [Patch(facecolor=S.BLUE, edgecolor="black", lw=0.6, label="RF-DETR trained by us, single pass"),
         Patch(facecolor=S.GREEN, edgecolor="black", lw=0.6, label="Joint dehazing and detection"),
         Patch(facecolor="white", hatch="...", edgecolor=S.GREY, ls="--", lw=0.6, label="Other protocol (not ranked)")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.25, -0.13), ncol=2, frameon=False, fontsize=5.6,
               handlelength=1.5, columnspacing=0.8)
    note(fig, DEF_AP + "\nAll ranked rows train on the same synthetic fog images (VOC-FOG) and test on all of RTTS.", -0.36, x=0.25)
    return fig


def fig_all():
    rf, ra, rr = rows_fcs(), rows_acdc(), rows_rtts()
    u = max(n_units(rf), n_units(ra))
    ur = n_units(rr) + 1.2
    fig = plt.figure(figsize=(6.4, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[ur, u - ur], wspace=1.15, hspace=0.75)
    a0, a1, a2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[0, 2])
    hbar(a0, rf, 40, 80, N.BEST_DA["fcs"], "best domain adaptation 60.5", "(a) Foggy Cityscapes\n(synthetic, densest fog)",
         units=u)
    hbar(a1, ra, 60, 86, N.BEST_ANY["acdc"], "best published 73.7", "(b) ACDC\n(real fog)", units=u)
    a1.axvline(N.BEST_DA["acdc"], color=S.ORANGE, ls=":", lw=1.0, zorder=0)
    hbar(a2, rr, 45, 80, N.BEST_DA["rtts"], "best joint method 61.55", "(c) RTTS\n(real haze)")
    legend(fig, ["ours", "ours_tta", "da", "joint", "src", "indomain", "other"], ncol=1, x=0.70, y=0.50,
           loc="upper left", fontsize=5.6)
    note(fig, "AP50: average precision at 50% box overlap\n(VOC rule), in percent.\n"
              "* reported inside another paper.\n† fog density not stated.\n"
              "Dotted orange line in (b): best domain\nadaptation (70.5).\n"
              "RTTS rows train on synthetic fog (VOC-FOG);\nevery other RF-DETR row never sees a fog image.", 0.19, x=0.70,
         ha="left")
    return fig


def fig_gap():
    """Gap of our rows to the best domain-adaptation / joint row of each benchmark (same protocol)."""
    o = N.OURS
    data = [
        ("Foggy Cityscapes\n(dense synthetic fog)", N.BEST_DA["fcs"], [("single pass, M", o["M"][0][1]),
                                                                       ("best: ensemble M + L", o["ML"][0][1])]),
        ("ACDC\n(real fog)", N.BEST_DA["acdc"], [("single pass, M", o["M"][0][2]), ("best: ensemble M + L", o["ML"][0][2])]),
        ("RTTS\n(real haze)", N.BEST_DA["rtts"], [("single pass, M", N.RTTS_OURS["M_576"][0]),
                                                  ("best: M + 8 test passes", N.RTTS_OURS["M_tta"][0])]),
    ]
    fig, ax = plt.subplots(figsize=(S.COL1, 2.2))
    y = 0; ys = []; labs = []
    for name, bar, rr in data:
        for k, (lab, v) in enumerate(rr):
            g = v - bar
            ax.barh(y, g, color=S.BLUE if k == 0 else S.SKY, hatch="" if k == 0 else "////", edgecolor="black", lw=0.6)
            ax.text(g + (0.25 if g >= 0 else -0.25), y, f"{g:+.2f}", va="center", ha="left" if g >= 0 else "right",
                    fontsize=6, fontweight="bold")
            ys.append(y); labs.append(f"{name.splitlines()[0]}: {lab}")
            y += 1
        y += 0.5
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(ys); ax.set_yticklabels(labs, fontsize=6)
    ax.set_ylim(y - 0.9, -1.0)
    ax.set_xlim(-6, 13.5)
    ax.set_xlabel("RF-DETR (trained by us) AP50 minus the best domain-adaptation or\njoint dehazing-detection result (points)")
    ax.tick_params(axis="y", length=0)
    ax.set_title("Gap to the best method that adapts to fog", loc="left", fontweight="bold")
    ax.text(0.3, -0.55, "right of zero: ours is better →", fontsize=5.6, color="#444444", va="bottom")
    return fig


def fig_timeline():
    """Year of publication vs AP50 for the literature rows, with ours (2026)."""
    fig, axs = plt.subplots(1, 3, figsize=(S.COL2, 3.0), gridspec_kw=dict(wspace=0.45))
    sets = [
        ("(a) Foggy Cityscapes, densest fog", [r for r in N.LIT_FCS if r[2] in ("da", "src")],
         [("RF-DETR, single", N.OURS["M"][0][1], "ours"), ("RF-DETR, ensemble", N.OURS["ML"][0][1], "ours_tta")], (44, 64)),
        ("(b) ACDC, real fog", [r for r in N.LIT_ACDC if r[2] in ("da", "src")],
         [("RF-DETR, single", N.OURS["M"][0][2], "ours"), ("RF-DETR, ensemble", N.OURS["ML"][0][2], "ours_tta")], (60, 85)),
        ("(c) RTTS, real haze", [r for r in N.LIT_RTTS if r[2] == "joint"],
         [("RF-DETR, single", N.RTTS_OURS["M_576"][0], "ours"), ("RF-DETR, TTA", N.RTTS_OURS["M_tta"][0], "ours_tta")],
         (55, 79)),
    ]
    for ax, (title, lit, ours, yl) in zip(axs, sets):
        for lab, det, p, v, yr, _ in lit:
            ax.scatter(yr, v, s=20, color=S.PROTO[p][0], edgecolor="black", lw=0.5, zorder=3)
            short = SHORT.get(lab, lab)
            sub = SUB.get(det, det)
            txt = f"{short} ({sub})" if len(sub) <= 12 and "*" not in short else short
            left = yr >= 2026
            ax.annotate(txt, (yr, v), xytext=(-4 if left else 4, 0), textcoords="offset points",
                        fontsize=4.7, va="center", ha="right" if left else "left", color="#333333")
        for k, (lab, v, p) in enumerate(ours):
            ax.scatter(2027.6, v, s=34, marker="D", color=S.PROTO[p][0], edgecolor="black", lw=0.6, zorder=4,
                       hatch=S.PROTO[p][1])
            ax.annotate(f"{lab}\n{v:.2f}", (2027.6, v), xytext=(5, 0), textcoords="offset points", fontsize=5,
                        ha="left", va="center", fontweight="bold")
        ax.set_xlim(2021.6, 2030.2)
        ax.set_ylim(*yl)
        ax.set_xticks(range(2022, 2027, 2))
        ax.set_title(title, loc="left", fontsize=6.8, fontweight="bold")
        ax.set_xlabel("Year of publication")
    axs[0].set_ylabel("AP50 (%)")
    h = [Patch(facecolor=S.ORANGE, edgecolor="black", label="Domain adaptation"),
         Patch(facecolor=S.GREEN, edgecolor="black", label="Joint dehazing and detection"),
         Patch(facecolor=S.GREY, edgecolor="black", label="Published, clear images only"),
         Patch(facecolor=S.BLUE, edgecolor="black", label="RF-DETR trained by us, single pass"),
         Patch(facecolor=S.SKY, hatch="////", edgecolor="black", label="RF-DETR trained by us, ensemble with test-time augmentation")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.0), ncol=3, frameon=False)
    fig.text(0.5, -0.13, "* row reported inside another paper (GCHQ or HieraJEPA). AP50: average precision at 50% box "
                        "overlap. Same protocol within each panel.", ha="center", fontsize=5.6, color="#444444")
    return fig


def fig_dehaze_front():
    fig, axs = plt.subplots(1, 2, figsize=(S.COL2, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.08),
                            sharey=True)
    rows = N.DEHAZE_FRONT
    names = [r[0].replace("CLAHE contrast enhancement", "Contrast-limited histogram\nequalization (CLAHE)") for r in rows]
    for i, (n, d, lo, hi, ms) in enumerate(rows):
        ours = "ours" in n
        c = S.BLUE if ours else S.GREY
        axs[0].errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=c, ms=3.5, capsize=2, lw=0.9,
                        mec="black", mew=0.4)
        axs[1].barh(i, ms, color=c, edgecolor="black", lw=0.5)
        axs[1].text(ms * 1.15, i, f"{ms:g} ms", va="center", fontsize=5.6)
    axs[0].axvline(0, color="black", lw=0.8)
    axs[0].set_yticks(range(len(rows)))
    axs[0].set_yticklabels(names, fontsize=5.8)
    for t, n in zip(axs[0].get_yticklabels(), names):
        if "ours" in n:
            t.set_fontweight("bold")
    axs[0].invert_yaxis()
    axs[0].set_xlabel("Change in detection accuracy against the raw foggy image\n(mAP at 50% overlap, points, "
                      "with 95% confidence interval)")
    axs[0].set_title("(a) Dehazing in front of a fixed detector", loc="left", fontweight="bold")
    axs[1].set_xscale("log")
    axs[1].set_xlim(1, 40000)
    axs[1].set_xlabel("Dehazing time per frame (ms, log scale)")
    axs[1].set_title("(b) Cost", loc="left", fontweight="bold")
    axs[1].tick_params(axis="y", length=0)
    fig.text(0.5, -0.14, "Detector: YOLO26-m trained on raw RTTS images; RTTS test split, 649 images; difficult boxes kept.\n"
                         "Confidence intervals from a paired image-level bootstrap (2,000 resamples).",
             ha="center", fontsize=5.6, color="#444444")
    return fig


if __name__ == "__main__":
    S.save(fig_fcs(), "fig_bars_fcs")
    S.save(fig_acdc(), "fig_bars_acdc")
    S.save(fig_rtts(), "fig_bars_rtts")
    S.save(fig_all(), "fig_bars_all")
    S.save(fig_gap(), "fig_extra_gap")
    S.save(fig_timeline(), "fig_extra_timeline")
    S.save(fig_dehaze_front(), "fig_extra_dehaze_front")
