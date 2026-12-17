"""Analysis figures: fig_when, fig_resolution, fig_tta, fig_curves, fig_perclass, fig_extra_perclass_gain.
Run in WSL: ~/dehaze_bench/venv/bin/python make_analysis.py   (needs ../data from collect_data.py)"""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import paper_numbers as N
import style as S

S.setup()
D = S.DATA
SETS = ["Clear Cityscapes\n(validation)", "Foggy Cityscapes\n(synthetic, densest fog)", "ACDC\n(real fog)"]
SET_C = [S.GREY, S.BLUE, S.VERMIL]
SET_M = ["o", "s", "^"]


def jl(name):
    return json.loads((D / name).read_text())


# ------------------------------------------------------------------ fig_when
STEPS = [
    ("M_576_best", "M, 576 px train,\n576 px test"),
    ("M_576_n2048", "M, 576 px train,\nfull-size test"),
    ("M", "M, fine-tuned\nat full size"),
    ("L", "L, full size,\none pass"),
    ("M_tta", "M, 8\ntest passes"),
    ("L_tta", "L, 8\ntest passes"),
    ("ML", "M + L, 16\ntest passes"),
]


def fig_when():
    fig = plt.figure(figsize=(6.5, 3.0))
    ax = fig.add_subplot(111)
    x = np.arange(len(STEPS))
    ax.axvspan(3.5, 6.5, color="#F2F2F2", zorder=0)
    ax.text(5.0, 66.5, "several test passes\n(accuracy settings)", ha="center", va="center", fontsize=5.6, color="#555555")
    ax.text(1.5, 85.2, "one test pass\n(speed setting)", ha="center", va="top", fontsize=5.6, color="#555555")
    for k in range(3):
        ys = [N.OURS[s][0][k] for s, _ in STEPS]
        xs = [i for i, v in enumerate(ys) if v is not None]
        vs = [v for v in ys if v is not None]
        ax.plot(xs, vs, marker=SET_M[k], color=SET_C[k], lw=1.1, ms=4, mec="black", mew=0.4,
                label=SETS[k].replace("\n", " "))
        for xi, v in zip(xs, vs):
            off = (0, 5 if k == 2 else -9)
            if xi == 2 and k == 0:
                off = (0, 5)
            if xi == 2 and k == 2:
                off = (13, -3)
            ax.annotate(f"{v:.2f}", (xi, v), xytext=off, textcoords="offset points",
                        ha="center", fontsize=4.8, color=SET_C[k])
    ax.axhline(N.BEST_DA["fcs"], color=S.BLUE, ls="--", lw=0.8)
    ax.text(0.55, N.BEST_DA["fcs"] + 0.4, "best domain adaptation on Foggy Cityscapes (59.5)", fontsize=5.2,
            color=S.BLUE, va="bottom")
    ax.axhline(N.BEST_DA["acdc"], color=S.VERMIL, ls=":", lw=0.9)
    ax.text(6.35, N.BEST_DA["acdc"] - 0.4, "best domain adaptation on ACDC (70.5)", fontsize=5.2, color=S.VERMIL,
            va="top", ha="right")
    ax.axhline(N.BEST_ANY["acdc"], color=S.VERMIL, ls="--", lw=0.8)
    ax.text(6.35, N.BEST_ANY["acdc"] + 0.4, "best published on ACDC (73.7)", fontsize=5.2, color=S.VERMIL,
            va="bottom", ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(", ", ",\n", 1) if s.startswith("M, 576") else s for _, s in STEPS], fontsize=4.9)
    ax.set_xlim(-0.4, 6.4)
    ax.set_ylim(40, 86)
    ax.set_ylabel("AP50 (%)")
    ax.set_title("Accuracy step by step", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=5.6)

    fig.text(0.01, -0.07, "AP50 in percent. Full size: native 2048x1024 pixels. "
                          "M and L: RF-DETR-M and RF-DETR-L.", fontsize=5.3, color="#444444", va="top")
    return fig


# ------------------------------------------------------------------ fig_resolution
def fig_resolution():
    """AP50 against the test long side for clear validation, Foggy Cityscapes and ACDC fog."""
    # Every panel spans the same 10.5 AP50 points, so the size of an effect reads the same in each panel. Dashed orange line in (c): best domain adaptation on ACDC (70.5).
    ps = jl("per_scale.json")
    fig, axs = plt.subplots(1, 3, figsize=(S.COL2 * 0.8, 2.25), gridspec_kw=dict(wspace=0.38))
    sizes = [1792, 2048, 2304, 2560]
    SPAN = 10.5
    for ax, (key, title) in zip(axs, [("clean", "(a) Clear validation"),
                                      ("fcs", "(b) Foggy Cityscapes"),
                                      ("acdc", "(c) ACDC, real fog")]):
        allv = []
        for tag, lab, c, m in [("tta_m", "RF-DETR-M", S.BLUE, "o"), ("tta_l", "RF-DETR-L", S.ORANGE, "D")]:
            vs = [ps[f"{tag}/{key}/n{s}"] for s in sizes]
            allv += vs
            ax.plot(sizes, vs, marker=m, color=c, lw=1, ms=3.5, mec="black", mew=0.4, label=lab, ls="-")
        mid = (min(allv) + max(allv)) / 2
        lo = mid - SPAN / 2
        if key == "acdc":  # show the best DA line (70.5) inside the panel
            lo = N.BEST_DA["acdc"] - 0.5
            ax.axhline(N.BEST_DA["acdc"], color=S.VERMIL, ls=":", lw=0.9, zorder=0)
            ax.text(2560, N.BEST_DA["acdc"] + 0.15, "best domain adaptation (70.5)", fontsize=4.8, color=S.VERMIL,
                    ha="right", va="bottom")
        assert lo <= min(allv) and max(allv) <= lo + SPAN, key
        ax.set_ylim(lo, lo + SPAN)
        ax.axvline(2048, color=S.LIGHT, lw=0.8, zorder=0)
        ax.set_xticks(sizes)
        ax.set_xticklabels(["1792", "2048", "2304", "2560"], fontsize=5.4)
        ax.set_xlabel("Test long side (pixels)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=6.6)
    axs[0].set_ylabel("AP50 (%)")
    axs[0].legend(frameon=False, fontsize=5, loc="lower right")
    fig.text(0.01, -0.1, "Models fine-tuned at full size, one test pass, native 2:1 aspect ratio. Grey line: the native size "
                         "(2048) of the single-pass rows.",
             fontsize=5.2, color="#444444", va="top")
    return fig


# ------------------------------------------------------------------ fig_tta
def fig_tta():
    fig = plt.figure(figsize=(S.COL2, 3.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.95, wspace=0.28)
    o = N.OURS
    kinds = [("Single pass", S.BLUE, ""), ("8 passes, classic box-fusion score", S.GREY, ""),
             ("8 or 16 passes, per-pass score", S.SKY, "////")]
    for k in range(3):
        ax = fig.add_subplot(gs[0, k])
        groups = [("RF-DETR-M", [o["M"][0][k], o["M_tta_classic"][0][k], o["M_tta"][0][k]]),
                  ("RF-DETR-L", [o["L"][0][k], o["L_tta_classic"][0][k], o["L_tta"][0][k]]),
                  ("Ensemble\nM + L", [None, None, o["ML"][0][k]])]
        for g, (gl, vals) in enumerate(groups):
            for j, v in enumerate(vals):
                if v is None:
                    continue
                xx = g + (j - 1) * 0.27
                ax.bar(xx, v, width=0.25, color=kinds[j][1], hatch=kinds[j][2], edgecolor="black", lw=0.5)
                ax.text(xx, v + 0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=4.5, rotation=90)
        lo = [70, 52, 68][k]
        ax.set_ylim(lo, [83, 63, 85][k])
        ax.set_xticks(range(3))
        ax.set_xticklabels([g for g, _ in groups], fontsize=5.6)
        ax.set_title(f"({'abc'[k]}) {SETS[k]}", loc="left", fontweight="bold", fontsize=6.4)
        if k == 0:
            ax.set_ylabel("AP50 (%)")
    fig.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="black", lw=0.5, label=l) for l, c, h in kinds],
               loc="upper center", bbox_to_anchor=(0.5, 0.545), ncol=3, frameon=False, fontsize=5.8)
    # (d) pass-set selection on clear validation
    ax = fig.add_subplot(gs[1, :])
    sel = {"M": jl("tta_m__clean_select_pmax0.55.json"), "L": jl("tta_l__clean_select_pmax0.55.json")}
    for m, c, mk in [("M", S.BLUE, "o"), ("L", S.ORANGE, "D")]:
        assert [d["combo"] for d in sel[m]] == N.COMBOS
        ax.plot(range(10), [d["voc_ap50"] for d in sel[m]], marker=mk, color=c, lw=1.1, ms=3.5, mec="black", mew=0.4,
                label=f"RF-DETR-{m}, per-pass score")
        ax.plot(range(10), N.CLASSIC_SELECT[m], marker=mk, color=c, lw=1.0, ms=3.5, ls="--", mfc="white",
                label=f"RF-DETR-{m}, classic score")
    lab = []
    for cmb in N.COMBOS:
        p = cmb.split("+")
        sizes = sorted({int(q.strip("nf")) for q in p})
        mir = any(q.endswith("f") for q in p)
        s = ", ".join(map(str, sizes)) if len(sizes) < 3 else f"{sizes[0]} to {sizes[-1]}"
        lab.append(f"{s}\n{'+ mirror' if mir else 'no mirror'}\n({len(p)} pass{'es' if len(p) > 1 else ''})")
    ax.set_xticks(range(10))
    ax.set_xticklabels(lab, fontsize=4.9)
    ax.set_ylabel("AP50 (%), clear validation")
    ax.set_xlabel("Set of test passes (image long side in pixels)")
    ax.annotate("selected", (9, sel["M"][9]["voc_ap50"]), xytext=(-30, 6), textcoords="offset points", fontsize=5.6,
                arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.legend(frameon=False, fontsize=5.4, ncol=2, loc="lower right")
    ax.set_title("(d) Choosing the passes on clear validation images: the per-pass score wins for every pass set",
                 loc="left", fontweight="bold", fontsize=6.6)
    fig.text(0.01, -0.06, "Box fusion: weighted box fusion (Solovyev et al.). Classic score: mean member score; per-pass "
                          "score: each pass votes once with its best box. (a)-(c): 300 boxes per image, except the classic "
                          "rows (1,000)\nand the clear-validation value of L + test-time augmentation (1,000). (d): 1,000 "
                          "boxes per image, overlap threshold 0.55. AP50: average precision at 50% box overlap. Bar axes in (a)-(c) do not "
                          "start at zero.",
             fontsize=5.2, color="#444444", va="top")
    return fig


# ------------------------------------------------------------------ fig_curves
def read_metrics(run):
    rows = [r for r in csv.DictReader(open(D / f"metrics__{run}.csv")) if r.get("val/mAP_50_95")]
    ep = np.array([int(r["epoch"]) for r in rows])
    ema50 = np.array([float(r["val/ema_mAP_50"]) for r in rows]) * 100
    reg50 = np.array([float(r["val/mAP_50"]) for r in rows]) * 100
    ema5095 = np.array([float(r["val/ema_mAP_50_95"]) for r in rows])
    reg5095 = np.array([float(r["val/mAP_50_95"]) for r in rows])
    best = int(ep[np.argmax(ema5095)]) if ema5095.max() >= reg5095.max() else int(ep[np.argmax(reg5095)])
    return ep, ema50, reg50, best


def fig_curves():
    fig, axs = plt.subplots(1, 3, figsize=(S.COL2, 2.35), gridspec_kw=dict(width_ratios=[1.2, 1.2, 0.9],
                                                                         wspace=0.38))
    ax = axs[0]
    for run, lab, c, m in [("rfdetr_cs_clean_native2048", "RF-DETR-M, full size (from the 576 px model)", S.BLUE, "o"),
                           ("rfdetr_L_cs_clean_native2048", "RF-DETR-L, full size (from COCO weights)", S.ORANGE, "D"),
                           ("rfdetr_cs_clean_src", "RF-DETR-M, 576 px (first stage)", S.GREY, ".")]:
        ep, ema, reg, best = read_metrics(run)
        ax.plot(ep + 1, ema, color=c, lw=1, marker=m, ms=2.5, label=lab)
        ax.scatter([best + 1], [ema[list(ep).index(best)]], s=45, facecolor="none", edgecolor="black", lw=0.9, zorder=5)
        print(run, "selected epoch", best + 1)
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("AP50 on clear validation (%)")
    ax.set_title("(a) Training on clear Cityscapes", loc="left", fontweight="bold", fontsize=6.6)
    ax.legend(frameon=False, fontsize=4.8, loc="lower right")
    ax.set_ylim(40, 80)
    ax = axs[1]
    ep, ema, reg, best = read_metrics("rfdetr_vocfog")
    ax.plot(ep + 1, ema, color=S.GREEN, lw=1.1, marker="o", ms=2.5, label="averaged weights (used)")
    ax.plot(ep + 1, reg, color=S.GREEN, lw=0.8, ls="--", alpha=0.8, label="raw weights")
    ax.scatter([best + 1], [ema[list(ep).index(best)]], s=45, facecolor="none", edgecolor="black", lw=0.9, zorder=5)
    ax.annotate("picked here", (best + 1, ema[list(ep).index(best)]), xytext=(10, 6), textcoords="offset points",
                fontsize=5.4, arrowprops=dict(arrowstyle="->", lw=0.6))
    print("vocfog selected epoch", best + 1)
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("AP50 on synthetic-fog test split (%)")
    ax.set_title("(b) Training on synthetic fog (VOC-FOG)", loc="left", fontweight="bold", fontsize=6.6)
    ax.legend(frameon=False, fontsize=5, loc="lower left")
    ax = axs[2]
    vals = [N.RTTS_OURS["M_576"][0], N.RTTS_OURS["M_576_lastema"][0], N.RTTS_OURS["M_576_last"][0]]
    labs = [f"picked\n(epoch {best + 1})", "last epoch\n(averaged)", "last epoch\n(raw)"]
    ax.bar(range(3), vals, color=[S.BLUE, S.LIGHT, S.LIGHT], edgecolor="black", lw=0.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.4, f"{v:.2f}", ha="center", fontsize=5.6, fontweight="bold" if i == 0 else "normal")
    ax.axhline(N.BEST_DA["rtts"], color=S.VERMIL, ls="--", lw=0.8)
    ax.text(2.45, N.BEST_DA["rtts"] + 0.4, "TogetherNet\n61.55", fontsize=4.8, color=S.VERMIL, ha="right", va="bottom")
    ax.set_ylim(50, 75)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labs, fontsize=4.7)
    ax.set_ylabel("AP50 on RTTS (%), axis starts at 50", fontsize=5.8)
    ax.set_title("(c) Effect on real haze", loc="left", fontweight="bold", fontsize=6.6)
    fig.text(0.01, -0.1, "Circles: checkpoint kept by the selection rule (best COCO-style mAP over overlaps 0.5 to 0.95 on "
                         "the source validation data). Curves in (a) and (b) are the training library's own AP50 "
                         "(COCO-style);\n(c) uses the VOC rule on all 4,322 RTTS images. Averaged weights: exponential "
                         "moving average of the model weights. Long training on synthetic fog hurts real haze.",
             fontsize=5.2, color="#444444", va="top")
    return fig


# ------------------------------------------------------------------ fig_perclass
def per_class():
    single = jl("rfdetr_cs_clean_native2048__cs_fog_eval_n2048.json")
    clean_single = jl("rfdetr_cs_clean_native2048__clean_val_n2048.json")["cityscapes_clean_val"]["per_class_voc"]
    return dict(
        clean=(clean_single, jl("tta_ml__clean_score_pmax0.55.json")["per_class_voc"]),
        fcs=(single["foggy_cityscapes_b002"]["per_class_voc"], jl("tta_ml__fcs_score_pmax0.55.json")["per_class_voc"]),
        acdc=(single["acdc_fog_val"]["per_class_voc"], jl("tta_ml__acdc_score_pmax0.55.json")["per_class_voc"]),
    )


ORDER = ["person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]


def fig_perclass():
    pc = per_class()
    rt = jl("rfdetr_vocfog__rtts_voc_eval.json")["per_class"]
    fig, axs = plt.subplots(1, 3, figsize=(S.COL2, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 0.65], wspace=0.25))
    for ax, key, title in [(axs[0], "fcs", "(a) Foggy Cityscapes, densest fog"), (axs[1], "acdc", "(b) ACDC, real fog")]:
        s, e = pc[key]
        x = np.arange(len(ORDER))
        ax.bar(x - 0.2, [s[c] for c in ORDER], 0.38, color=S.BLUE, edgecolor="black", lw=0.4,
               label="RF-DETR-M, single pass")
        ax.bar(x + 0.2, [e[c] for c in ORDER], 0.38, color=S.SKY, hatch="////", edgecolor="black", lw=0.4,
               label="Ensemble M + L, 16 passes")
        for xi, c in zip(x, ORDER):
            ax.text(xi + 0.2, e[c] + 1, f"{e[c]:.0f}", ha="center", fontsize=4.6)
        ax.set_xticks(x)
        ax.set_xticklabels(ORDER, rotation=35, ha="right", fontsize=5.6)
        ax.set_ylim(0, 105)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=6.6)
    axs[0].set_ylabel("AP50 per class (%)")
    axs[0].legend(frameon=False, fontsize=5.2, loc="upper right", ncol=1)
    ax = axs[2]
    cls = ["person", "car", "bicycle", "motorbike", "bus"]
    ax.bar(range(5), [rt[c] for c in cls], 0.6, color=S.BLUE, edgecolor="black", lw=0.4)
    for i, c in enumerate(cls):
        ax.text(i, rt[c] + 1, f"{rt[c]:.1f}", ha="center", fontsize=4.8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(cls, rotation=35, ha="right", fontsize=5.6)
    ax.set_ylim(0, 105)
    ax.set_title("(c) RTTS, real haze", loc="left", fontweight="bold", fontsize=6.6)
    fig.text(0.01, -0.13, "AP50: average precision at 50% box overlap (VOC rule). Numbers above bars: ensemble in (a), (b); "
                          "single pass in (c).\nRTTS model: RF-DETR-M trained on VOC-FOG, 576 px.", fontsize=5.2,
             color="#444444", va="top")
    return fig


def fig_perclass_gain():
    pc = per_class()
    fig, ax = plt.subplots(figsize=(S.COL1, 2.2))
    x = np.arange(len(ORDER))
    for j, (key, lab) in enumerate([("clean", "Clear Cityscapes validation"), ("fcs", "Foggy Cityscapes"),
                                    ("acdc", "ACDC, real fog")]):
        s, e = pc[key]
        ax.bar(x + (j - 1) * 0.27, [e[c] - s[c] for c in ORDER], 0.26, color=SET_C[j], edgecolor="black", lw=0.4,
               label=lab)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(ORDER, rotation=35, ha="right", fontsize=5.8)
    ax.set_ylabel("Ensemble minus RF-DETR-M\nsingle pass (AP50 points)")
    ax.set_title("Gain of the 16-pass ensemble per class", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=5.2, loc="upper left")
    fig.text(0.02, -0.08, "ACDC fog validation holds only 3 trains, 5 buses and 11 riders, motorcycles\nand bicycles each, so those gains are noisy.",
             fontsize=5.2, color="#444444", va="top")
    return fig


if __name__ == "__main__":
    S.save(fig_when(), "fig_when")
    S.save(fig_resolution(), "fig_resolution")
    S.save(fig_tta(), "fig_tta")
    S.save(fig_curves(), "fig_curves")
    S.save(fig_perclass(), "fig_perclass")
    S.save(fig_perclass_gain(), "fig_extra_perclass_gain")
