"""Diagrams: fig_pipeline (our recipe, alternatives greyed) and fig_story (Figure 2: how the work came about,
dehazing -> question -> test -> answer). Pure matplotlib. Numbers come from paper_numbers.py (sources listed there).
Run in WSL: ~/dehaze_bench/venv/bin/python make_diagrams.py"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import paper_numbers as N
import style as S

S.setup()


def box(ax, x, y, w, h, text, fc="white", ec="black", ls="-", fs=6, bold_first=True, tc="black", lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015", fc=fc, ec=ec, ls=ls,
                                lw=lw))
    lines = text.split("\n")
    if bold_first:
        ax.text(x + w / 2, y + h - 0.012, lines[0], ha="center", va="top", fontsize=fs, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h / 2 - 0.022, "\n".join(lines[1:]), ha="center", va="center", fontsize=fs - 0.6,
                color=tc, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, linespacing=1.15)


def arrow(ax, p, q, color="black", ls="-", lw=1.0, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(S.COL2, 2.75))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # lanes
    ax.add_patch(FancyBboxPatch((0.005, 0.55), 0.99, 0.43, boxstyle="round,pad=0,rounding_size=0.01", fc="#EEF5FB",
                                ec="none"))
    ax.add_patch(FancyBboxPatch((0.005, 0.02), 0.99, 0.5, boxstyle="round,pad=0,rounding_size=0.01", fc="#F6F6F6",
                                ec="none"))
    ax.text(0.012, 0.965, "TRAINING AND SELECTION: clear images only", fontsize=6, fontweight="bold", color=S.BLUE,
            va="top")
    # label starts right of the dashed DA line (x = 0.06)
    ax.text(0.075, 0.505, "TESTING: foggy images, seen for the first time", fontsize=6, fontweight="bold",
            color="#555555", va="top")
    bh = 0.27
    yt = 0.6
    box(ax, 0.02, yt, 0.2, bh, "Clear training images\nCityscapes street scenes\n8 object classes, no fog")
    # the DINOv2 backbone is self-supervised; the COCO weights are the detector's. "(published)": RF-DETR is not
    # our network.
    box(ax, 0.27, yt, 0.24, bh, "Train RF-DETR (published)\nDINOv2 backbone, COCO weights,\n"
                                "fine-tuned at the full frame\nsize 2048 x 1024 (not squashed)", fc="#D6E8F5", ec=S.BLUE)
    box(ax, 0.56, yt, 0.25, bh, "Choose settings\non clear validation images only:\ncheckpoint, test sizes,\n"
                                "box-fusion score, ensemble", fc="#D6E8F5", ec=S.BLUE)
    arrow(ax, (0.22, yt + bh / 2), (0.27, yt + bh / 2))
    arrow(ax, (0.51, yt + bh / 2), (0.56, yt + bh / 2))
    # test lane
    yb = 0.1
    box(ax, 0.02, yb, 0.2, bh, "Foggy test images\nFoggy Cityscapes (synthetic)\nACDC fog (real)")
    box(ax, 0.36, yb, 0.2, bh, "Fixed detector\none pass at full size\n(speed setting)", fc="#D6E8F5", ec=S.BLUE)
    box(ax, 0.6, yb, 0.22, bh, "Test-time augmentation\n(optional, accuracy setting)\n4 sizes x mirror image,\n"
                               "boxes merged by weighted\nbox fusion", fc="#E3F1FA", ec=S.SKY)
    box(ax, 0.86, yb, 0.12, bh, "Detections\nboxes, classes,\nscores")
    arrow(ax, (0.685, yt), (0.46, yb + bh), rad=0.0)
    # label below the grey dashed line (y = 0.535) and right of the arrow
    ax.text(0.60, 0.44, "frozen weights\nand settings", fontsize=5.2, ha="left", va="center", color=S.BLUE)
    arrow(ax, (0.22, yb + bh / 2), (0.36, yb + bh / 2))
    arrow(ax, (0.56, yb + bh / 2), (0.6, yb + bh / 2))
    arrow(ax, (0.82, yb + bh / 2), (0.86, yb + bh / 2))
    # greyed alternatives
    g = "#9A9A9A"
    box(ax, 0.225, 0.035, 0.13, 0.075, "dehazing: not used", fc="white", ec=g, ls="--", fs=5.2, bold_first=False, tc=g)
    ax.plot([0.29, 0.29], [0.11, yb + bh / 2], color=g, ls=":", lw=0.8)
    box(ax, 0.84, 0.63, 0.145, 0.21, "Domain adaptation:\nnot used\n(would train on\nunlabelled fog\nimages)", fc="white",
        ec=g, ls="--", fs=5.4, tc=g)
    ax.plot([0.06, 0.06, 0.912], [yb + bh, 0.535, 0.535], color=g, ls="--", lw=0.8)
    arrow(ax, (0.912, 0.535), (0.912, 0.63), color=g, ls="--", lw=0.8)
    ax.text(0.5, 0.0, "For RTTS (real haze) the same recipe trains on synthetic fog images (VOC-FOG), like the "
            "published methods it is compared with; there the input is 576 px.", ha="center", va="top", fontsize=5.3,
            color="#444444")
    return fig


def fig_story():
    # Figure 2, in the order the work happened (dehazing -> no gain -> does fog erase the information? -> train a
    # strong published detector -> it matches or beats the best published results). No number in the figure; the
    # facts are those of Section 1.
    # Drawn at the text width of the main paper (5.3 in) so that the fonts print at about 8 pt.
    fig, ax = plt.subplots(figsize=(5.3, 1.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    steps = [
        ("1. Dehazing", "We put dehazing\nsteps in front of\na detector. On real\nhaze, none of\nthem helped.",
         "#FBE3D6", S.VERMIL),
        ("2. Question", "Does fog erase\nthe information a\ndetector needs, or\nis it still in\nthe image?",
         "#F3E3EE", S.PURPLE),
        ("3. Test", "If it is still there,\na stronger detector\nshould find it. We\ntrained a published\n"
                        "one, RF-DETR,\nwithout real fog.", "#D6E8F5", S.BLUE),
        ("4. Answer", "The information is\nthere. RF-DETR\nbeats the best\npublished results\non all three fog\n"
                          "benchmarks.", "#D5EFE6", S.GREEN),
    ]
    w, gap, y, h = 0.222, 0.03, 0.03, 0.94
    for i, (head, body, fc, ec) in enumerate(steps):
        x = 0.008 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.03", fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h - 0.05, head, ha="center", va="top", fontsize=7.6, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h / 2 - 0.08, body, ha="center", va="center", fontsize=6.6, linespacing=1.2)
        if i < len(steps) - 1:
            arrow(ax, (x + w + 0.003, y + h / 2), (x + w + gap - 0.003, y + h / 2), lw=1.2)
    return fig


if __name__ == "__main__":
    S.save(fig_pipeline(), "fig_pipeline")
    S.save(fig_story(), "fig_story")
