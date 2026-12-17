"""Shared style for the figures: Okabe-Ito colour-blind-safe palette, Elsevier column widths, PDF + PNG output."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent.parent
DATA = OUT / "data"

# Elsevier: single column 90 mm, double column 190 mm
COL1 = 3.54
COL2 = 7.48

# Okabe-Ito palette
BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#E69F00"
VERMIL = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
YELLOW = "#F0E442"
BLACK = "#000000"
GREY = "#8C8C8C"
LIGHT = "#D9D9D9"

# protocol -> (face colour, hatch, legend label)
PROTO = {
    "ours": (BLUE, "", "RF-DETR trained by us, clear images only, single pass"),
    "ours_tta": (SKY, "////", "RF-DETR trained by us, clear images only, with test-time augmentation or ensemble"),
    "ours_syn": (BLUE, "", "RF-DETR trained by us on synthetic fog (single pass)"),
    "ours_syn_tta": (SKY, "////", "RF-DETR trained by us on synthetic fog, with test-time augmentation"),
    "src": (GREY, "", "Published, clear images only"),
    "da": (ORANGE, "", "Published, domain adaptation (sees unlabeled fog images)"),
    "joint": (GREEN, "", "Published, joint dehazing and detection"),
    "indomain": (PURPLE, "xxx", "Trained with fog labels (reference, not a competitor)"),
    "other": ("white", "...", "Other protocol (not ranked)"),
}


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "hatch.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.dpi": 150,
    })


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


AP_LABEL = "Average precision at 50% box overlap, AP50 (%)"
