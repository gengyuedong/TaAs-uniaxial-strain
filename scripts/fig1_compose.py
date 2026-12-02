#!/usr/bin/env python3
"""Compose the overview figure (Fig. 1) from the PyVista renders. Output: paper/figures/fig_overview.pdf"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PAN = os.path.join(HERE, "..", "..", "paper", "figures", "fig1_panels")
FIG = os.path.join(HERE, "..", "..", "paper", "figures")
NAVY, RED, TEAL, GOLD, INK, MUTED = "#2A3F9D", "#E3262B", "#00A087", "#E3A21A", "#1F2937", "#6B7280"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "pdf.fonttype": 42})


def img(name, pad=10):
    im = Image.open(os.path.join(PAN, name)).convert("RGBA")
    bb = im.getbbox()
    bb = (max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, im.width), min(bb[3] + pad, im.height))
    return im.crop(bb)


def place(fig, name, rect, anchor="C", box=None):
    im = img(name) if box is None else Image.open(os.path.join(PAN, name)).convert("RGBA").crop(box)
    ax = fig.add_axes(rect); ax.imshow(im, interpolation="lanczos"); ax.set_axis_off(); ax.set_anchor(anchor)
    return ax


def union_box(names, pad=12):
    bbs = [Image.open(os.path.join(PAN, n)).convert("RGBA").getbbox() for n in names]
    return (min(b[0] for b in bbs) - pad, min(b[1] for b in bbs) - pad, max(b[2] for b in bbs) + pad, max(b[3] for b in bbs) + pad)


def head(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=10, fontweight="bold", va="top", ha="left")
    fig.text(x + 0.026, y - 0.003, title, fontsize=8, fontweight="bold", va="top", ha="left")


W, H = 7.0, 5.5
fig = plt.figure(figsize=(W, H))

# a: crystal ------------------------------------------------------------------------------------
head(fig, 0.0, 0.995, "a", "TaAs under strain")
axc = place(fig, "crystal.png", [0.0, 0.10, 0.20, 0.85], anchor="N")
axc.apply_aspect(); yb = axc.get_position().y0          # actual bottom of the rendered crystal
fig.text(0.10, yb - 0.012, "strain along [100]", color=RED, ha="center", va="top", fontsize=8, fontweight="bold")
for xc, nm, lab, col in ((0.045, "atom_ta.png", "Ta", "#6F7DA6"), (0.115, "atom_as.png", "As", "#B07D0B")):
    place(fig, nm, [xc, yb - 0.075, 0.026, 0.033])
    fig.text(xc + 0.03, yb - 0.058, lab, color=col, fontweight="bold", ha="left", va="center", fontsize=8)

# b: Berry-curvature hedgehogs ------------------------------------------------------------------
x0 = 0.245
head(fig, x0, 0.995, "b", "Weyl points are sources and sinks of Berry curvature")
hb = union_box(["hedgehog_0.png", "hedgehog_m2.png", "hedgehog_gone.png"])
wb = 0.232
for i, (nm, lab) in enumerate((("hedgehog_0.png", "Unstrained"), ("hedgehog_m2.png", "2% compression"), ("hedgehog_gone.png", "Beyond 3% compression"))):
    xa = x0 + i * (wb + 0.03)
    place(fig, nm, [xa - 0.012, 0.625, wb + 0.024, 0.305], box=hb)
    fig.text(xa + wb / 2, 0.93, lab, ha="center", fontweight="bold")
    if i:
        fig.add_artist(FancyArrowPatch((xa - 0.028, 0.77), (xa - 0.002, 0.77), arrowstyle="-|>", mutation_scale=8, lw=1.0, color=MUTED, transform=fig.transFigure))
fig.text(x0 + 0.03, 0.668, "source", color=RED, ha="center", fontweight="bold", fontsize=8); fig.text(x0 + 0.205, 0.668, "sink", color=NAVY, ha="center", fontweight="bold", fontsize=8)
fig.text(x0 + wb / 2, 0.64, "mirror plane", color="#5F6B7A", ha="center", va="top", fontweight="bold", fontsize=8)
fig.text(x0 + wb + 0.03 + wb / 2, 0.64, "partners approach", color=INK, ha="center", va="top", fontweight="bold", fontsize=8)
fig.text(x0 + 2 * (wb + 0.03) + wb / 2, 0.64, "pair merges into a nodal line", color="#B07D0B", ha="center", va="top", fontweight="bold", fontsize=8)

# c: valley-selective shift ---------------------------------------------------------------------
head(fig, x0, 0.545, "c", "Opposite energy shifts of the two Weyl families")
place(fig, "cones.png", [x0, 0.325, 0.655, 0.175])
for xx, lab in ((0.11, "Compression"), (0.328, "Unstrained"), (0.547, "Tension")):
    fig.text(x0 + xx, 0.305, lab, ha="center", fontweight="bold")
fig.text(x0 + 0.66, 0.418, "Fermi level", color=MUTED, ha="left", va="center", fontsize=6.5)
fig.text(x0 + 0.428, 0.47, "x family", color=NAVY, ha="center", fontweight="bold"); fig.text(x0 + 0.428, 0.44, "y family", color=RED, ha="center", fontweight="bold")

# d: nodal ring ---------------------------------------------------------------------------------
head(fig, x0, 0.275, "d", "Band inversion on a mirror plane creates a nodal ring")
fig.text(x0 + 0.165, 0.228, "Unstrained: small gap", ha="center", fontweight="bold")
fig.text(x0 + 0.50, 0.228, "Strained: bands cross on a nodal ring", ha="center", fontweight="bold")
place(fig, "sheets_0.png", [x0 + 0.0, -0.13, 0.33, 0.35], anchor="N")
place(fig, "sheets_m2.png", [x0 + 0.335, -0.13, 0.33, 0.35], anchor="N")
place(fig, "sheets_cbar.png", [x0 + 0.675, -0.06, 0.06, 0.24])

# momentum-space sketch under the crystal ------------------------------------------------------
fig.text(0.10, 0.285, "24 Weyl points", ha="center", fontweight="bold", fontsize=8)
fig.text(0.10, 0.258, "in momentum space", ha="center", fontweight="bold", fontsize=8)
place(fig, "bz.png", [-0.01, -0.125, 0.235, 0.375], anchor="N")
for xx, yy, lab in ((0.238, 0.022, "$k_x$"), (0.178, 0.132, "$k_y$"), (0.075, 0.198, "$k_z$")):
    fig.text(xx, yy, lab, ha="center", va="center", fontsize=8)

fig.savefig(os.path.join(FIG, "fig_overview.pdf"), dpi=600, bbox_inches="tight", pad_inches=0.03)
fig.savefig(os.path.join(FIG, "fig_overview.png"), dpi=170, bbox_inches="tight", pad_inches=0.03)
