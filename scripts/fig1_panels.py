#!/usr/bin/env python3
"""Rendered panels for the overview figure, all computed from the production Wannier Hamiltonians.

  berry_<tag>.png   Berry-curvature vector field (occupied bands) in the k_z = 0 plane around a W1_y pair
  sheets_<tag>.png  the two mirror-resolved bands over the k_x = 0 mirror plane (3D), with the nodal ring
  cones.png         Weyl cones of the x and y groups relative to E_F for compression / zero / tension
  bz.png            Brillouin-zone view: Weyl points (true positions), mirror planes, nodal rings at -2 %
Usage: fig1_panels.py [which ...]
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LightSource

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mirror
import tb

RUNS = os.path.join(HERE, "..", "runs"); RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "..", "paper", "figures", "fig1_panels")
NAVY, RED, TEAL, GOLD, INK, MUTED = "#2A3F9D", "#E3262B", "#00A087", "#E3A21A", "#1F2937", "#6B7280"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
CM = LinearSegmentedColormap.from_list("navyred", [NAVY, "#9AA5C4", "#F2F2F2", "#F2A08F", RED])


def model(s):
    return tb.TB(os.path.join(RUNS, "nk8_%+.1f" % s))


def berry_vec(m, kred):
    """Berry curvature vector of the occupied manifold (Kubo formula), Cartesian components, units A^2."""
    kred = np.asarray(kred, float)
    ph = np.exp(2j * np.pi * (m.R @ kred))
    H = np.tensordot(ph, m.H, axes=(0, 0))
    Rc = m.R @ m.A                                   # lattice vectors, Cartesian
    dH = [np.tensordot(1j * Rc[:, a] * ph, m.H, axes=(0, 0)) for a in range(3)]
    e, v = np.linalg.eigh(H)
    v_ = [v.conj().T @ d @ v for d in dH]
    occ, emp = slice(0, tb.NOCC), slice(tb.NOCC, None)
    de = (e[occ, None] - e[None, emp]) ** 2
    om = []
    for a, b in ((1, 2), (2, 0), (0, 1)):
        om.append(-2 * np.imag((v_[a][occ, emp] * v_[b][emp, occ].T) / de).sum())
    return np.array(om)


def panel_berry(strain, tag):
    m = model(strain)
    tr = json.load(open(os.path.join(RES, "track_nk8.json")))
    row = [r for r in tr["rows"] if abs(r["strain"] - strain) < 1e-9][0]
    pair = [n for n in row["nodes"] if n and abs(n["cart"][2]) < 0.02 and n["cart"][1] > 0.8 and abs(n["cart"][0]) < 0.05]
    y0 = np.mean([n["cart"][1] for n in pair])
    xs = np.linspace(-0.048, 0.048, 21); ys = y0 + np.linspace(-0.036, 0.036, 15)
    U = np.zeros((len(ys), len(xs))); V = np.zeros_like(U); W = np.zeros_like(U)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            o = berry_vec(m, m.cart2red([x, y, 0.0]))
            U[i, j], V[i, j], W[i, j] = o
    mag = np.sqrt(U ** 2 + V ** 2) + 1e-30
    fig, ax = plt.subplots(figsize=(3.0, 2.3))
    ax.quiver(xs, ys, U / mag, V / mag, U / mag, cmap=CM, clim=(-1, 1), pivot="mid", scale=19, width=0.0038, headwidth=3.4, headlength=4.0, headaxislength=3.6)
    for n in pair:
        ax.plot(n["cart"][0], n["cart"][1], "o", ms=7.5, mfc=RED if n["chirality"] > 0 else "w", mec=RED, mew=1.5, zorder=5)
    ax.plot([0, 0], [ys[0], ys[-1]], color=TEAL, lw=1.6, zorder=1, alpha=0.75)
    ax.set_aspect("equal"); ax.set_xlim(xs[0] - 0.003, xs[-1] + 0.003); ax.set_ylim(ys[0] - 0.003, ys[-1] + 0.003); ax.axis("off")
    fig.savefig(os.path.join(OUT, "berry_%s.png" % tag), dpi=500, transparent=True, bbox_inches="tight", pad_inches=0.01); plt.close(fig)
    json.dump({"pair": [n["cart"] for n in pair], "chirality": [n["chirality"] for n in pair], "y0": y0, "flux_sign_check": float(np.sign(U[len(ys) // 2, -1]))},
              open(os.path.join(OUT, "berry_%s.json" % tag), "w"))
    print(tag, "pair kx", [round(n["cart"][0], 4) for n in pair], "chi", [n["chirality"] for n in pair], "Omega_x at right edge", U[len(ys) // 2, -1])


def panel_sheets(strain, tag):
    m = model(strain)
    tr = json.load(open(os.path.join(RES, "track_nk8.json")))
    ref = [r for r in tr["rows"] if abs(r["strain"] + 2.0) < 1e-9][0]["rings"]["x"]["pos"]
    pos = [r for r in tr["rows"] if abs(r["strain"] - strain) < 1e-9][0]["rings"]["x"]["pos"]
    ra, rb = 0.062, 0.034                       # elliptical patch of the mirror plane (1/A)
    r = np.linspace(0, 1, 37); th = np.linspace(0, 2 * np.pi, 145)
    Rr, Th = np.meshgrid(r, th, indexing="ij")
    KY = pos[0] + ra * Rr * np.cos(Th); KZ = pos[1] + rb * Rr * np.sin(Th)
    P = np.zeros(KY.shape + (2,)); Q = np.zeros_like(P)
    for i in range(KY.shape[0]):
        for j in range(KY.shape[1]):
            p, q = mirror.sector_bands(m, "x", np.array([0.0, KY[i, j], KZ[i, j]]))
            P[i, j] = 1000 * p[7:9]; Q[i, j] = 1000 * q[7:9]
    if abs(P[..., 1] - Q[..., 0]).min() < abs(Q[..., 1] - P[..., 0]).min():
        Up, Dn = P[..., 1], Q[..., 0]
    else:
        Up, Dn = Q[..., 1], P[..., 0]
    fig = plt.figure(figsize=(3.0, 2.6)); ax = fig.add_subplot(111, projection="3d")
    ls = LightSource(azdeg=300, altdeg=55)
    mid = 0.5 * (Up[0, 0] + Dn[0, 0])
    zlo = min(Up.min(), Dn.min()) - 6; zhi = max(Up.max(), Dn.max()) + 3
    ax.plot_surface(KY, KZ, Dn, color=TEAL, alpha=0.9, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=True, lightsource=ls)
    ax.plot_surface(KY, KZ, Up, color="#8B93A1", alpha=0.6, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=True, lightsource=ls)
    d = Up - Dn
    if d.min() < 0:
        f2 = plt.figure(); cs = f2.add_subplot(111).contour(Th, Rr, d, levels=[0]); plt.close(f2)
        for seg in cs.allsegs[0]:
            ky_ = pos[0] + ra * seg[:, 1] * np.cos(seg[:, 0]); kz_ = pos[1] + rb * seg[:, 1] * np.sin(seg[:, 0])
            en = [1000 * max(mirror.sector_bands(m, "x", np.array([0.0, a_, b_]))[0][7:9].min(), -1e9) for a_, b_ in zip(ky_, kz_)]
            # energy on the ring = common value of the two crossing bands
            en = []
            for a_, b_ in zip(ky_, kz_):
                p, q = mirror.sector_bands(m, "x", np.array([0.0, a_, b_]))
                c1 = 1000 * np.array([p[8], q[7]]); c2 = 1000 * np.array([q[8], p[7]])
                en.append(c1.mean() if abs(c1[0] - c1[1]) < abs(c2[0] - c2[1]) else c2.mean())
            ax.plot(ky_, kz_, np.array(en) + 0.4, color=GOLD, lw=2.2, zorder=10)
            ax.plot(ky_, kz_, zlo, color=GOLD, lw=1.2, alpha=0.9)
    th2 = np.linspace(0, 2 * np.pi, 200)
    ax.plot(pos[0] + ra * np.cos(th2), pos[1] + rb * np.sin(th2), zlo, color="#D1D5DB", lw=0.8)
    ax.set_zlim(zlo, zhi); ax.view_init(elev=13, azim=-70); ax.set_box_aspect((1.6, 1.0, 1.0))
    ax.set_axis_off()
    fig.savefig(os.path.join(OUT, "sheets_%s.png" % tag), dpi=500, transparent=True, bbox_inches="tight", pad_inches=0.0); plt.close("all")
    print(tag, "gap min", d.min())


if __name__ == "__main__":
    which = sys.argv[1:] or ["berry", "sheets"]
    if "berry" in which:
        panel_berry(0.0, "0"); panel_berry(-2.0, "m2")
    if "sheets" in which:
        panel_sheets(0.0, "0"); panel_sheets(-2.0, "m2")
