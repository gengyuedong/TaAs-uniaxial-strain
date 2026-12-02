#!/usr/bin/env python3
"""Dense multi-panel figures for the paper (Figs. 2-4). Usage: figs_dense.py [weyl] [rings] [arcs]"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_figs as mf
import mirror
import tb

RUNS, RES, FIG, PROD = mf.RUNS, mf.RES, mf.FIG, mf.PROD
NAVY, RED, TEAL, GOLD, INK, MUTED = mf.NAVY, mf.RED, mf.TEAL, "#B07D0B", mf.INK, mf.MUTED
plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                     "axes.spines.top": True, "axes.spines.right": True, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.2, "axes.labelpad": 2})
SCM = LinearSegmentedColormap.from_list("strain", [NAVY, "#9AA5D4", "#BDBDBD", "#F0A0A2", RED])   # compression -> tension
A0 = 3.437


def letter(ax, s, dx=-0.20, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def note(ax, x, y, s, **kw):
    kw.setdefault("fontsize", 6.2); kw.setdefault("transform", ax.transAxes)
    ax.text(x, y, s, **kw)


def models(strains):
    return {s: tb.TB(os.path.join(RUNS, "%s_%+.1f" % (PROD, s))) for s in strains}


def fig_weyl():
    rows, groups, alive = mf.load_track()
    R = {r["strain"]: r for r in rows}
    data = json.load(open(os.path.join(RES, "data.json")))
    dft = {c["strain"]: c for c in data if c["kind"] == PROD}
    fig = plt.figure(figsize=(7.0, 4.75))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.0, 1.0], hspace=0.42, wspace=2.6, left=0.065, right=0.985, top=0.955, bottom=0.085)
    norm = Normalize(-4, 4)

    # a: Brillouin zone, top view ---------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0:3]); letter(ax, "a")
    G = np.pi / A0
    ax.axhline(0, color=TEAL, lw=1.0, alpha=0.7); ax.axvline(0, color=TEAL, lw=1.0, alpha=0.7)
    for j, n in enumerate(R[0.0]["nodes"]):
        col = NAVY if groups[j].endswith("x") else RED
        x_, y_ = n["cart"][0], n["cart"][1]
        ax.plot(x_, y_, "o", ms=3.0 if groups[j].startswith("W1") else 2.4, mfc=col if n["chirality"] > 0 else "w", mec=col, mew=0.7)
    for (x0, y0, w, h) in ((-0.045, 0.90, 0.09, 0.11), (0.47, -0.065, 0.085, 0.13)):
        ax.add_patch(plt.Rectangle((x0, y0), w, h, fill=False, ec=INK, lw=0.6, ls=(0, (2, 1.5))))
    ax.text(0.09, 0.955, "b", fontsize=6.5, fontweight="bold", va="center"); ax.text(0.515, -0.12, "c", fontsize=6.5, fontweight="bold", va="top", ha="center")
    ax.text(0.90, 0.12, r"W1$_x$", color=NAVY, ha="center", fontweight="bold"); ax.text(0.50, 0.12, r"W2$_x$", color=NAVY, ha="center", fontweight="bold")
    ax.text(-0.10, 0.90, r"W1$_y$", color=RED, ha="right", va="center", fontweight="bold"); ax.text(-0.10, 0.50, r"W2$_y$", color=RED, ha="right", va="center", fontweight="bold")
    ax.annotate("", xy=(0.8, -0.74), xytext=(0.15, -0.74), arrowprops=dict(arrowstyle="<->", lw=0.8, color=INK))
    ax.text(0.475, -0.71, r"strain $\varepsilon_{xx}$", ha="center", va="bottom")
    ax.text(-0.95, -0.95, "mirror planes", color=TEAL, ha="left", va="bottom", fontsize=5.8)
    ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08); ax.set_aspect("equal")
    ax.set_xlabel(r"$k_x$ (Å$^{-1}$)"); ax.set_ylabel(r"$k_y$ (Å$^{-1}$)"); ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([-0.5, 0, 0.5])

    # b, c: trajectories of the Weyl points with strain ---------------------------------------------
    def traj(ax, sel, xl, yl):
        for j in range(len(groups)):
            if not sel(R[0.0]["nodes"][j]["cart"]):
                continue
            pts = [(s, R[s]["nodes"][j]["cart"]) for s in sorted(R) if alive[s][j] and R[s]["nodes"][j] is not None]
            st = np.array([p[0] for p in pts]); xy = np.array([p[1][:2] for p in pts])
            ax.scatter(xy[:, 0], xy[:, 1], c=st, cmap=SCM, norm=norm, s=3.2, lw=0, zorder=3)
            chi = R[0.0]["nodes"][j]["chirality"]
            c0 = R[0.0]["nodes"][j]["cart"]
            ax.plot(c0[0], c0[1], "o", ms=3.6, mfc=INK if chi > 0 else "w", mec=INK, mew=0.7, zorder=4)
        ax.set_xlim(*xl); ax.set_ylim(*yl)
    ax = fig.add_subplot(gs[0, 3:5]); _p = ax.get_position(); ax.set_position([_p.x0 + 0.020, _p.y0, _p.width, _p.height]); letter(ax, "b", dx=-0.32)
    traj(ax, lambda c: abs(c[2]) < 0.05 and c[1] > 0.8, (-0.03, 0.03), (0.895, 1.005))
    ax.axvline(0, color=TEAL, lw=1.0, alpha=0.7)
    ax.set_xlabel(r"$k_x$ (Å$^{-1}$)"); ax.set_ylabel(r"$k_y$ (Å$^{-1}$)"); ax.set_xticks([-0.02, 0, 0.02])
    note(ax, 0.5, 0.93, "merge", ha="center", color=NAVY, fontweight="bold"); note(ax, 0.5, 0.05, r"W1$_y$ pair", ha="center", color=RED, fontweight="bold")
    ax = fig.add_subplot(gs[0, 5:7]); _p = ax.get_position(); ax.set_position([_p.x0 + 0.040, _p.y0, _p.width, _p.height]); letter(ax, "c", dx=-0.34)
    traj(ax, lambda c: abs(c[2]) > 0.05 and c[0] > 0.3 and c[2] > 0, (0.488, 0.548), (-0.058, 0.058))
    ax.axhline(0, color=TEAL, lw=1.0, alpha=0.7)
    ax.set_xlabel(r"$k_x$ (Å$^{-1}$)"); ax.set_ylabel(r"$k_y$ (Å$^{-1}$)"); ax.set_xticks([0.50, 0.53])
    note(ax, 0.05, 0.47, r"W2$_x$ pair", color=NAVY, fontweight="bold", va="top")
    cax = ax.inset_axes([1.06, 0.0, 0.07, 1.0]); cb = fig.colorbar(ScalarMappable(norm=norm, cmap=SCM), cax=cax); cb.set_ticks([-4, -2, 0, 2, 4]); cb.ax.tick_params(labelsize=5.5, length=1.5)
    cb.outline.set_linewidth(0.4); cb.set_label(r"$\varepsilon_{xx}$ (%)", fontsize=6, labelpad=1)

    # d: Weyl cones of the two families at -1, 0, +1 % --------------------------------------------
    ax = fig.add_subplot(gs[0, 8:12]); letter(ax, "d", dx=-0.20)
    M = models([-1.0, 0.0, 1.0])
    t = np.linspace(-0.055, 0.055, 111)
    for off, fam, col, sel, direc in ((0.0, "x", NAVY, lambda c: abs(c[2]) < 0.05 and c[0] > 0.8 and c[1] > 0, (1, 0, 0)),
                                      (0.135, "y", RED, lambda c: abs(c[2]) < 0.05 and c[1] > 0.8 and c[0] > 0, (0, 1, 0))):
        for s, ls, lw in ((-1.0, (0, (4, 1.4)), 1.1), (0.0, (0, (1, 1)), 0.9), (1.0, "-", 1.2)):
            j = [i for i in range(len(groups)) if sel(R[0.0]["nodes"][i]["cart"])][0]
            c = np.array(R[s]["nodes"][j]["cart"])
            k = c[None, :] + t[:, None] * np.array(direc)[None, :]
            e = 1000 * M[s].eig(M[s].cart2red(k))
            ax.plot(t + off, e[:, 15], color=col, ls=ls, lw=lw); ax.plot(t + off, e[:, 16], color=col, ls=ls, lw=lw)
    ax.axhline(0, color=MUTED, lw=0.5, ls=(0, (3, 2)))
    ax.set_xlim(-0.06, 0.195); ax.set_ylim(-95, 95); ax.set_xticks([-0.05, 0, 0.05, 0.085, 0.135, 0.185]); ax.set_xticklabels(["$-$0.05", "0", "0.05", "$-$0.05", "0", "0.05"])
    ax.set_xlabel(r"$k-k_{\rm W}$ along the node axis (Å$^{-1}$)"); ax.set_ylabel(r"$E-E_F$ (meV)")
    note(ax, 0.04, 0.92, r"W1$_x$", color=NAVY, fontweight="bold"); note(ax, 0.57, 0.92, r"W1$_y$", color=RED, fontweight="bold")
    ax.plot([], [], color=INK, ls=(0, (4, 1.4)), label="$-$1%"); ax.plot([], [], color=INK, ls=(0, (1, 1)), label="0"); ax.plot([], [], color=INK, ls="-", label="+1%")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.8, columnspacing=1.0, borderaxespad=0.15)
    note(ax, 0.985, 0.52, r"$E_F$", color=MUTED, ha="right", va="bottom")

    # e: node energies vs strain ---------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0:4]); letter(ax, "e", dx=-0.16)
    ends = {}
    for g in ("W1x", "W1y", "W2x", "W2y"):
        s = mf.group_series(rows, groups, alive, g)
        ax.plot(s[:, 0], s[:, 1], color=mf.COL[g], ls=mf.LS[g])
        ends[g] = (s, 2 * (s[:, 3] if g.endswith("x") else s[:, 2]))
        pts = np.array([(st_, c["groups"][g]["E_meV"]) for st_, c in sorted(dft.items()) if g in c["groups"] and abs(st_) <= 4])
        ax.plot(pts[:, 0], pts[:, 1], "o", ms=2.4, mfc="w", mec=mf.COL[g], mew=0.7)
    ax.axhline(0, color=MUTED, lw=0.5, ls=(0, (3, 2))); ax.axvspan(-0.6, 0.6, color="#E5E7EB", alpha=0.7, lw=0)
    ax.set_xlabel(r"Strain $\varepsilon_{xx}$ (%)"); ax.set_ylabel(r"Weyl-point energy $E-E_F$ (meV)"); ax.set_xlim(-4.3, 4.3); ax.set_ylim(-85, 140)
    ax.text(2.6, 80, r"W1$_x$", color=NAVY, ha="right", fontweight="bold"); ax.text(4.1, 40, r"W2$_x$", color=NAVY, ha="right", fontweight="bold")
    ax.text(-3.1, 118, r"W2$_y$", color=RED, ha="left", fontweight="bold"); ax.text(-3.15, 46, r"W1$_y$", color=RED, ha="right", fontweight="bold")
    ax.plot([], [], color=INK, ls="-", label="W1"); ax.plot([], [], color=INK, ls=(0, (4, 1.5)), label="W2"); ax.plot([], [], "o", ms=2.4, mfc="w", mec=INK, mew=0.7, label="direct")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.55, 1.0), ncol=3, handlelength=1.8, columnspacing=1.2, borderaxespad=0.15)
    note(ax, 0.985, 0.385, r"$E_F$", color=MUTED, ha="right", va="bottom")

    # f: separation; g: square-root law ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 4:7]); letter(ax, "f", dx=-0.25)
    for g in ("W1x", "W1y", "W2x", "W2y"):
        s, sep = ends[g]; ax.plot(s[:, 0], sep, color=mf.COL[g], ls=mf.LS[g])
    ax.set_xlabel(r"Strain $\varepsilon_{xx}$ (%)"); ax.set_ylabel(r"Partner separation (Å$^{-1}$)"); ax.set_ylim(0, 0.1); ax.set_xlim(-4.3, 4.3)
    ax.text(-3.9, 0.089, r"W2$_x$", color=NAVY, fontweight="bold"); ax.text(2.4, 0.089, r"W2$_y$", color=RED, fontweight="bold", ha="right")
    ax.text(-3.9, 0.036, r"W1$_x$", color=NAVY, fontweight="bold"); ax.text(4.0, 0.044, r"W1$_y$", color=RED, fontweight="bold", ha="right", va="bottom")
    ax = fig.add_subplot(gs[1, 7:9]); letter(ax, "g", dx=-0.36)
    s, sep = ends["W1y"]
    ax.plot(s[:, 0], (sep / 2) ** 2 * 1e4, color=RED)
    mm = (s[:, 0] < -1.5) & (s[:, 0] > -2.75); pf = np.polyfit(s[mm, 0], (sep[mm] / 2) ** 2 * 1e4, 1); ec = -pf[1] / pf[0]
    xx = np.linspace(ec, -0.4, 20); ax.plot(xx, np.polyval(pf, xx), color=INK, lw=0.7, ls=(0, (2, 2)))
    ax.plot([ec], [0], "o", ms=3.5, mfc="w", mec=RED, mew=0.9, clip_on=False, zorder=5)
    ax.set_xlim(-3.6, 0.6); ax.set_ylim(0, 2.6); ax.set_xlabel(r"$\varepsilon_{xx}$ (%)"); ax.set_ylabel(r"$k_x^2$ of W1$_y$ ($10^{-4}$ Å$^{-2}$)")
    note(ax, 0.06, 0.90, "pair merges", color=INK); note(ax, 0.06, 0.80, r"at $-$%.1f%%" % abs(ec), color=INK)

    # h: density of states -------------------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 9:12]); letter(ax, "h", dx=-0.25)
    for i_, s in enumerate((-2.0, -1.0, 0.0, 1.0, 2.0)):
        d = np.loadtxt(os.path.join(RUNS, "%s_%+.1f" % (PROD, s), "dos_fine_200.dat"))
        col = SCM(norm(s * 2)) if s else "#6B7280"
        ax.plot(1000 * d[:, 0], d[:, 1], color=col, lw=1.1)
        note(ax, 0.06, 0.92 - 0.085 * i_, ("$-$%g%%" % abs(s)) if s < 0 else ("+%g%%" % s if s else "0%"), color=col, fontweight="bold")
    ax.axvline(0, color=MUTED, lw=0.5, ls=(0, (3, 2)))
    ax.set_xlim(-150, 150); ax.set_ylim(0, 1.2); ax.set_xlabel(r"$E-E_F$ (meV)"); ax.set_ylabel("DOS (states/eV per cell)")
    note(ax, 0.52, 0.92, r"$E_F$", color=MUTED, ha="left")
    fig.savefig(os.path.join(FIG, "fig_weyl.pdf")); fig.savefig(os.path.join(FIG, "fig_weyl.png"), dpi=170); plt.close(fig)


def gmap(strain, axis="x"):
    cf = os.path.join(RES, "gmap_%s_%+.1f_%s.npz" % (PROD, strain, axis))
    if not os.path.exists(cf):
        m = tb.TB(os.path.join(RUNS, "%s_%+.1f" % (PROD, strain)))
        u = np.linspace(0.60, 0.86, 131); w = np.linspace(0.27, 0.47, 101)
        g, mid, _ = mirror.ring_map(m, axis, u, w)
        np.savez(cf, u=u, w=w, g=g, mid=mid)
    d = np.load(cf)
    return d["u"], d["w"], 1000 * d["g"]


def fig_rings():
    rows, groups, alive = mf.load_track()
    st = np.array([r["strain"] for r in rows])
    gx = 1000 * np.array([r["rings"]["x"]["g_min"] for r in rows]); gy = 1000 * np.array([r["rings"]["y"]["g_min"] for r in rows])
    jf = os.path.join(RES, "dft_ring_lines_strain.json")
    dj = json.load(open(jf)) if os.path.exists(jf) else {}
    data = json.load(open(os.path.join(RES, "data.json")))
    fig = plt.figure(figsize=(7.0, 4.9))
    gs = fig.add_gridspec(2, 48, hspace=0.40, wspace=0.0, left=0.065, right=0.925, top=0.955, bottom=0.085)

    # a-c: mirror-resolved bands ----------------------------------------------------------------------
    labs = ("Unstrained", "$-$1%: threshold", "$-$2%: inverted")
    for i, s in enumerate((0.0, -1.0, -2.0)):
        ax = fig.add_subplot(gs[0, 10 * i:10 * i + 8]); letter(ax, "abc"[i], dx=-0.30 if i == 0 else -0.20)
        model = tb.TB(os.path.join(RUNS, "%s_%+.1f" % (PROD, s)))
        key = "%+.1f_x" % s
        pos = dj[key]["pos"] if key in dj else [r for r in rows if r["strain"] == s][0]["rings"]["x"]["pos"]
        u = np.linspace(pos[0] - 0.07, pos[0] + 0.07, 141)
        ep = []; em = []
        for a_ in u:
            p_, m_ = mirror.sector_bands(model, "x", np.array([0.0, a_, pos[1]])); ep.append(p_); em.append(m_)
        ep = 1000 * np.array(ep); em = 1000 * np.array(em)
        mid = np.sort(np.concatenate([ep, em], axis=1), axis=1)[:, 15:17].mean()
        inv = em[:, 8] < ep[:, 7] if (em[:, 8] - ep[:, 7]).min() < (ep[:, 8] - em[:, 7]).min() else ep[:, 8] < em[:, 7]
        up, dn = (ep[:, 7], em[:, 8]) if (em[:, 8] - ep[:, 7]).min() < (ep[:, 8] - em[:, 7]).min() else (em[:, 7], ep[:, 8])
        if inv.any():
            ax.fill_between(u, dn, up, where=inv, color=TEAL, alpha=0.2, lw=0)
        if key in dj:
            ax.plot(dj[key]["u"][::3], 1000 * np.array(dj[key]["dft_EN"])[::3], "o", ms=2.8, mfc="#E5E7EB", mec="#9CA3AF", mew=0.4, zorder=1)
            ax.plot(dj[key]["u"][::3], 1000 * np.array(dj[key]["dft_EN1"])[::3], "o", ms=2.8, mfc="#E5E7EB", mec="#9CA3AF", mew=0.4, zorder=1)
        # only the two bands that take part in the inversion (one from each mirror sector)
        first = (em[:, 8] - ep[:, 7]).min() < (ep[:, 8] - em[:, 7]).min()
        bp, bm = (ep[:, 7], em[:, 8]) if first else (ep[:, 8], em[:, 7])
        ax.plot(u, bp, color=INK, zorder=3, lw=1.1); ax.plot(u, bm, color=TEAL, ls=(0, (4, 1.5)), zorder=4, lw=1.3)
        ax.set_ylim(mid - 55, mid + 55); ax.set_xlim(u[0], u[-1]); ax.set_xticks([0.68, 0.72, 0.76] if i < 2 else [0.70, 0.74, 0.78])
        ax.set_xlabel(r"$k_y$ (Å$^{-1}$)")
        if i == 0:
            ax.set_ylabel(r"$E-E_F$ (meV)")
            note(ax, 0.08, 0.80, r"$+i$", color=INK, fontweight="bold"); note(ax, 0.08, 0.30, r"$-i$", color=TEAL, fontweight="bold")
            ax.plot([], [], "o", ms=2.8, mfc="#E5E7EB", mec="#9CA3AF", mew=0.4, label="direct DFT"); ax.legend(frameon=False, loc="lower left", handletextpad=0.1, borderaxespad=0.3)
        note(ax, 0.5, 0.92, labs[i], ha="center", fontweight="bold")

    # d, e: signed gap over the mirror plane ---------------------------------------------------------------
    norm = TwoSlopeNorm(vmin=-12, vcenter=0, vmax=60)
    cm = LinearSegmentedColormap.from_list("g", [(0, "#00695C"), (0.4999, "#A7DBD3"), (0.5, "#FFFFFF"), (0.75, "#E3E6EA"), (1, "#B4BAC4")])
    for i, s in enumerate((0.0, -2.0)):
        ax = fig.add_subplot(gs[0, 32 + 9 * i:39 + 9 * i]); letter(ax, "de"[i], dx=-0.34 if i == 0 else -0.10)
        u, w, g = gmap(s)
        im = ax.pcolormesh(u, w, g.T, cmap=cm, norm=norm, shading="auto", rasterized=True)
        if g.min() < 0:
            ax.contour(u, w, g.T, levels=[0], colors=[GOLD], linewidths=1.3)
        ax.set_xlabel(r"$k_y$ (Å$^{-1}$)"); ax.set_xticks([0.65, 0.75, 0.85]); ax.set_yticks([0.30, 0.35, 0.40, 0.45])
        if i == 1:
            ax.set_yticklabels([])
        if i == 0:
            ax.set_ylabel(r"$k_z$ (Å$^{-1}$)")
            j = np.unravel_index(g.argmin(), g.shape); ax.plot(u[j[0]], w[j[1]], "+", color=INK, ms=5, mew=0.8)
            ax.annotate("6 meV", xy=(u[j[0]], w[j[1]]), xytext=(u[j[0]] + 0.02, w[j[1]] - 0.045), fontsize=6, arrowprops=dict(arrowstyle="-", lw=0.4, color=INK))
        else:
            note(ax, 0.50, 0.30, "nodal ring", color=GOLD, fontweight="bold", ha="center")
        note(ax, 0.05, 0.92, "Unstrained" if i == 0 else "$-$2%", fontweight="bold")
    cax = ax.inset_axes([1.06, 0.0, 0.07, 1.0]); cb = fig.colorbar(im, cax=cax); cb.set_ticks([-12, 0, 20, 40, 60]); cb.ax.tick_params(labelsize=5.5, length=1.5)
    cb.outline.set_linewidth(0.4); cb.set_label(r"$g$ (meV)", fontsize=6, labelpad=1)

    # f: minimum signed gap vs strain ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0:12]); letter(ax, "f", dx=-0.20)
    ax.axhspan(-40, 0, color="#E5E7EB", alpha=0.7, lw=0); note(ax, 0.97, 0.06, "nodal rings", color=MUTED, ha="right")
    ax.plot(st, gx, color=TEAL); ax.plot(st, gy, color=GOLD); ax.axhline(0, color=MUTED, lw=0.5)
    for axn, colr in (("x", TEAL), ("y", GOLD)):
        pts = sorted((v["strain"], 1000 * min(v["dft_gap"])) for v in dj.values() if v["axis"] == axn)
        pts = [p_ for p_ in pts if p_[1] > 0.5]
        ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], "o", ms=2.6, mfc="w", mec=colr, mew=0.7)
    ax.text(-2.2, -14, r"$k_x=0$ plane", color=TEAL, fontweight="bold"); ax.text(-3.9, 17.5, r"$k_y=0$ plane", color=GOLD, fontweight="bold")
    zc = lambda g_: [float(st[i] - g_[i] * (st[i + 1] - st[i]) / (g_[i + 1] - g_[i])) for i in np.where(np.diff(np.sign(g_)) != 0)[0]]
    for z, colr in ((zc(gx)[0], TEAL), (zc(gy)[0], GOLD)):
        ax.plot([z], [0], "v", ms=3.5, color=colr, clip_on=False, zorder=6)
    ax.set_xlabel(r"Strain $\varepsilon_{xx}$ (%)"); ax.set_ylabel(r"Minimum signed gap $g_{\min}$ (meV)"); ax.set_ylim(-33, 22); ax.set_xlim(-4.3, 4.3)

    # g, h: ring contours ---------------------------------------------------------------------------------
    for i, (axis, sel, lab, colr) in enumerate((("x", (-1.5, -2.0, -3.0, -4.0), r"$k_y$", TEAL), ("y", (3.0, 4.0), r"$k_x$", GOLD))):
        ax = fig.add_subplot(gs[1, 16:24] if i == 0 else gs[1, 28:34]); letter(ax, "gh"[i], dx=-0.36 if i == 0 else -0.50)
        for j, s in enumerate(sel):
            al = 0.35 + 0.65 * j / max(1, len(sel) - 1)
            for p_ in mf.fine_rings(s, axis):
                ax.plot(p_[:, 0], p_[:, 1], color=colr, alpha=al, lw=1.0 + 0.25 * j, solid_joinstyle="round")
        ax.set_xlabel(lab + r" (Å$^{-1}$)"); ax.set_ylabel(r"$k_z$ (Å$^{-1}$)")
        if axis == "x":
            ax.set_xlim(0.56, 0.90); ax.set_ylim(0.28, 0.80)
            note(ax, 0.04, 0.50, "Compression", color=colr, fontweight="bold", va="center", fontsize=5.8); note(ax, 0.04, 0.43, "1.5, 2, 3, 4%", color=colr, va="center", fontsize=5.8)
        else:
            ax.set_xlim(0.60, 0.82); ax.set_ylim(0.30, 0.41); ax.set_xticks([0.65, 0.75])
            note(ax, 0.05, 0.92, "Tension", color=colr, fontweight="bold", va="center"); note(ax, 0.05, 0.84, "3, 4%", color=colr, va="center")

    # i: ring energy and size versus strain -----------------------------------------------------------
    ax = fig.add_subplot(gs[1, 38:48]); letter(ax, "i", dx=-0.26)
    ax2 = ax.twinx()
    for axis, colr, sgn in (("x", TEAL, -1), ("y", GOLD, 1)):
        ss, em_, er_, ar_ = [], [], [], []
        for c in sorted([c for c in data if c["kind"] == PROD], key=lambda c: c["strain"]):
            r_ = c["rings"][axis]
            if r_["polygons"] and sgn * c["strain"] > 0 and r_["area"] > 2e-5:
                ss.append(abs(c["strain"])); em_.append(0.5 * (r_["E_min_meV"] + r_["E_max_meV"])); er_.append(0.5 * (r_["E_max_meV"] - r_["E_min_meV"]))
                fr = mf.fine_rings(c["strain"], axis) if c["strain"] in (-1.5, -2.0, -3.0, -4.0, 3.0, 4.0) else [np.array(p_) for p_ in r_["polygons"]]
                ar_.append(sum(0.5 * abs(np.dot(p_[:, 0], np.roll(p_[:, 1], 1)) - np.dot(p_[:, 1], np.roll(p_[:, 0], 1))) for p_ in fr) / max(1, len(fr)))
        ax.errorbar(ss, em_, yerr=er_, color=colr, marker="o", ms=3, mfc=colr, lw=1.0, capsize=1.5, elinewidth=0.7)
        ax2.plot(ss, 1000 * np.array(ar_), color=colr, marker="s", ms=2.6, mfc="w", lw=0.8, ls=(0, (3, 1.5)))
    ax.set_xlabel(r"Strain magnitude $|\varepsilon_{xx}|$ (%)"); ax.set_ylabel(r"Ring energy $E-E_F$ (meV)"); ax2.set_ylabel(r"Ring area ($10^{-3}$ Å$^{-2}$)")
    ax.set_xlim(0.8, 4.3); ax.set_ylim(0, 170); ax2.set_ylim(0, None)
    ax.plot([], [], "o-", color=INK, ms=3, label="energy"); ax.plot([], [], "s", color=INK, mfc="w", ms=2.6, ls=(0, (3, 1.5)), label="area"); ax.legend(frameon=False, loc="upper left", handlelength=1.8, borderaxespad=0.3)
    fig.savefig(os.path.join(FIG, "fig_rings.pdf")); fig.savefig(os.path.join(FIG, "fig_rings.png"), dpi=170); plt.close(fig)


def fig_arcs():
    rows, groups, alive = mf.load_track()
    R = {r["strain"]: r for r in rows}
    data = json.load(open(os.path.join(RES, "data.json")))
    sel = (-2.0, 0.0, 2.0); names = ("2% compression", "Unstrained", "2% tension")
    fig = plt.figure(figsize=(7.0, 4.55))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.30, wspace=0.10, left=0.07, right=0.93, top=0.955, bottom=0.085)
    im = None
    for k, s in enumerate(sel):
        # top row: constant-energy maps at E_F
        ax = fig.add_subplot(gs[0, k]); letter(ax, "abc"[k], dx=-0.16 if k == 0 else -0.06)
        c = [c for c in data if c["kind"] == PROD and c["strain"] == s][0]
        d = np.array([[float(x) for x in l.split()] for l in open(os.path.join(c["dir"], "wt_arc", "arc.dat_l")) if l.strip() and not l.strip().startswith("#")])
        n = int(round(np.sqrt(len(d))))
        x = d[:, 0].reshape(n, n); y = d[:, 1].reshape(n, n); z = d[:, 2].reshape(n, n)
        im = ax.pcolormesh(x, y, z, cmap="inferno", shading="auto", rasterized=True, vmin=np.percentile(z, 2), vmax=np.percentile(z, 99.7))
        gx_, gy_ = 2 * np.pi / (A0 * (1 + s / 100.0)), 2 * np.pi / A0
        for j, nd in enumerate(R[s]["nodes"]):
            if nd is not None and alive[s][j]:
                px_ = (nd["cart"][0] + gx_ / 2) % gx_ - gx_ / 2; py_ = (nd["cart"][1] + gy_ / 2) % gy_ - gy_ / 2
                ax.plot(px_, py_, marker="o", ms=2.4, mfc="w" if nd["chirality"] > 0 else "none", mec="w", mew=0.5)
        for axis in ("x", "y"):
            for poly in c["rings"][axis]["polygons"]:
                p_ = np.array(poly)
                for sg in (1, -1):
                    lo, hi = sg * p_[:, 0].min(), sg * p_[:, 0].max()
                    if axis == "x":
                        ax.plot([0, 0], [np.clip(lo, -0.91, 0.91), np.clip(hi, -0.91, 0.91)], color="#5EEAD4", lw=1.5, solid_capstyle="butt")
                    else:
                        ax.plot([np.clip(lo, -0.91, 0.91), np.clip(hi, -0.91, 0.91)], [0, 0], color="#5EEAD4", lw=1.5, solid_capstyle="butt")
        ax.set_xlim(-0.91, 0.91); ax.set_ylim(-0.91, 0.91); ax.set_aspect("equal"); ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([-0.5, 0, 0.5])
        ax.tick_params(color="w", labelcolor=INK); ax.set_xlabel(r"$k_x$ (Å$^{-1}$)")
        if k == 0:
            ax.set_ylabel(r"$k_y$ (Å$^{-1}$)")
            ax.plot([-0.84, -0.72], [-0.80, -0.80], color="#5EEAD4", lw=1.5); ax.text(-0.67, -0.80, "nodal-ring projection", color="w", fontsize=5.8, va="center")
        else:
            ax.set_yticklabels([])
        if k == 1:
            ax.plot([-0.82], [-0.80], "o", ms=2.4, mfc="w", mec="w", mew=0.5); ax.plot([-0.74], [-0.80], "o", ms=2.4, mfc="none", mec="w", mew=0.5)
            ax.text(-0.67, -0.80, "Weyl points", color="w", fontsize=5.8, va="center")
            ax.text(0.86, 0.0, r"$\bar X$", color="w", ha="right", va="bottom", fontsize=6.5); ax.text(0.0, 0.86, r"$\bar Y$", color="w", ha="left", va="top", fontsize=6.5); ax.text(0.03, 0.03, r"$\bar\Gamma$", color="w", fontsize=6.5)
        ax.text(-0.86, 0.84, names[k], color="w", fontweight="bold", va="top", fontsize=6.8)
        # bottom row: surface spectral function along X - Gamma - Y
        f = os.path.join(RUNS, "%s_%+.1f" % (PROD, s), "wt_ss", "dos.dat_l")
        ax = fig.add_subplot(gs[1, k]); letter(ax, "def"[k], dx=-0.16 if k == 0 else -0.06)
        if os.path.exists(f):
            dd = np.loadtxt(f)
            es = np.unique(dd[:, 1]); ne = len(es)
            ks = dd[::ne, 0]; zz = dd[:, 2].reshape(len(ks), ne)
            ax.pcolormesh(ks, 1000 * es, zz.T, cmap="inferno", shading="auto", rasterized=True, vmin=np.percentile(zz, 5), vmax=np.percentile(zz, 99.5))
            km = 0.5 * (ks[0] + ks[-1])
            ax.axvline(km, color="w", lw=0.4, alpha=0.6); ax.axhline(0, color="w", lw=0.5, ls=(0, (3, 2)))
            ax.set_xticks([ks[0], km, ks[-1]]); ax.set_xticklabels([r"$\bar X$", r"$\bar\Gamma$", r"$\bar Y$"]); ax.set_xlim(ks[0], ks[-1]); ax.set_ylim(-150, 150)
            ax.tick_params(color="w", labelcolor=INK)
            ax.text(ks[0] + 0.03 * (ks[-1] - ks[0]), 132, names[k], color="w", fontweight="bold", va="top", fontsize=6.8)
            if k == 2:
                ax.text(ks[-1] - 0.03 * (ks[-1] - ks[0]), 6, r"$E_F$", color="w", ha="right", va="bottom", fontsize=6.2)
        if k == 0:
            ax.set_ylabel(r"$E-E_F$ (meV)")
        else:
            ax.set_yticklabels([])
    cax = fig.add_axes([0.945, 0.30, 0.012, 0.42]); cb = fig.colorbar(im, cax=cax); cb.set_ticks([]); cb.outline.set_linewidth(0.4)
    cax.text(0.5, 1.03, "High", transform=cax.transAxes, ha="center", va="bottom", fontsize=6); cax.text(0.5, -0.03, "Low", transform=cax.transAxes, ha="center", va="top", fontsize=6)
    fig.savefig(os.path.join(FIG, "fig_arcs.pdf"), dpi=400); fig.savefig(os.path.join(FIG, "fig_arcs.png"), dpi=170); plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["weyl"]
    mf.TRACK = mf.load_track()
    for w in which:
        globals()["fig_" + w]()
