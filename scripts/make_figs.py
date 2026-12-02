#!/usr/bin/env python3
"""Publication figures. Usage: make_figs.py [fig numbers...]  -> ../paper/figures/*.pdf"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mirror
import tb

RUNS = os.path.join(HERE, "..", "runs")
PROD = os.environ.get("PROD", "nk8")  # production set of clamped-strain calculations
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "..", "paper", "figures")
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                     "axes.linewidth": 0.6, "lines.linewidth": 1.4, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
NAVY, RED, TEAL, GOLD, INK, MUTED = "#2A3F9D", "#E3262B", "#00A087", "#E3A21A", "#1F2937", "#6B7280"
COL = {"W1x": NAVY, "W2x": NAVY, "W1y": RED, "W2y": RED}
LS = {"W1x": "-", "W2x": (0, (4, 1.5)), "W1y": "-", "W2y": (0, (4, 1.5))}
LAB = {"W1x": r"W1$_x$", "W1y": r"W1$_y$", "W2x": r"W2$_x$", "W2y": r"W2$_y$"}


def ptitle(ax, letter, title, dx=-0.02):
    """Bold panel letter followed by a bold panel title, above the axes (Nature-style)."""
    ax.text(dx - 0.14, 1.07, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    ax.text(dx, 1.07, title, transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom", ha="left")


W1 = 3.375  # single-column width (in)
W2 = 6.9


CRIT = {}


def grp(c):
    c = np.abs(c)
    return ("W1" if c[2] < 0.05 else "W2") + ("x" if c[0] > c[1] else "y")


def load_track(kind=None):
    kind = kind or PROD
    d = json.load(open(os.path.join(RES, "track_%s.json" % kind)))
    rows = d["rows"]
    zero = [r for r in rows if r["strain"] == 0.0][0]
    groups = [grp(n["cart"]) for n in zero["nodes"]]
    # a tracked point stops being a Weyl node when it disappears, jumps, or lands on a mirror plane away from kz=0
    alive = {}
    for sign in (1, -1):
        seq = sorted([r for r in rows if sign * r["strain"] >= 0], key=lambda r: abs(r["strain"]))
        ok = [True] * len(groups); prev = [np.array(n["cart"]) for n in zero["nodes"]]
        for r in seq:
            for j, n in enumerate(r["nodes"]):
                if not ok[j]:
                    continue
                if n is None:
                    ok[j] = False; continue
                c = np.array(n["cart"])
                if np.linalg.norm(c - prev[j]) > 0.02 or grp(c) != groups[j] or (abs(c[2]) > 0.05 and min(abs(c[0]), abs(c[1])) < 1e-3):
                    ok[j] = False; continue
                prev[j] = c
            alive[r["strain"]] = list(ok)
    return rows, groups, alive


def group_series(rows, groups, alive, g):
    out = []
    for r in sorted(rows, key=lambda r: r["strain"]):
        m = [r["nodes"][j] for j in range(len(groups)) if groups[j] == g and alive[r["strain"]][j]]
        if m:
            c = np.abs([n["cart"] for n in m])
            out.append((r["strain"], 1000 * np.mean([n["E"] for n in m]), c[:, 0].mean(), c[:, 1].mean(), c[:, 2].mean(), len(m)))
    return np.array(out)


def fig_weyl():
    rows, groups, alive = load_track()
    data = json.load(open(os.path.join(RES, "data.json")))
    dft = {c["strain"]: c for c in data if c["kind"] == PROD}
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.35))
    ends = {}
    for g in ("W1x", "W1y", "W2x", "W2y"):
        s = group_series(rows, groups, alive, g)
        ax[0].plot(s[:, 0], s[:, 1], color=COL[g], ls=LS[g])
        sep = 2 * (s[:, 3] if g.endswith("x") else s[:, 2])  # distance between mirror partners
        ax[1].plot(s[:, 0], sep, color=COL[g], ls=LS[g])
        ends[g] = (s, sep)
        if g == "W1y":
            ax[2].plot(s[:, 0], (sep / 2) ** 2 * 1e4, color=RED)
            mm = (s[:, 0] < -1.5) & (s[:, 0] > -2.75)
            if mm.sum() > 3:
                pf = np.polyfit(s[mm, 0], (sep[mm] / 2) ** 2 * 1e4, 1)
                ec = -pf[1] / pf[0]
                xx = np.linspace(ec, -0.6, 20); ax[2].plot(xx, np.polyval(pf, xx), color=INK, lw=0.8, ls=(0, (2, 2)))
                CRIT["W1y_annihilation"] = float(ec)
                ax[2].plot([ec], [0], "o", ms=4, mfc="w", mec=RED, mew=1.0, clip_on=False, zorder=5)
                ax[2].annotate("pair merges\n" + r"$\varepsilon_c$ = $-$%.1f%%" % abs(ec), xy=(ec, 0), xytext=(ec + 1.6, 0.35), fontsize=6.5, color=INK,
                               arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED), va="bottom")
        pts = [(st, c["groups"][g]["E_meV"]) for st, c in sorted(dft.items()) if g in c["groups"] and abs(st) <= 4]
        if pts:
            pts = np.array(pts); ax[0].plot(pts[:, 0], pts[:, 1], "o", ms=2.6, mfc="w", mec=COL[g], mew=0.8)
    ax[0].axhline(0, color=MUTED, lw=0.5, ls=(0, (3, 2))); ax[0].text(-3.9, 3, r"$E_F$", fontsize=6.5, color=MUTED, va="bottom")
    ax[0].axvspan(-0.6, 0.6, color="#E5E7EB", alpha=0.6, lw=0)
    ax[0].set_xlabel(r"Strain $\varepsilon_{xx}$ (%)"); ax[0].set_ylabel(r"Weyl-point energy $E-E_F$ (meV)"); ax[0].set_ylim(-85, 140)
    ax[0].text(3.3, 96, LAB["W1x"], color=NAVY, ha="right", va="center", fontweight="bold")
    ax[0].text(4.2, 42, LAB["W2x"], color=NAVY, ha="right", va="center", fontweight="bold")
    ax[0].text(-3.2, 118, LAB["W2y"], color=RED, ha="left", va="center", fontweight="bold")
    ax[0].text(-3.1, 48, LAB["W1y"], color=RED, ha="right", va="center", fontweight="bold")
    ax[0].plot([], [], color=INK, ls="-", label="W1"); ax[0].plot([], [], color=INK, ls=(0, (4, 1.5)), label="W2"); ax[0].plot([], [], "o", ms=2.6, mfc="w", mec=INK, mew=0.8, label="direct")
    ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=2.0, borderaxespad=0.2, labelspacing=0.25)
    ax[0].set_xlim(-4.3, 4.3)
    ax[1].set_xlabel(r"Strain $\varepsilon_{xx}$ (%)"); ax[1].set_ylabel(r"Separation of partners (Å$^{-1}$)"); ax[1].set_ylim(0, 0.1); ax[1].set_xlim(-4.3, 4.3)
    for g, yoff, ha in (("W2x", 0.004, "left"), ("W2y", -0.006, "left"), ("W1x", 0.004, "left"), ("W1y", -0.007, "left")):
        sgl, sep = ends[g]
        i = np.argmin(abs(sgl[:, 0] - (-3.9 if g.endswith("x") else 2.6)))
        ax[1].text(sgl[i, 0], sep[i] + yoff, LAB[g], color=COL[g], ha=ha, va="center", fontweight="bold")
    ax[2].set_xlabel(r"Strain $\varepsilon_{xx}$ (%)"); ax[2].set_ylabel(r"$k_x^2$ of W1$_y$ ($10^{-4}$ Å$^{-2}$)"); ax[2].set_ylim(0, None); ax[2].set_xlim(-3.6, 4.3)
    ptitle(ax[0], "a", "Opposite energy shifts")
    ptitle(ax[1], "b", "Separation of partners")
    ptitle(ax[2], "c", "Merging of a Weyl pair")
    fig.tight_layout(w_pad=2.2); fig.savefig(os.path.join(FIG, "fig_weyl_simple.pdf")); plt.close(fig)
    # numbers for the text
    out = {}
    for g in ("W1x", "W1y", "W2x", "W2y"):
        s = group_series(rows, groups, alive, g)
        m = np.abs(s[:, 0]) <= 0.5
        out[g] = {"E0": float(s[s[:, 0] == 0][0, 1]), "slope_meV_per_pct": float(np.polyfit(s[m, 0], s[m, 1], 1)[0]),
                  "strain_range_alive": [float(s[:, 0].min()), float(s[:, 0].max())]}
        z = np.where(np.diff(np.sign(s[:, 1])) != 0)[0]
        out[g]["EF_crossings_pct"] = [float(s[i, 0] - s[i, 1] * (s[i + 1, 0] - s[i, 0]) / (s[i + 1, 1] - s[i, 1])) for i in z]
    out["critical"] = CRIT
    json.dump(out, open(os.path.join(RES, "weyl_numbers.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def fine_rings(strain, axis):
    """Ring contours recomputed on a fine local grid of the mirror plane (cached), for smooth curves in the figure."""
    cf = os.path.join(RES, "rings_fine.json")
    cache = json.load(open(cf)) if os.path.exists(cf) else {}
    key = "%s_%+.1f_%s" % (PROD, strain, axis)
    if key not in cache:
        model = tb.TB(os.path.join(RUNS, "%s_%+.1f" % (PROD, strain)))
        u, w = (np.linspace(0.56, 0.90, 273), np.linspace(0.28, 0.80, 417)) if axis == "x" else (np.linspace(0.60, 0.82, 331), np.linspace(0.30, 0.41, 221))
        g, _, _ = mirror.ring_map(model, axis, u, w)
        f2 = plt.figure(); cs = f2.add_subplot(111).contour(u, w, g.T, levels=[0.0]); plt.close(f2)
        cache[key] = [seg.tolist() for seg in cs.allsegs[0] if len(seg) > 8]
        json.dump(cache, open(cf, "w"))
    return [np.array(p) for p in cache[key]]


def fig_rings():
    rows, groups, alive = load_track()
    st = np.array([r["strain"] for r in rows])
    gx = 1000 * np.array([r["rings"]["x"]["g_min"] for r in rows]); gy = 1000 * np.array([r["rings"]["y"]["g_min"] for r in rows])
    fig = plt.figure(figsize=(W2, 4.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    jf = os.path.join(RES, "dft_ring_lines_strain.json")
    dj = json.load(open(jf)) if os.path.exists(jf) else {}
    titles = ("Unstrained: gapped", "$-$1% strain: threshold", "$-$2% strain: inverted")
    for i, s in enumerate((0.0, -1.0, -2.0)):
        ax = fig.add_subplot(gs[0, i])
        model = tb.TB(os.path.join(RUNS, "%s_%+.1f" % (PROD, s)))
        pos = [r for r in rows if r["strain"] == s][0]["rings"]["x"]["pos"]
        key = "%+.1f_x" % s
        if key in dj:
            pos = dj[key]["pos"]
        u = np.linspace(pos[0] - 0.07, pos[0] + 0.07, 141)
        ep = []; em = []
        for a in u:
            p, m = mirror.sector_bands(model, "x", np.array([0.0, a, pos[1]]))
            ep.append(p); em.append(m)
        ep = 1000 * np.array(ep); em = 1000 * np.array(em)
        mid = np.sort(np.concatenate([ep, em], axis=1), axis=1)[:, 15:17].mean()
        lo = np.minimum(ep[:, 7], em[:, 8]); hi = np.maximum(ep[:, 7], em[:, 8])
        inv = em[:, 8] < ep[:, 7]
        if inv.any():
            ax.fill_between(u, em[:, 8], ep[:, 7], where=inv, color=TEAL, alpha=0.18, lw=0)
        if key in dj:   # direct-DFT points drawn underneath, so the lines stay fully visible
            ax.plot(dj[key]["u"][::3], 1000 * np.array(dj[key]["dft_EN"])[::3], "o", ms=3.4, mfc="#E5E7EB", mec="#9CA3AF", mew=0.5, zorder=1)
            ax.plot(dj[key]["u"][::3], 1000 * np.array(dj[key]["dft_EN1"])[::3], "o", ms=3.4, mfc="#E5E7EB", mec="#9CA3AF", mew=0.5, zorder=1)
        ax.plot(u, ep[:, 6:10], color=INK, zorder=3, lw=1.3); ax.plot(u, em[:, 6:10], color=TEAL, ls=(0, (4, 1.5)), zorder=4, lw=1.5)
        ax.set_ylim(mid - 55, mid + 55); ax.set_xlim(u[0], u[-1])
        ax.set_xlabel(r"$k_y$ (Å$^{-1}$)")
        if i == 0:
            ax.set_ylabel(r"$E-E_F$ (meV)")
            ax.text(0.10, 0.83, r"$+i$", color=INK, fontweight="bold", transform=ax.transAxes); ax.text(0.10, 0.27, r"$-i$", color=TEAL, fontweight="bold", transform=ax.transAxes)
            ax.plot([], [], "o", ms=3.4, mfc="#E5E7EB", mec="#9CA3AF", mew=0.5, label="direct DFT"); ax.legend(frameon=False, loc="lower left", handletextpad=0.2, borderaxespad=0.6)
        ptitle(ax, "abc"[i], titles[i])
    # d: inversion gap vs strain
    ax = fig.add_subplot(gs[1, 0])
    ax.axhspan(-40, 0, color="#E5E7EB", alpha=0.6, lw=0); ax.text(4.1, -28, "nodal rings form", color=MUTED, ha="right", va="center", fontsize=6.5)
    ax.plot(st, gx, color=TEAL); ax.plot(st, gy, color=GOLD)
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.text(-2.3, -14, r"$k_x=0$ plane", color=TEAL, fontweight="bold", ha="left"); ax.text(-3.9, 17.5, r"$k_y=0$ plane", color="#B07D0B", fontweight="bold", ha="left")
    if dj:
        for axn, colr in (("x", TEAL), ("y", "#B07D0B")):
            pts = sorted((v["strain"], 1000 * min(v["dft_gap"])) for v in dj.values() if v["axis"] == axn)
            pts = [p_ for p_ in pts if p_[1] > 0.5]
            ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], "o", ms=2.6, mfc="w", mec=colr, mew=0.8)
    ax.set_xlabel(r"Strain $\varepsilon_{xx}$ (%)"); ax.set_ylabel(r"Signed gap $g_{\min}$ (meV)"); ax.set_ylim(-33, 22); ax.set_xlim(-4.3, 4.3)
    ptitle(ax, "d", "Gap closes on one mirror plane")
    data = json.load(open(os.path.join(RES, "data.json")))
    for i, (axis, sel, lab) in enumerate((("x", (-1.5, -2.0, -3.0, -4.0), r"$k_y$"), ("y", (3.0, 4.0), r"$k_x$"))):
        ax = fig.add_subplot(gs[1, 1 + i])
        base = TEAL if axis == "x" else "#B07D0B"
        for j, s in enumerate(sel):
            c = [c for c in data if c["kind"] == PROD and c["strain"] == s][0]
            al = 0.35 + 0.65 * j / max(1, len(sel) - 1)
            for p in fine_rings(s, axis):
                ax.plot(p[:, 0], p[:, 1], color=base, alpha=al, lw=1.2 + 0.3 * j, solid_joinstyle="round")
        ax.set_xlabel(lab + r" (Å$^{-1}$)"); ax.set_ylabel(r"$k_z$ (Å$^{-1}$)")
        if axis == "x":
            ax.set_xlim(0.56, 0.90); ax.set_ylim(0.28, 0.80)
            ax.text(0.575, 0.54, "Strain\n$-$1.5%, $-$2%,\n$-$3%, $-$4%\n(light to dark)", color=base, ha="left", va="center", fontsize=6.5, linespacing=1.3)
            ptitle(ax, "e", "Rings under compression")
        else:
            ax.set_xlim(0.60, 0.82); ax.set_ylim(0.30, 0.41)
            ax.text(0.612, 0.398, "Strain +3%, +4%\n(light to dark)", color=base, ha="left", va="center", fontsize=6.5, linespacing=1.3)
            ptitle(ax, "f", "Rings under tension")
    fig.tight_layout(w_pad=1.6, h_pad=3.2); fig.savefig(os.path.join(FIG, "fig_rings_simple.pdf")); plt.close(fig)
    zc = lambda g: [float(st[i] - g[i] * (st[i + 1] - st[i]) / (g[i + 1] - g[i])) for i in np.where(np.diff(np.sign(g)) != 0)[0]]
    out = {"g0_meV": float(gx[st == 0][0]), "critical_strain_kx0_plane": zc(gx), "critical_strain_ky0_plane": zc(gy),
           "dg_dstrain_kx0": float(np.polyfit(st[np.abs(st) <= 0.5], gx[np.abs(st) <= 0.5], 1)[0]), "dg_dstrain_ky0": float(np.polyfit(st[np.abs(st) <= 0.5], gy[np.abs(st) <= 0.5], 1)[0])}
    json.dump(out, open(os.path.join(RES, "ring_numbers.json"), "w"), indent=1); print(json.dumps(out, indent=1))


def fig_arcs():
    data = json.load(open(os.path.join(RES, "data.json")))
    sel = (-2.0, 0.0, 2.0)
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.65), sharey=True, layout="constrained")
    names = ("2% compression", "Unstrained", "2% tension")
    for k, (ax, s) in enumerate(zip(axes, sel)):
        c = [c for c in data if c["kind"] == PROD and c["strain"] == s][0]
        d = np.array([[float(x) for x in l.split()] for l in open(os.path.join(c["dir"], "wt_arc", "arc.dat_l")) if l.strip() and not l.strip().startswith("#")])
        n = int(round(np.sqrt(len(d))))
        x = d[:, 0].reshape(n, n); y = d[:, 1].reshape(n, n); z = d[:, 2].reshape(n, n)
        im = ax.pcolormesh(x, y, z, cmap="inferno", shading="auto", rasterized=True, vmin=np.percentile(z, 2), vmax=np.percentile(z, 99.7))
        rows, groups, alive = TRACK
        r = [r for r in rows if r["strain"] == s][0]
        for j, nd in enumerate(r["nodes"]):
            if nd is not None and alive[s][j]:
                gx_, gy_ = 2 * np.pi / (3.437 * (1 + s / 100.0)), 2 * np.pi / 3.437   # surface reciprocal-lattice vectors
                px_ = (nd["cart"][0] + gx_ / 2) % gx_ - gx_ / 2; py_ = (nd["cart"][1] + gy_ / 2) % gy_ - gy_ / 2
                ax.plot(px_, py_, marker="o", ms=2.8, mfc="w" if nd["chirality"] > 0 else "none", mec="w", mew=0.6)
        for axis in ("x", "y"):
            for poly in c["rings"][axis]["polygons"]:
                p = np.array(poly)
                for sg in (1, -1):
                    lo, hi = sg * p[:, 0].min(), sg * p[:, 0].max()
                    if axis == "x":
                        ax.plot([0, 0], [np.clip(lo, y.min(), y.max()), np.clip(hi, y.min(), y.max())], color="#5EEAD4", lw=1.6, solid_capstyle="butt")
                    else:
                        ax.plot([np.clip(lo, x.min(), x.max()), np.clip(hi, x.min(), x.max())], [0, 0], color="#5EEAD4", lw=1.6, solid_capstyle="butt")
        ax.set_xlim(-0.91, 0.91); ax.set_ylim(-0.91, 0.91)
        ax.set_aspect("equal"); ax.set_xlabel(r"$k_x$ (Å$^{-1}$)"); ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([-0.5, 0, 0.5])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
        ptitle(ax, "abc"[k], names[k], dx=0.0 if k else -0.02)
    axes[0].set_ylabel(r"$k_y$ (Å$^{-1}$)")
    axes[1].plot([-0.82], [-0.78], "o", ms=2.8, mfc="w", mec="w", mew=0.6); axes[1].plot([-0.74], [-0.78], "o", ms=2.8, mfc="none", mec="w", mew=0.6)
    axes[1].text(-0.67, -0.78, "Weyl points, opposite chirality", color="w", fontsize=6, ha="left", va="center")
    axes[0].plot([-0.84, -0.72], [-0.78, -0.78], color="#5EEAD4", lw=1.6); axes[0].text(-0.67, -0.78, "nodal-ring projection", color="w", fontsize=6, ha="left", va="center")
    cb = fig.colorbar(im, ax=axes, shrink=0.55, pad=0.015, aspect=14); cb.set_ticks([]); cb.outline.set_linewidth(0.4)
    cb.ax.text(0.5, 1.04, "High", transform=cb.ax.transAxes, ha="center", va="bottom", fontsize=6); cb.ax.text(0.5, -0.04, "Low", transform=cb.ax.transAxes, ha="center", va="top", fontsize=6)
    fig.savefig(os.path.join(FIG, "fig_arcs_simple.pdf"), dpi=400); plt.close(fig)


if __name__ == "__main__":
    TRACK = load_track()
    which = sys.argv[1:] or ["weyl", "rings", "arcs"]
    for w in which:
        globals()["fig_" + w]()
