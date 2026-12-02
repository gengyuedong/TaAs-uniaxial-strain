#!/usr/bin/env python3
"""Panel d of the overview figure in the style of a WannierTools/gnuplot 3D band plot (bulkek_plane):
the two bands of opposite mirror eigenvalue on a rectangular patch of the k_x = 0 plane, coloured by energy,
with an axis box. Writes paper/figures/fig1_panels/sheets_<tag>.png."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mirror, tb
RUNS = os.path.join(HERE, "..", "runs"); RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "..", "paper", "figures", "fig1_panels")
TRACK = json.load(open(os.path.join(RES, "track_nk8.json")))
NAVY, RED, GOLD, INK = "#2A3F9D", "#E3262B", "#E3A21A", "#1F2937"
CMAP = LinearSegmentedColormap.from_list("nr", [NAVY, "#8FA3E0", "#F4F4F4", "#F2A09A", RED])
plt.rcParams.update({"font.family": "Helvetica", "font.size": 17, "mathtext.fontset": "custom", "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica:italic"})
N = 91; HA, HB = 0.085, 0.055; ZL = 30.0

def data(strain):
    cache = os.path.join(RES, "sheets_wt_%+.1f.npz" % strain)
    if os.path.exists(cache):
        d = np.load(cache); return d["ky"], d["kz"], d["up"], d["dn"]
    m = tb.TB(os.path.join(RUNS, "nk8_%+.1f" % strain))
    pos = [r for r in TRACK["rows"] if abs(r["strain"] - strain) < 1e-9][0]["rings"]["x"]["pos"]
    ky = pos[0] + np.linspace(-HA, HA, N); kz = pos[1] + np.linspace(-HB, HB, N)
    P = np.zeros((N, N, 2)); Q = np.zeros((N, N, 2))
    for i in range(N):
        for j in range(N):
            a, b = mirror.sector_bands(m, "x", np.array([0.0, ky[i], kz[j]]))
            P[i, j] = a[7:9]; Q[i, j] = b[7:9]
    if abs(P[..., 1] - Q[..., 0]).min() < abs(Q[..., 1] - P[..., 0]).min():
        up, dn = P[..., 1], Q[..., 0]
    else:
        up, dn = Q[..., 1], P[..., 0]
    np.savez(cache, ky=ky, kz=kz, up=up, dn=dn)
    return ky, kz, up, dn

def draw(strain, tag, norm, e0):
    ky, kz, up, dn = data(strain)
    X, Y = np.meshgrid((ky - ky.mean()) * 1e3, (kz - kz.mean()) * 1e3, indexing="ij")
    U = (up - e0) * 1e3; D = (dn - e0) * 1e3
    U0, D0 = U.copy(), D.copy()
    U = np.clip(U, -ZL, ZL); D = np.clip(D, -ZL, ZL)
    fig = plt.figure(figsize=(6.0, 4.6)); ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    kw = dict(rstride=1, cstride=1, linewidth=0, edgecolor="none", shade=False, antialiased=False)
    ax.plot_surface(X, Y, D, facecolors=CMAP(norm(np.nan_to_num(D))), zorder=1, **kw)
    g = U0 - D0
    if g.min() < 0:
        f2 = plt.figure(); cs = f2.add_subplot(111).contour(X, Y, g, levels=[0]); plt.close(f2)
        from scipy.interpolate import RegularGridInterpolator
        fe = RegularGridInterpolator((X[:, 0], Y[0]), 0.5 * (U0 + D0))
        for seg in cs.allsegs[0]:
            ax.plot(seg[:, 0], seg[:, 1], fe(seg) + 0.15, color=GOLD, lw=3.2, zorder=6, solid_capstyle="round")
    ax.plot_surface(X, Y, U, facecolors=CMAP(norm(np.nan_to_num(U))), alpha=0.62, zorder=4, **kw)
    ax.set_xlabel(r"$k_y$ ($10^{-3}$ Å$^{-1}$)", labelpad=12); ax.set_ylabel(r"$k_z$ ($10^{-3}$ Å$^{-1}$)", labelpad=12)
    ax.set_zlabel(r"$E$ (meV)", labelpad=8)
    ax.set_xticks([-60, 0, 60]); ax.set_yticks([-40, 0, 40]); ax.set_zlim(norm.vmin, norm.vmax)
    ax.zaxis.set_major_locator(plt.MaxNLocator(4))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("white"); a.pane.set_edgecolor("#9CA3AF"); a._axinfo["grid"].update(color="#D7DBE2", linewidth=0.5)
    ax.tick_params(pad=1, colors=INK)
    ax.view_init(elev=30, azim=-62); ax.set_box_aspect((1.5, 1.0, 0.95), zoom=0.82)
    fig.subplots_adjust(left=0, right=0.97, bottom=0.03, top=1.0)
    fig.savefig(os.path.join(OUT, "sheets_%s.png" % tag), dpi=400, transparent=True); plt.close(fig)
    print("wrote sheets_%s.png" % tag, "gap min", g.min(), [(len(s), bool(np.allclose(s[0], s[-1]))) for s in cs.allsegs[0]] if g.min() < 0 else "")

if __name__ == "__main__":
    sets = {s: data(s) for s in (0.0, -2.0)}
    e0s = {s: 0.5 * (v[2].min() + v[3].max()) for s, v in sets.items()}
    lo = min((v[3].min() - e0s[s]) * 1e3 for s, v in sets.items()); hi = max((v[2].max() - e0s[s]) * 1e3 for s, v in sets.items())
    norm = Normalize(-ZL, ZL)
    draw(0.0, "0", norm, e0s[0.0]); draw(-2.0, "m2", norm, e0s[-2.0])
    fig = plt.figure(figsize=(1.1, 3.0)); cax = fig.add_axes([0.06, 0.06, 0.2, 0.88])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax); cb.set_label(r"$E$ (meV)"); cb.outline.set_linewidth(0.5)
    fig.savefig(os.path.join(OUT, "sheets_cbar.png"), dpi=400, transparent=True)
