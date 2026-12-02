#!/usr/bin/env python3
"""3D renders for the overview figure, made with PyVista (VTK) from the production Wannier90 Hamiltonians.

  hedgehog_<tag>.png  Berry-curvature vectors (occupied bands) on shells around a W1_y pair: source and sink
  fs_<tag>.png        Fermi surface in the Brillouin-zone box: electron and hole pockets, mirror planes
  sheets_<tag>.png    the two bands of opposite mirror eigenvalue over a patch of the k_x = 0 mirror plane
  crystal.png         conventional cell of TaAs
Usage: render3d.py [hedgehog] [fs] [sheets] [crystal]
"""
import json
import os
import sys

import numpy as np
import pyvista as pv

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mirror
import tb
from fig1_panels import berry_vec

pv.OFF_SCREEN = True
RUNS = os.path.join(HERE, "..", "runs"); RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "..", "paper", "figures", "fig1_panels")
os.makedirs(OUT, exist_ok=True)
NAVY, RED, TEAL, GOLD, INK, GREY = "#2A3F9D", "#E3262B", "#00A087", "#E3A21A", "#1F2937", "#9CA3AF"
TRACK = json.load(open(os.path.join(RES, "track_nk8.json")))


def model(s):
    return tb.TB(os.path.join(RUNS, "nk8_%+.1f" % s))


def plotter(size=(1800, 1400)):
    p = pv.Plotter(off_screen=True, window_size=size, lighting="three lights")
    p.enable_anti_aliasing("ssaa")
    p.set_background("white")
    return p


def shot(p, name):
    p.screenshot(os.path.join(OUT, name), transparent_background=True)
    p.close()
    print("wrote", name, flush=True)


def fib_sphere(n):
    i = np.arange(n) + 0.5
    ph = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)])


def hedgehog(strain, tag):
    m = model(strain)
    row = [r for r in TRACK["rows"] if abs(r["strain"] - strain) < 1e-9][0]
    pair = [n for n in row["nodes"] if n and abs(n["cart"][2]) < 0.02 and n["cart"][1] > 0.8 and abs(n["cart"][0]) < 0.05]
    c0 = np.mean([n["cart"] for n in pair], axis=0)
    p = plotter((2000, 1300))
    arrow = pv.Arrow(start=(-0.5, 0, 0), direction=(1, 0, 0), tip_length=0.2, tip_radius=0.075, shaft_radius=0.026, tip_resolution=40, shaft_resolution=24)
    for n in pair:
        cen = np.array(n["cart"])
        pts, vec, sgn = [], [], []
        for rad, npt in ((0.0046, 22), (0.0074, 46)):
            for d in fib_sphere(npt):
                k = cen + rad * d
                o = berry_vec(m, m.cart2red(k))
                o = o / np.linalg.norm(o)
                pts.append((k - c0) * 1000); vec.append(o); sgn.append(np.sign(o @ d))
        pts, vec = np.array(pts), np.array(vec)
        src = np.mean(sgn) > 0
        cloud = pv.PolyData(pts); cloud["v"] = vec
        g = cloud.glyph(orient="v", scale=False, factor=4.2, geom=arrow)
        p.add_mesh(g, color=RED if src else NAVY, smooth_shading=True, specular=0.35, specular_power=18, ambient=0.25, diffuse=0.8)
        p.add_mesh(pv.Sphere(radius=2.1, center=(cen - c0) * 1000, theta_resolution=48, phi_resolution=48), color=RED if src else NAVY,
                   smooth_shading=True, specular=0.5, specular_power=25, ambient=0.3)
    plane = pv.Plane(center=(0, 0, 0), direction=(1, 0, 0), i_size=19, j_size=19)
    p.add_mesh(plane, color="#B4BFCC", opacity=0.9, show_edges=False, ambient=0.55, diffuse=0.6, specular=0.0)
    p.add_mesh(plane.extract_feature_edges(), color="#8D99A8", line_width=2.5, opacity=0.9)
    p.camera_position = [(34.0, -84.0, 36.0), (0, 0, 0), (0, 0, 1)]; p.camera.zoom(1.0)
    shot(p, "hedgehog_%s.png" % tag)


def hedgehog_gone(tag="gone", strain=-3.2):
    """Same view just beyond the merging strain: the Weyl pair is gone and a nodal line lies in the mirror plane.
    Hamiltonian interpolated between the -3 % and -4 % calculations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = tb.TB.mix(model(-3.0), model(-4.0), abs(strain) - 3.0)
    cy = 1.004
    u = np.linspace(cy - 0.0095, cy + 0.0095, 121); w = np.linspace(-0.0095, 0.0095, 121)
    g, _, _ = mirror.ring_map(m, "x", u, w)
    f2 = plt.figure(); cs = f2.add_subplot(111).contour(u, w, g.T, levels=[0.0]); plt.close(f2)
    p = plotter((2000, 1300))
    plane = pv.Plane(center=(0, 0, 0), direction=(1, 0, 0), i_size=19, j_size=19)
    p.add_mesh(plane, color="#B4BFCC", opacity=0.9, show_edges=False, ambient=0.55, diffuse=0.6, specular=0.0)
    p.add_mesh(plane.extract_feature_edges(), color="#8D99A8", line_width=2.5, opacity=0.9)
    for seg in cs.allsegs[0]:
        if len(seg) < 6:
            continue
        pts = np.column_stack([np.zeros(len(seg)), (seg[:, 0] - cy) * 1000, seg[:, 1] * 1000])
        p.add_mesh(pv.Spline(pts, 400).tube(radius=0.28), color=GOLD, smooth_shading=True, specular=0.6, ambient=0.35)
    print("merged frame: g_min %.2f meV, %d contour pieces" % (1000 * g.min(), len(cs.allsegs[0])))
    p.camera_position = [(34.0, -84.0, 36.0), (0, 0, 0), (0, 0, 1)]; p.camera.zoom(1.0)
    shot(p, "hedgehog_%s.png" % tag)


def atom_icons():
    for name, col in (("ta", "#8491B4"), ("as", GOLD)):
        p = plotter((400, 400))
        p.add_mesh(pv.Sphere(radius=1.0, theta_resolution=64, phi_resolution=64), color=col, smooth_shading=True, specular=0.5, specular_power=25, ambient=0.3)
        p.camera.zoom(1.3)
        shot(p, "atom_%s.png" % name)


def fermi_surface(strain, tag):
    d = np.load(os.path.join(RES, "fs_%+.1f.npz" % strain))
    kx, ky, kz, e = d["kx"], d["ky"], d["kz"], d["e"]

    def full(a):   # octant -> full box using E(kx,ky,kz) even in each component
        a = np.concatenate([a[:0:-1], a], axis=0); a = np.concatenate([a[:, :0:-1], a], axis=1); return np.concatenate([a[:, :, :0:-1], a], axis=2)

    p = plotter((2000, 1500))
    dx, dy, dz = kx[1] - kx[0], ky[1] - ky[0], kz[1] - kz[0]
    for band, col in ((0, NAVY), (1, RED)):   # band N -> hole pockets, band N+1 -> electron pockets
        f = full(e[..., band].astype(float))
        if not (f.min() < 0 < f.max()):
            continue
        g = pv.ImageData(dimensions=f.shape, spacing=(dx, dy, dz), origin=(-kx[-1], -ky[-1], -kz[-1]))
        g["e"] = f.ravel(order="F")
        surf = g.contour([0.0], scalars="e").smooth(n_iter=60, relaxation_factor=0.1)
        if surf.n_points:
            p.add_mesh(surf, color=col, smooth_shading=True, specular=0.5, specular_power=22, ambient=0.28, diffuse=0.85)
    box = pv.Box(bounds=(-kx[-1], kx[-1], -ky[-1], ky[-1], -kz[-1], kz[-1]))
    p.add_mesh(box, color="#F3F4F6", opacity=0.10)
    p.add_mesh(box.extract_feature_edges(), color=GREY, line_width=2.5)
    for nrm, sz in (((1, 0, 0), (2 * kz[-1], 2 * ky[-1])), ((0, 1, 0), (2 * kx[-1], 2 * kz[-1]))):
        pl = pv.Plane(center=(0, 0, 0), direction=nrm, i_size=sz[0], j_size=sz[1])
        p.add_mesh(pl, color=TEAL, opacity=0.13)
        p.add_mesh(pl.extract_feature_edges(), color=TEAL, line_width=2.5, opacity=0.7)
    p.view_vector((-0.45, 1.0, -0.75), viewup=(0, 0, 1)); p.reset_camera(); p.camera.zoom(1.3)
    shot(p, "fs_%s.png" % tag)


def sheets(strain, tag):
    m = model(strain)
    pos = [r for r in TRACK["rows"] if abs(r["strain"] - strain) < 1e-9][0]["rings"]["x"]["pos"]
    ra, rb = 0.060, 0.032
    r = np.linspace(0, 1, 49); th = np.linspace(0, 2 * np.pi, 181)
    Rr, Th = np.meshgrid(r, th, indexing="ij")
    KY = pos[0] + ra * Rr * np.cos(Th); KZ = pos[1] + rb * Rr * np.sin(Th)
    P = np.zeros(KY.shape + (2,)); Q = np.zeros_like(P)
    for i in range(KY.shape[0]):
        for j in range(KY.shape[1]):
            a, b = mirror.sector_bands(m, "x", np.array([0.0, KY[i, j], KZ[i, j]]))
            P[i, j] = a[7:9]; Q[i, j] = b[7:9]
    if abs(P[..., 1] - Q[..., 0]).min() < abs(Q[..., 1] - P[..., 0]).min():
        Up, Dn = P[..., 1], Q[..., 0]
    else:
        Up, Dn = Q[..., 1], P[..., 0]
    sx, sy, sz = 1000.0, 1000.0, 1000.0 * 0.55      # 1/A -> 1e-3 1/A ; eV -> meV (slightly compressed)
    x = (KY - pos[0]) * sx; y = (KZ - pos[1]) * sy
    e0 = 0.5 * (Up[0, 0] + Dn[0, 0])
    p = plotter((2000, 1500))
    for Z, col, op in ((Dn, TEAL, 1.0), (Up, "#8B93A1", 0.62)):
        g = pv.StructuredGrid(x, y, (Z - e0) * sz)
        p.add_mesh(g, color=col, opacity=op, smooth_shading=True, specular=0.45, specular_power=20, ambient=0.3, diffuse=0.85)
    dgap = Up - Dn
    if dgap.min() < 0:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        f2 = plt.figure(); cs = f2.add_subplot(111).contour(Th, Rr, dgap, levels=[0]); plt.close(f2)
        for seg in cs.allsegs[0]:
            ky_ = ra * seg[:, 1] * np.cos(seg[:, 0]); kz_ = rb * seg[:, 1] * np.sin(seg[:, 0])
            en = []
            for a_, b_ in zip(ky_ + pos[0], kz_ + pos[1]):
                u, v = mirror.sector_bands(m, "x", np.array([0.0, a_, b_]))
                c1 = np.array([u[8], v[7]]); c2 = np.array([v[8], u[7]])
                en.append(c1.mean() if abs(c1[0] - c1[1]) < abs(c2[0] - c2[1]) else c2.mean())
            pts = np.column_stack([ky_ * sx, kz_ * sy, (np.array(en) - e0) * sz])
            p.add_mesh(pv.Spline(pts, 400).tube(radius=0.9), color=GOLD, smooth_shading=True, specular=0.6, ambient=0.35)
    zb = (min(Up.min(), Dn.min()) - e0) * sz - 6
    tt = np.linspace(0, 2 * np.pi, 200)
    p.add_mesh(pv.Spline(np.column_stack([ra * sx * np.cos(tt), rb * sy * np.sin(tt), np.full_like(tt, zb)]), 400), color=GREY, line_width=2)
    disc = pv.StructuredGrid(x, y, np.full_like(x, zb))
    p.add_mesh(disc, color=TEAL, opacity=0.10)
    p.view_vector((-0.28, 1.0, -0.3), viewup=(0, 0, 1)); p.reset_camera(); p.camera.zoom(1.25)
    shot(p, "sheets_%s.png" % tag)


def crystal():
    a, c, u = 3.437, 11.656, 0.4176
    p = plotter((1100, 1900))
    base = [(0, 0, 0), (0, 0.5, 0.25), (0.5, 0.5, 0.5), (0.5, 0, 0.75)]

    def images(f):
        out = set()
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    q = (f[0] + i, f[1] + j, f[2] + k)
                    if all(-1e-6 <= t <= 1 + 1e-6 for t in q):
                        out.add(tuple(round(t, 5) for t in q))
        return out
    ta = set().union(*[images(b) for b in base])
    as_ = set().union(*[images((b[0], b[1], (b[2] + u) % 1.0)) for b in base])
    T = np.array(sorted(ta)) * [a, a, c]; A = np.array(sorted(as_)) * [a, a, c]
    for t in T:
        p.add_mesh(pv.Sphere(radius=0.42, center=t, theta_resolution=48, phi_resolution=48), color="#8491B4", smooth_shading=True, specular=0.5, specular_power=25, ambient=0.3)
    for s_ in A:
        p.add_mesh(pv.Sphere(radius=0.33, center=s_, theta_resolution=48, phi_resolution=48), color=GOLD, smooth_shading=True, specular=0.5, specular_power=25, ambient=0.3)
    for t in T:
        for s_ in A:
            if np.linalg.norm(t - s_) < 2.8:
                p.add_mesh(pv.Tube(pointa=t, pointb=s_, radius=0.07), color="#D1D5DB", smooth_shading=True)
    box = pv.Box(bounds=(0, a, 0, a, 0, c))
    p.add_mesh(box.extract_feature_edges(), color=GREY, line_width=2.5)
    for sg in (1, -1):
        st = np.array([a / 2 + sg * (a / 2 + 0.5), a / 2, -1.0]);
        p.add_mesh(pv.Arrow(start=st, direction=(sg, 0, 0), scale=1.6, tip_length=0.3, tip_radius=0.12, shaft_radius=0.045), color=RED, smooth_shading=True)
    p.view_vector((-0.55, 1.0, -0.3), viewup=(0, 0, 1)); p.reset_camera(); p.camera.zoom(1.3)
    shot(p, "crystal.png")


def cones():
    """Weyl cones of the x (navy) and y (red) groups relative to the Fermi level for compression, zero strain, tension."""
    p = plotter((2600, 1100))
    states = ((-7.0, -0.55, 0.55), (0.0, -0.12, -0.12), (7.0, 0.55, -0.55))   # x offset, apex height of x group, of y group
    for x0, hx, hy in states:
        p.add_mesh(pv.Plane(center=(x0, 0, 0), direction=(0, 0, 1), i_size=5.6, j_size=3.4), color="#9CA3AF", opacity=0.30)
        for dx, h, col in ((-1.25, hx, NAVY), (1.25, hy, RED)):
            for sgn in (1, -1):
                c = pv.Cone(center=(x0 + dx, 0, h + sgn * 0.7), direction=(0, 0, -sgn), height=1.4, radius=0.62, resolution=80, capping=False)
                p.add_mesh(c, color=col, smooth_shading=True, specular=0.5, specular_power=22, ambient=0.3, diffuse=0.85, opacity=1.0)
    p.camera_position = [(0.0, -30.0, 8.5), (0, 0, 0.05), (0, 0, 1)]; p.camera.zoom(1.75)
    shot(p, "cones.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["hedgehog", "sheets", "crystal", "fs"]
    if "hedgehog" in which:
        hedgehog(0.0, "0"); hedgehog(-2.0, "m2")
    if "gone" in which:
        hedgehog_gone(); atom_icons()
    if "sheets" in which:
        sheets(0.0, "0"); sheets(-2.0, "m2")
    if "crystal" in which:
        crystal()
    if "cones" in which:
        cones()
    if "fs" in which:
        for s_, t_ in ((-2.0, "m2"), (-1.0, "m1"), (0.0, "0"), (1.0, "p1"), (2.0, "p2")):
            if os.path.exists(os.path.join(RES, "fs_%+.1f.npz" % s_)):
                fermi_surface(s_, t_)
