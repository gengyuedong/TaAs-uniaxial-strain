#!/usr/bin/env python3
"""Momentum-space sketch for Fig. 1a: the 24 calculated Weyl points of unstrained TaAs (coloured by chirality)
and the two mirror planes k_x = 0 and k_y = 0. Writes paper/figures/fig1_panels/bz.png."""
import json, os
import numpy as np
import pyvista as pv
from render3d import plotter, shot, NAVY, RED, RES
d = json.load(open(os.path.join(RES, "data.json")))
c = [c for c in d if c["kind"] == "nk8" and c["strain"] == 0][0]
P = np.array([w["cart"] for w in c["weyl"]]); chi = np.array([w["chirality"] for w in c["weyl"]])
print(np.round(P[np.lexsort((P[:, 0], P[:, 1], P[:, 2]))], 3), chi.sum())
L, Z = 1.2, 0.62
p = plotter((1500, 1300))
for nrm, sz in (((1, 0, 0), (2 * Z, 2 * L)), ((0, 1, 0), (2 * L, 2 * Z))):
    pl = pv.Plane(center=(0, 0, 0), direction=nrm, i_size=sz[0], j_size=sz[1])
    p.add_mesh(pl, color="#8FA3BF", opacity=0.30); p.add_mesh(pl.extract_feature_edges(), color="#7C8AA0", line_width=2)
for (x, y, z), s in zip(P, chi):
    p.add_mesh(pv.Sphere(radius=0.034, center=(x, y, z), theta_resolution=40, phi_resolution=40), color=RED if s > 0 else NAVY,
               smooth_shading=True, specular=0.6, specular_power=25, ambient=0.3)
for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
    ln = (L + 0.25) if v[2] == 0 else (Z + 0.3)
    p.add_mesh(pv.Arrow(start=(0, 0, 0), direction=v, scale=ln, shaft_radius=0.008 / ln * 1.2, tip_radius=0.03 / ln * 1.2, tip_length=0.12 / ln), color="#1F2937")
p.view_vector((1.0, -1.6, 0.75), viewup=(0, 0, 1)); p.reset_camera(); p.camera.zoom(1.25)
shot(p, "bz.png")
