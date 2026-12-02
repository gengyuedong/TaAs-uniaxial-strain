#!/usr/bin/env python3
"""Band energies N, N+1 on a 3D grid in one octant (kx, ky, kz >= 0), for Fermi-surface rendering.
Usage: fs_grid.py <strain_percent>  -> results/fs_<strain>.npz"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tb
s = float(sys.argv[1])
m = tb.TB(os.path.join(HERE, "..", "runs", "nk8_%+.1f" % s))
kx = np.linspace(0, 0.96, 121); ky = np.linspace(0, 0.96, 121); kz = np.linspace(0, 0.54, 55)
K = np.stack(np.meshgrid(kx, ky, kz, indexing="ij"), -1).reshape(-1, 3)
kr = m.cart2red(K)
out = np.zeros((len(K), 2), dtype=np.float32)
for i in range(0, len(K), 3000):
    e = m.eig(kr[i:i + 3000])
    out[i:i + 3000] = e[:, tb.NOCC - 1:tb.NOCC + 1]
np.savez_compressed(os.path.join(HERE, "..", "results", "fs_%+.1f.npz" % s), kx=kx, ky=ky, kz=kz, e=out.reshape(len(kx), len(ky), len(kz), 2))
print("fs grid", s, "E_N max %.3f, E_N+1 min %.3f" % (out[:, 0].max(), out[:, 1].min()), flush=True)
