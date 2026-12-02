#!/usr/bin/env python3
"""Converged tight-binding DOS: histogram accumulated over an n^3 mesh, Gaussian broadening.
Usage: dos_fine.py <kind> <strain> <n> [n ...]   -> runs/<case>/dos_fine_<n>.dat"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tb
kind, strain = sys.argv[1], float(sys.argv[2])
d = os.path.join(HERE, "..", "runs", "%s_%+.1f" % (kind, strain)); m = tb.TB(d)
EMIN, EMAX, NB, SIG = -0.4, 0.4, 3200, 0.010
for n in map(int, sys.argv[3:]):
    t = time.time(); g = (np.arange(n) + 0.5) / n - 0.5; h = np.zeros(NB)
    gy, gz = np.meshgrid(g, g, indexing="ij"); yz = np.column_stack([gy.ravel(), gz.ravel()])
    for gx in g[: n // 2]:                       # time reversal: E(k) = E(-k), half of the mesh suffices
        k = np.column_stack([np.full(len(yz), gx), yz])
        for i in range(0, len(k), 4000):
            h += np.histogram(m.eig(k[i:i + 4000]).ravel(), bins=NB, range=(EMIN, EMAX))[0]
    xc = EMIN + (np.arange(NB) + 0.5) * (EMAX - EMIN) / NB
    x = np.linspace(-0.2, 0.2, 401)
    dos = np.array([(h * np.exp(-0.5 * ((xi - xc) / SIG) ** 2)).sum() for xi in x]) / (SIG * np.sqrt(2 * np.pi)) / (n ** 3 / 2)
    np.savetxt(os.path.join(d, "dos_fine_%d.dat" % n), np.column_stack([x, dos]), header="E-EF (eV)  DOS (states/eV/cell), %d^3 k, Gaussian 10 meV" % n)
    print(kind, strain, n, "%.0fs" % (time.time() - t), "DOS(EF)=%.4f" % dos[200], flush=True)
