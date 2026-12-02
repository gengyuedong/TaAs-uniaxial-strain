#!/usr/bin/env python3
"""Minimal tight-binding tools on the symmetry-corrected Wannier Hamiltonian: bands, Weyl-node search, DOS."""
import os
import re

import numpy as np
from scipy.optimize import minimize

NOCC = 16


class TB:
    def __init__(self, run_dir, seed="TaAs"):
        self.dir = run_dir
        with open(os.path.join(run_dir, seed + "_hr_ws.dat")) as f:
            f.readline()
            nw = int(f.readline()); nr = int(f.readline())
            deg = []
            while len(deg) < nr:
                deg += [int(x) for x in f.readline().split()]
            data = np.loadtxt(f)
        self.nw = nw
        self.R = data[:, :3].astype(int).reshape(nr, nw * nw, 3)[:, 0, :].astype(float)
        self.H = ((data[:, 5] + 1j * data[:, 6]).reshape(nr, nw, nw).transpose(0, 2, 1)) / np.array(deg)[:, None, None]
        self.Hflat = self.H.reshape(nr, nw * nw)
        txt = open(os.path.join(run_dir, seed + ".win")).read()
        cell = re.search(r"begin unit_cell_cart\s*\n\s*ang\s*\n(.*?)end unit_cell_cart", txt, re.S).group(1)
        self.A = np.array([[float(x) for x in l.split()] for l in cell.strip().splitlines()])
        self.B = 2 * np.pi * np.linalg.inv(self.A).T  # rows = reciprocal vectors
        self.ef = float(open(os.path.join(run_dir, "EFERMI")).read())

    @classmethod
    def mix(cls, m0, m1, t):
        """Linear interpolation (1-t)*m0 + t*m1 of two models (Hamiltonian, cell and Fermi level).
        Valid when both use the same projection-only Wannier gauge; check against a direct calculation."""
        import copy
        new = copy.copy(m0)
        d = {}
        for m, wgt in ((m0, 1 - t), (m1, t)):
            for R, H in zip(m.R, m.H):
                key = tuple(int(x) for x in R)
                d[key] = d.get(key, 0) + wgt * H
        keys = sorted(d)
        new.R = np.array(keys, dtype=float)
        new.H = np.array([d[k] for k in keys])
        new.Hflat = new.H.reshape(len(keys), m0.nw * m0.nw)
        new.A = (1 - t) * m0.A + t * m1.A
        new.B = 2 * np.pi * np.linalg.inv(new.A).T
        new.ef = (1 - t) * m0.ef + t * m1.ef
        return new

    def red2cart(self, k):
        return np.asarray(k) @ self.B

    def cart2red(self, k):
        return np.asarray(k) @ np.linalg.inv(self.B)

    def fold(self, kred):
        """Reduced coordinates of the periodic image with the smallest Cartesian norm."""
        kred = np.asarray(kred, dtype=float)
        kred = kred - np.round(kred)
        best, bn = kred, np.inf
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for l in (-1, 0, 1):
                    q = kred + np.array([i, j, l])
                    nq = np.linalg.norm(q @ self.B)
                    if nq < bn - 1e-9:
                        best, bn = q, nq
        return best

    def hk(self, kred):
        kred = np.atleast_2d(kred)
        ph = np.exp(2j * np.pi * (kred @ self.R.T))
        return (ph @ self.Hflat).reshape(len(kred), self.nw, self.nw)

    def eig(self, kred):
        return np.linalg.eigvalsh(self.hk(kred)) - self.ef

    def gap(self, kred):
        e = self.eig(kred)
        return e[:, NOCC] - e[:, NOCC - 1]

    def grid_eigs(self, n, chunk=4000):
        g = (np.arange(n) / n) - 0.5
        k = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        e = np.concatenate([self.eig(k[i:i + chunk]) for i in range(0, len(k), chunk)])
        return k, e

    def find_nodes(self, n=40, seed_gap=0.03, tol=1e-6, extra_seeds=None):
        """Scan an n^3 grid, refine every local gap minimum below seed_gap (eV). Returns node dicts."""
        k, e = self.grid_eigs(n)
        gap = (e[:, NOCC] - e[:, NOCC - 1]).reshape(n, n, n)
        seeds = []
        mn = np.ones_like(gap, dtype=bool)
        for ax in range(3):
            for sh in (1, -1):
                mn &= gap <= np.roll(gap, sh, axis=ax)
        idx = np.argwhere(mn & (gap < seed_gap))
        kk = k.reshape(n, n, n, 3)
        seeds = []
        offs = [np.zeros(3)] + [sgn * 0.7 / n * np.eye(3)[i] for i in range(3) for sgn in (1, -1)]
        for i in idx:
            seeds += [kk[tuple(i)] + o for o in offs]
        if extra_seeds is not None:
            seeds += [np.array(s) for s in extra_seeds]
        nodes = []
        for s in seeds:
            r = minimize(lambda x: self.gap(x)[0], s, method="Nelder-Mead",
                         options={"xatol": 1e-9, "fatol": 1e-11, "initial_simplex": s + 0.5 / n * np.vstack([np.zeros(3), np.eye(3)]), "maxiter": 4000})
            kr = self.fold(r.x)
            g = float(r.fun)
            ee = self.eig(kr)[0]
            nodes.append({"direct": kr.tolist(), "cart": self.red2cart(kr).tolist(), "gap": g, "E": float(0.5 * (ee[NOCC] + ee[NOCC - 1]))})
        # dedupe modulo reciprocal lattice (use cartesian distance on wrapped reduced coords)
        out = []
        for nd in sorted(nodes, key=lambda x: x["gap"]):
            dup = False
            for m in out:
                dr = np.array(nd["direct"]) - np.array(m["direct"])
                dr -= np.round(dr)
                if np.linalg.norm(dr @ self.B) < 2e-3:
                    dup = True
                    break
            if not dup:
                out.append(nd)
        return out, (k, e)

    @staticmethod
    def dos(e, emin=-1.0, emax=1.0, ne=801, sigma=0.01):
        x = np.linspace(emin, emax, ne)
        h, _ = np.histogram(e.ravel(), bins=ne * 4, range=(emin - 0.2, emax + 0.2))
        xc = np.linspace(emin - 0.2, emax + 0.2, ne * 4, endpoint=False) + (emax - emin + 0.4) / (ne * 8)
        d = np.array([(h * np.exp(-0.5 * ((xi - xc) / sigma) ** 2)).sum() for xi in x]) / (sigma * np.sqrt(2 * np.pi)) / e.shape[0]
        return x, d
