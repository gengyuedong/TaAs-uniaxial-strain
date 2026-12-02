#!/usr/bin/env python3
"""Mirror-eigenvalue analysis on the k_y = 0 and k_x = 0 planes of the TaAs Wannier model.

Builds the representation of M_y (y -> -y) and M_x on the spinor Wannier basis (Ta d, As p), verifies it
against the Hamiltonian, and labels each band on the invariant plane by its mirror eigenvalue (+i / -i).
Bands of opposite eigenvalue may cross: a crossing between bands NOCC and NOCC+1 is a mirror-protected nodal line.
"""
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tb

# orbital order per atom in wannier90: d: dz2 dxz dyz dx2-y2 dxy ; p: pz px py
PAR = {"y": {"d": [1, 1, -1, 1, -1], "p": [1, 1, -1]}, "x": {"d": [1, -1, 1, 1, -1], "p": [1, -1, 1]}}
SIG = {"x": np.array([[0, 1], [1, 0]], dtype=complex), "y": np.array([[0, -1j], [1j, 0]], dtype=complex)}


def mirror_matrix(axis, interleaved):
    orb = np.array(PAR[axis]["d"] * 2 + PAR[axis]["p"] * 2, dtype=float)
    spin = -1j * SIG[axis]  # mirror = inversion x C2 about the normal; spin part exp(-i pi sigma_n / 2)
    return np.kron(np.diag(orb), spin) if interleaved else np.kron(spin, np.diag(orb))


def site_phase(model, axis, kred_image):
    """Diagonal phase from atoms that the mirror moves by a lattice vector (W90 gauge: no intra-cell phases)."""
    import re
    txt = open(os.path.join(model.dir, "TaAs.win")).read()
    atoms = re.search(r"begin atoms_frac\s*\n(.*?)end atoms_frac", txt, re.S).group(1).strip().splitlines()
    frac = np.array([[float(x) for x in a.split()[1:4]] for a in atoms])
    cart = frac @ model.A
    m = cart.copy(); m[:, {"x": 0, "y": 1}[axis]] *= -1
    shift = np.round((m - cart) @ np.linalg.inv(model.A))  # lattice vector in reduced units, per atom
    norb = [5, 5, 3, 3]
    return shift, norb


def check(model, axis, interleaved, ntest=6, seed=1):
    U0 = mirror_matrix(axis, interleaved)
    shift, norb = site_phase(model, axis, None)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(ntest):
        kc = rng.uniform(-0.8, 0.8, 3)
        km = kc.copy(); km[{"x": 0, "y": 1}[axis]] *= -1
        k1, k2 = model.cart2red(kc), model.cart2red(km)
        ph = []
        for s, n in zip(shift, norb):
            ph += [np.exp(2j * np.pi * (k2 @ s))] * n
        ph = np.array(ph)
        D = np.kron(np.diag(ph), np.eye(2)) if interleaved else np.kron(np.eye(2), np.diag(ph))
        U = D @ U0
        worst = max(worst, np.abs(U @ model.hk(k1)[0] @ U.conj().T - model.hk(k2)[0]).max())
        U = D.conj() @ U0
        worst2 = np.abs(U @ model.hk(k1)[0] @ U.conj().T - model.hk(k2)[0]).max()
    return worst, worst2


if __name__ == "__main__":
    model = tb.TB(sys.argv[1])
    for axis in ("y", "x"):
        for il in (True, False):
            print(axis, "interleaved" if il else "blocked", check(model, axis, il))


def mirror_op(model, axis, kred):
    U0 = mirror_matrix(axis, True)
    shift, norb = site_phase(model, axis, None)
    ph = []
    for s, n in zip(shift, norb):
        ph += [np.exp(-2j * np.pi * (kred @ s))] * n
    return np.kron(np.diag(np.array(ph)), np.eye(2)) @ U0


def plane_labels(model, axis, u, w):
    """u: in-plane coordinate along the other in-plane axis (cart, 1/A); w: kz (cart). Returns E (nu,nw,nband), label (+1/-1 for +i/-i)."""
    E = np.zeros((len(u), len(w), model.nw)); L = np.zeros((len(u), len(w), model.nw))
    for i, a in enumerate(u):
        for j, b in enumerate(w):
            kc = np.array([a, 0.0, b]) if axis == "y" else np.array([0.0, a, b])
            kr = model.cart2red(kc)
            h = model.hk(kr)[0]
            U = mirror_op(model, axis, kr)
            # simultaneous diagonalisation: H + small * (i U) is Hermitian since (iU) is Hermitian for eigenvalues +-i
            e, v = np.linalg.eigh(h + 1e-7 * (1j * U))
            E[i, j] = e - model.ef
            L[i, j] = np.real(np.einsum("ab,ac,cb->b", v.conj(), -1j * U, v))
    return E, L


def sector_bands(model, axis, kc):
    """Eigenvalues (relative to E_F) in the +i and -i mirror sectors at an in-plane Cartesian k."""
    kr = model.cart2red(kc)
    h = model.hk(kr)[0]
    U = mirror_op(model, axis, kr)
    s, v = np.linalg.eigh(-1j * U)  # eigenvalues -1 (16x) then +1 (16x)
    half = model.nw // 2
    vm, vp = v[:, :half], v[:, half:]
    ep = np.linalg.eigvalsh(vp.conj().T @ h @ vp) - model.ef
    em = np.linalg.eigvalsh(vm.conj().T @ h @ vm) - model.ef
    return ep, em


def ring_map(model, axis, u, w):
    """Inversion function on the mirror plane: g < 0 where bands of opposite mirror eigenvalue are inverted
    across the gap between bands NOCC and NOCC+1. Returns g(u,w), mid-gap energy, n_plus (occupied +i bands)."""
    g = np.zeros((len(u), len(w))); em_ = np.zeros_like(g); npl = np.zeros_like(g)
    n0 = None
    for i, a in enumerate(u):
        for j, b in enumerate(w):
            kc = np.array([a, 0.0, b]) if axis == "y" else np.array([0.0, a, b])
            ep, em = sector_bands(model, axis, kc)
            allb = np.sort(np.concatenate([ep, em]))
            mid = 0.5 * (allb[tb.NOCC - 1] + allb[tb.NOCC])
            npl[i, j] = (ep < mid).sum()
            # reference filling: 8 + 8; signed gap between the sector bands that would exchange
            g1 = em[8] - ep[7]   # (-i conduction) - (+i valence)
            g2 = ep[8] - em[7]   # (+i conduction) - (-i valence)
            g[i, j] = min(g1, g2)
            em_[i, j] = mid
    return g, em_, npl


def rings(model, axis, u=None, w=None):
    """Zero contours of the inversion function: list of dicts with polygon (cart), k-space area, energy range."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u = np.linspace(0.30, 1.30, 201) if u is None else u
    w = np.linspace(0.0, 0.80, 161) if w is None else w
    g, mid, npl = ring_map(model, axis, u, w)
    out = []
    if g.min() < 0:
        fig, ax = plt.subplots()
        cs = ax.contour(u, w, g.T, levels=[0.0])
        for seg in cs.allsegs[0]:
            if len(seg) < 4:
                continue
            x, y = seg[:, 0], seg[:, 1]
            area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
            en = []
            for a, b in seg[:: max(1, len(seg) // 24)]:
                kc = np.array([a, 0.0, b]) if axis == "y" else np.array([0.0, a, b])
                ep, em = sector_bands(model, axis, kc)
                allb = np.sort(np.concatenate([ep, em]))
                en.append(0.5 * (allb[tb.NOCC - 1] + allb[tb.NOCC]))
            closed = bool(np.linalg.norm(seg[0] - seg[-1]) < 1e-6)
            out.append({"polygon": seg.tolist(), "area": float(area), "closed": closed, "E_min": float(min(en)), "E_max": float(max(en)),
                        "centre": [float(x.mean()), float(y.mean())]})
        plt.close(fig)
    return {"g_min": float(g.min()), "rings": out, "nplus_values": sorted(set(npl.ravel().astype(int).tolist()))}


def berry_phase_loop(model, centre_cart, normal_axis, tangent, radius=0.01, n=60):
    """Berry phase (mod 2 pi) of the occupied bands on a small circle linking the nodal line.
    The circle lies in the plane spanned by the mirror normal and the in-plane direction perpendicular to the line."""
    nrm = np.zeros(3); nrm[{"x": 0, "y": 1}[normal_axis]] = 1.0
    t = np.asarray(tangent, float); t /= np.linalg.norm(t)
    p = np.cross(nrm, t)
    vs = []
    for i in range(n):
        th = 2 * np.pi * i / n
        kc = np.asarray(centre_cart) + radius * (np.cos(th) * p + np.sin(th) * nrm)
        e, v = np.linalg.eigh(model.hk(model.cart2red(kc))[0])
        vs.append(v[:, : tb.NOCC])
    W = np.eye(tb.NOCC, dtype=complex)
    for i in range(n):
        W = W @ (vs[i].conj().T @ vs[(i + 1) % n])
    return float(np.angle(np.linalg.det(W)))
