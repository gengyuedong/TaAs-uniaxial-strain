#!/usr/bin/env python3
"""Two-band Weyl semimetal toy models (McCormick, Kimchi, Trivedi, PRB 95, 075133 (2017)).

Reproduces the thesis toy-model figures: bulk bands and Berry curvature in the k_y = 0 plane,
surface spectral weight (Fermi arcs) and slab bands for a 50-layer slab open along y.

Usage: toy_models.py <output_dir>
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

K0 = np.pi / 2
M = 2.0
NLAYER = 50


def d_trb(kx, ky, kz, gamma, t, tx):
    d0 = gamma * (np.cos(kx) - np.cos(K0))
    d1 = -(M * (2 - np.cos(ky) - np.cos(kz)) + 2 * tx * (np.cos(kx) - np.cos(K0)))
    d2 = -2 * t * np.sin(ky)
    d3 = -2 * t * np.sin(kz)
    return d0, d1, d2, d3


def d_ib(kx, ky, kz, gamma, t, tx):
    d0 = gamma * (np.cos(2 * kx) - np.cos(K0)) * (np.cos(kz) - np.cos(K0))
    d1 = -(M * (1 - np.cos(kz) ** 2 - np.cos(ky)) + 2 * tx * (np.cos(kx) - np.cos(K0)))
    d2 = -2 * t * np.sin(ky)
    d3 = -2 * t * np.cos(kz)
    return d0, d1, d2, d3


def berry_xz(dfun, kx, kz, gamma, t, tx, h=1e-4):
    """Berry curvature vector (lower band) in the k_y = 0 plane; returns Omega_x, Omega_z."""

    def dhat(kx, ky, kz):
        _, a, b, c = dfun(kx, ky, kz, gamma, t, tx)
        d = np.stack([a + 0 * kx, b + 0 * kx, c + 0 * kx])
        return d / np.linalg.norm(d, axis=0)

    ky = np.zeros_like(kx)
    n = dhat(kx, ky, kz)
    dx = (dhat(kx + h, ky, kz) - dhat(kx - h, ky, kz)) / (2 * h)
    dy = (dhat(kx, ky + h, kz) - dhat(kx, ky - h, kz)) / (2 * h)
    dz = (dhat(kx, ky, kz + h) - dhat(kx, ky, kz - h)) / (2 * h)
    om_x = 0.5 * np.einsum("i...,i...->...", n, np.cross(dy, dz, axis=0))
    om_z = 0.5 * np.einsum("i...,i...->...", n, np.cross(dx, dy, axis=0))
    return om_x, om_z


SIG = [
    np.eye(2, dtype=complex),
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
]


def slab_h(model, kx, kz, gamma, t, tx, n=NLAYER):
    """Slab Hamiltonians, open along y. kx, kz are 1D arrays of equal length; returns (len, 2n, 2n)."""
    if model == "trb":
        d0 = gamma * (np.cos(kx) - np.cos(K0))
        d1 = -(M * (2 - np.cos(kz)) + 2 * tx * (np.cos(kx) - np.cos(K0)))
        d3 = -2 * t * np.sin(kz)
    else:
        d0 = gamma * (np.cos(2 * kx) - np.cos(K0)) * (np.cos(kz) - np.cos(K0))
        d1 = -(M * (1 - np.cos(kz) ** 2) + 2 * tx * (np.cos(kx) - np.cos(K0)))
        d3 = -2 * t * np.cos(kz)
    h0 = d0[:, None, None] * SIG[0] + d1[:, None, None] * SIG[1] + d3[:, None, None] * SIG[3]
    hop = (M / 2) * SIG[1] + 1j * t * SIG[2]  # multiplies exp(+i ky)
    H = np.zeros((len(kx), 2 * n, 2 * n), dtype=complex)
    for i in range(n):
        H[:, 2 * i:2 * i + 2, 2 * i:2 * i + 2] = h0
        if i + 1 < n:
            H[:, 2 * i:2 * i + 2, 2 * i + 2:2 * i + 4] = hop.conj().T
            H[:, 2 * i + 2:2 * i + 4, 2 * i:2 * i + 2] = hop
    return H


def surface_weight(model, gamma, t, tx, energy=0.0, nk=161, eta=0.05, nsurf=4):
    k = np.linspace(-np.pi, np.pi, nk)
    KX, KZ = np.meshgrid(k, k, indexing="ij")
    H = slab_h(model, KX.ravel(), KZ.ravel(), gamma, t, tx)
    w, v = np.linalg.eigh(H)
    lor = eta / np.pi / ((w - energy) ** 2 + eta ** 2)
    p = np.abs(v) ** 2
    top = p[:, : 2 * nsurf, :].sum(axis=1)
    bot = p[:, -2 * nsurf:, :].sum(axis=1)
    return k, (lor * top).sum(axis=1).reshape(nk, nk), (lor * bot).sum(axis=1).reshape(nk, nk)


def fig_bulk(model, dfun, cases, fname, title):
    k = np.linspace(-np.pi, np.pi, 121)
    KX, KZ = np.meshgrid(k, k, indexing="ij")
    fig = plt.figure(figsize=(4.6 * len(cases), 8))
    for i, (label, gamma, t, tx) in enumerate(cases):
        d0, d1, d2, d3 = dfun(KX, 0 * KX, KZ, gamma, t, tx)
        dn = np.sqrt(d1 ** 2 + d2 ** 2 + d3 ** 2)
        ax = fig.add_subplot(2, len(cases), i + 1, projection="3d")
        ax.plot_surface(KX, KZ, d0 + dn, cmap="Reds", linewidth=0, alpha=0.9)
        ax.plot_surface(KX, KZ, d0 - dn, cmap="Blues_r", linewidth=0, alpha=0.9)
        ax.set_xlabel("$k_x$"); ax.set_ylabel("$k_z$"); ax.set_zlabel("$E/t_0$")
        ax.set_title(label, fontsize=10)
        ks = np.linspace(-np.pi, np.pi, 61)
        SX, SZ = np.meshgrid(ks, ks, indexing="ij")
        ox, oz = berry_xz(dfun, SX, SZ, gamma, t, tx)
        mag = np.sqrt(ox ** 2 + oz ** 2) + 1e-12
        ax2 = fig.add_subplot(2, len(cases), len(cases) + i + 1)
        ax2.streamplot(ks, ks, (ox / mag).T, (oz / mag).T, color=np.log10(mag).T, cmap="viridis", density=1.3, linewidth=0.8)
        ax2.set_xlabel("$k_x$"); ax2.set_ylabel("$k_z$"); ax2.set_aspect("equal")
        ax2.set_title("Berry curvature direction, $k_y=0$", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def fig_arcs(model, cases, fname, title, energy=0.0):
    fig, axes = plt.subplots(2, len(cases), figsize=(4.2 * len(cases), 8), squeeze=False)
    for i, (label, gamma, t, tx) in enumerate(cases):
        k, top, bot = surface_weight(model, gamma, t, tx, energy=energy)
        for row, (dat, name) in enumerate(((top, "top surface"), (bot, "bottom surface"))):
            ax = axes[row, i]
            ax.pcolormesh(k, k, dat.T, cmap="magma", shading="auto")
            ax.set_aspect("equal"); ax.set_xlabel("$k_x$"); ax.set_ylabel("$k_z$")
            ax.set_title(f"{label}\n{name}, E = {energy:g}", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def fig_slab_bands(model, cases, fname, title, kz=0.0):
    kx = np.linspace(-np.pi, np.pi, 401)
    fig, axes = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 4), squeeze=False)
    gaps = []
    for i, (label, gamma, t, tx) in enumerate(cases):
        w = np.linalg.eigvalsh(slab_h(model, kx, np.full_like(kx, kz), gamma, t, tx))
        ax = axes[0, i]
        ax.plot(kx, w, color="k", lw=0.3)
        mid = w.shape[1] // 2
        ax.plot(kx, w[:, mid - 1], color="C0", lw=1.2)
        ax.plot(kx, w[:, mid], color="C3", lw=1.2)
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_xlabel("$k_x$"); ax.set_ylabel("$E/t_0$"); ax.set_title(label, fontsize=9)
        gaps.append((label, float((w[:, mid] - w[:, mid - 1]).min()), float((w[:, mid] - w[:, mid - 1]).max())))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    return gaps


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    report = []
    type_cases = [("$\\gamma=0$ (type I)", 0.0, 1.0, 1.0), ("$\\gamma=2t$ (critical)", 2.0, 1.0, 1.0), ("$\\gamma=2.4t$ (type II)", 2.4, 1.0, 1.0)]
    thesis_tx = [("$t_x=0.01$", 0.0, 1.0, 0.01), ("$t_x=1$", 0.0, 1.0, 1.0), ("$t_x=100$", 0.0, 1.0, 100.0)]
    # realistic strain: t = t0 exp(-(l/a - 1)), +-5 % change of the bond length along x
    real_tx = [("+5%% tensile, $t_x=%.3f$" % np.exp(-0.05), 0.0, 1.0, float(np.exp(-0.05))), ("unstrained", 0.0, 1.0, 1.0), ("-5%% compressive, $t_x=%.3f$" % np.exp(0.05), 0.0, 1.0, float(np.exp(0.05)))]
    for model, dfun, name in (("trb", d_trb, "time-reversal-breaking"), ("ib", d_ib, "inversion-breaking")):
        fig_bulk(model, dfun, type_cases, f"{out}/{model}_bulk_types.png", f"{name} model: bulk bands and Berry curvature")
        fig_arcs(model, [type_cases[0], type_cases[2]], f"{out}/{model}_arcs_types.png", f"{name} model: surface spectral weight, 50 layers")
        g = fig_slab_bands(model, [type_cases[0], type_cases[2]], f"{out}/{model}_slab_bands_types.png", f"{name} model: slab bands at $k_z$ = {'0' if model == 'trb' else 'pi/2'}", kz=0.0 if model == "trb" else np.pi / 2)
        report.append((name, "types", g))
        for tag, cases in (("thesis_tx", thesis_tx), ("realistic_tx", real_tx)):
            fig_bulk(model, dfun, cases, f"{out}/{model}_bulk_{tag}.png", f"{name} model: bulk, {tag}")
            fig_arcs(model, cases, f"{out}/{model}_arcs_{tag}.png", f"{name} model: surface spectral weight, {tag}")
            g = fig_slab_bands(model, cases, f"{out}/{model}_slab_bands_{tag}.png", f"{name} model: slab bands, {tag}", kz=0.0 if model == "trb" else np.pi / 2)
            report.append((name, tag, g))
    with open(f"{out}/slab_gap_report.txt", "w") as f:
        f.write("Minimum / maximum gap between the two middle slab bands along kx (units of t0)\n")
        for name, tag, g in report:
            for label, gmin, gmax in g:
                f.write(f"{name:24s} {tag:14s} {label:40s} min={gmin:.5f} max={gmax:.5f}\n")
    print(open(f"{out}/slab_gap_report.txt").read())
