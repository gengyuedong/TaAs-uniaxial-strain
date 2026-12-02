#!/usr/bin/env python3
"""Collect all strain cases: Weyl node table, node trajectories, DOS and (001) Fermi-arc maps.

Usage: analyse.py   (run from anywhere; writes calculations/results/)
"""
import glob
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)


KIND = "strain"


def dedupe(nodes, tol=0.01):
    out = []
    for n in sorted(nodes, key=lambda n: n["gap"]):
        if all(np.linalg.norm(np.array(n["cart"]) - np.array(m["cart"])) > tol for m in out):
            out.append(n)
    return out


def load(kind=None):
    kind = kind or KIND
    cases = []
    for f in glob.glob(os.path.join(RUNS, kind + "_*", "summary.json")):
        s = json.load(open(f))
        s["dir"] = os.path.dirname(f)
        s["all_candidates"] = dedupe(s["nodes"])
        # genuine Weyl nodes: numerically closed gap and unit chirality
        s["nodes"] = [n for n in s["all_candidates"] if n["gap"] < 1e-5]
        s["near_touchings"] = s.get("gap_minima", [])
        cases.append(s)
    if kind != "strain":
        f = os.path.join(RUNS, "strain_+0.0", "summary.json")
        if os.path.exists(f):
            s = json.load(open(f)); s["dir"] = os.path.dirname(f)
            s["all_candidates"] = dedupe(s["nodes"]); s["nodes"] = [n for n in s["all_candidates"] if n["gap"] < 1e-5]
            s["near_touchings"] = s.get("gap_minima", [])
            cases.append(s)
    return sorted(cases, key=lambda s: s["strain_percent"])


def classify(n):
    """W1 nodes sit in the kz = 0 plane, W2 away from it; suffix x / y = near the kx / ky axis."""
    c = n["cart"]
    return ("W1" if abs(c[2]) < 0.05 else "W2") + ("x" if abs(c[0]) > abs(c[1]) else "y")


def table(cases):
    lines = ["strain_%  E_F(eV)  nodes  chi_sum | per group: count, mean E-E_F (meV), mean |kx|,|ky|,|kz| (1/A) | other near-touchings  DOS(E_F)"]
    for s in cases:
        nd = s["nodes"]
        chi = [n.get("chirality", 0) for n in nd]
        parts = []
        for g in ("W1x", "W1y", "W2x", "W2y"):
            m = [n for n in nd if classify(n) == g]
            if m:
                k = np.mean(np.abs([n["cart"] for n in m]), axis=0)
                parts.append("%s: %2d %+6.1f (%.4f %.4f %.4f)" % (g, len(m), 1000 * np.mean([n["E"] for n in m]), k[0], k[1], k[2]))
            else:
                parts.append("%s:  0" % g)
        lines.append("%+7.1f  %7.4f  %5d  %3d | %s | %d  %.3f" % (
            s["strain_percent"], s["efermi"], len(nd), sum(chi), " | ".join(parts), len(s["near_touchings"]), s["dos_at_ef"]))
    txt = "\n".join(lines)
    open(os.path.join(OUT, "node_table_%s.txt" % KIND), "w").write(txt + "\n")
    print(txt)


def plot_nodes(cases, fname, max_abs=None):
    sel = [s for s in cases if max_abs is None or abs(s["strain_percent"]) <= max_abs]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    cmap = plt.get_cmap("coolwarm")
    smax = max(abs(s["strain_percent"]) for s in sel) or 1.0
    for s in sel:
        col = cmap(0.5 + 0.5 * s["strain_percent"] / smax)
        for n in s["nodes"]:
            mk = "o" if n.get("chirality", 0) > 0 else ("s" if n.get("chirality", 0) < 0 else "x")
            axes[0].scatter(n["direct"][0], n["direct"][1], color=col, marker=mk, s=22, edgecolor="k", linewidth=0.2)
            axes[1].scatter(s["strain_percent"], 1000 * n["E"], color={"W1x": "C0", "W1y": "C9", "W2x": "C3", "W2y": "C1"}[classify(n)], marker=mk, s=18)
    axes[0].set_xlabel("$k_1$ (reduced)"); axes[0].set_ylabel("$k_2$ (reduced)")
    axes[0].set_title("Weyl nodes projected on (001); colour = strain (blue compressive, red tensile)\ncircle $\\chi=+1$, square $\\chi=-1$, cross $\\chi=0$")
    axes[0].set_aspect("equal")
    axes[1].set_xlabel("strain along [100] (%)"); axes[1].set_ylabel("node energy $E-E_F$ (meV)")
    axes[1].set_title("Node energies: W1x blue, W1y cyan, W2x red, W2y orange")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=160); plt.close(fig)


def plot_dos(cases, fname, strains):
    fig, ax = plt.subplots(figsize=(6, 4))
    for s in cases:
        if s["strain_percent"] not in strains:
            continue
        d = np.loadtxt(os.path.join(s["dir"], "dos_tb.dat"))
        ax.plot(d[:, 0], d[:, 1], label="%+g%%" % s["strain_percent"])
    ax.set_xlabel("$E-E_F$ (eV)"); ax.set_ylabel("DOS (states/eV/cell)"); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=160); plt.close(fig)


def plot_arcs(cases, fname, strains, side="l"):
    sel = [s for s in cases if s["strain_percent"] in strains and os.path.exists(os.path.join(s["dir"], "wt_arc", "arc.dat_" + side))]
    if not sel:
        return
    ncol = min(4, len(sel)); nrow = int(np.ceil(len(sel) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.2 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, s in zip(axes.ravel(), sel):
        d = np.array([[float(x) for x in l.split()] for l in open(os.path.join(s["dir"], "wt_arc", "arc.dat_" + side)) if l.strip() and not l.strip().startswith("#")])
        n = int(round(np.sqrt(len(d))))
        x = d[:, 0].reshape(n, n); y = d[:, 1].reshape(n, n); z = d[:, 2].reshape(n, n)
        ax.axis("on")
        ax.pcolormesh(x, y, z, cmap="hot", shading="auto")
        for nd in s["nodes"]:
            ax.plot(nd["cart"][0], nd["cart"][1], marker="o" if nd.get("chirality", 0) > 0 else "s", ms=3, mfc="none", mec="cyan", mew=0.6)
        ax.set_aspect("equal"); ax.set_title("%+g%% strain, (001) surface, $E=E_F$" % s["strain_percent"], fontsize=9)
        ax.set_xlabel("$k_x$ (1/$\\AA$)"); ax.set_ylabel("$k_y$ (1/$\\AA$)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=160); plt.close(fig)


if __name__ == "__main__":
    cases = load()
    table(cases)
    real = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    big = [-20.0, -10.0, -5.0, 0.0, 10.0, 20.0, 30.0]
    plot_nodes(cases, "nodes_realistic.png", max_abs=4)
    plot_nodes(cases, "nodes_all.png")
    plot_dos(cases, "dos_realistic.png", real)
    plot_dos(cases, "dos_thesis_strains.png", big)
    for side in ("l", "r"):
        plot_arcs(cases, f"arcs_realistic_{side}.png", real, side)
        plot_arcs(cases, f"arcs_thesis_strains_{side}.png", big, side)
