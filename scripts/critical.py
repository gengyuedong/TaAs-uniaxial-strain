#!/usr/bin/env python3
"""Continuous strain dependence from strain-interpolated Hamiltonians (piecewise linear between DFT strains).

Tracks every Weyl point from zero strain outward and records the mirror-plane inversion function g_min.
Usage: critical.py [kind] [step_percent]   -> results/track_<kind>.json
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mirror
import tb

RUNS = os.path.join(HERE, "..", "runs")
OUT = os.path.join(HERE, "..", "results")


def load_models(kind):
    models = {}
    for d in glob.glob(os.path.join(RUNS, kind + "_*")):
        if os.path.exists(os.path.join(d, "TaAs_hr_ws.dat")) and os.path.exists(os.path.join(d, "summary.json")):
            models[float(os.path.basename(d).split("_")[1])] = tb.TB(d)
    if 0.0 not in models:
        models[0.0] = tb.TB(os.path.join(RUNS, "nk8_+0.0" if os.environ.get("NK8REF") else "strain_+0.0"))
    return models


def model_at(models, s):
    keys = sorted(models)
    if s in models:
        return models[s]
    lo = max(k for k in keys if k < s); hi = min(k for k in keys if k > s)
    return tb.TB.mix(models[lo], models[hi], (s - lo) / (hi - lo))


def refine(model, kred):
    r = minimize(lambda x: model.gap(x)[0], kred, method="Nelder-Mead",
                 options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 3000, "initial_simplex": np.asarray(kred) + 2e-3 * np.vstack([np.zeros(3), np.eye(3)])})
    e = model.eig(r.x)[0]
    return r.x, float(r.fun), float(0.5 * (e[tb.NOCC] + e[tb.NOCC - 1]))


def gmin_plane(model, axis, guess=None):
    """Minimum of the signed inversion gap on a mirror plane (coarse scan + simplex)."""
    def g(p):
        kc = np.array([p[0], 0.0, p[1]]) if axis == "y" else np.array([0.0, p[0], p[1]])
        ep, em = mirror.sector_bands(model, axis, kc)
        return min(em[8] - ep[7], ep[8] - em[7])
    if guess is None:
        u = np.linspace(0.55, 0.95, 21); w = np.linspace(0.2, 0.5, 16)
        vals = [(g((a, b)), a, b) for a in u for b in w]
        _, a, b = min(vals)
        guess = (a, b)
    r = minimize(g, guess, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
    return float(r.fun), r.x.tolist()


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "strain"
    step = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    models = load_models(kind)
    smax = min(4.0, max(models)); smin = max(-4.0, min(models))
    m0 = models[0.0]
    s0 = json.load(open(os.path.join(models[0.0].dir, "summary.json")))
    start = [n for n in s0["nodes"] if abs(n.get("chirality", 0)) == 1]
    rows = {}
    for sign in (1, -1):
        cur = [np.array(n["direct"]) for n in start]
        alive = [True] * len(cur)
        guess = {"x": None, "y": None}
        lim = smax if sign > 0 else -smin
        for i in range(0, int(round(lim / step)) + 1):
            s = round(sign * i * step, 6)
            if s in rows:
                continue
            m = model_at(models, s)
            nodes = []
            for j, k in enumerate(cur):
                if not alive[j]:
                    nodes.append(None)
                    continue
                kr, gap, e = refine(m, k)
                if gap > 1e-6:
                    alive[j] = False
                    nodes.append(None)
                    continue
                cur[j] = kr
                nodes.append({"cart": m.red2cart(m.fold(kr)).tolist(), "E": e, "chirality": start[j]["chirality"]})
            rg = {}
            for ax in ("x", "y"):
                val, pos = gmin_plane(m, ax, guess[ax])
                guess[ax] = pos
                rg[ax] = {"g_min": val, "pos": pos}
            rows[s] = {"strain": s, "nodes": nodes, "n_alive": int(sum(alive)), "rings": rg, "ef": m.ef}
            print("%+5.2f alive %2d  g_x %+7.2f  g_y %+7.2f meV" % (s, sum(alive), 1000 * rg["x"]["g_min"], 1000 * rg["y"]["g_min"]), flush=True)
    out = [rows[k] for k in sorted(rows)]
    json.dump({"kind": kind, "dft_strains": sorted(models), "rows": out}, open(os.path.join(OUT, "track_%s.json" % kind), "w"))
