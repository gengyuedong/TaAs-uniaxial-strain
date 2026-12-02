#!/usr/bin/env python3
"""Final data collection for every finished case: Weyl nodes by symmetry group, mirror-plane nodal rings, DOS.

Usage: collect.py            -> writes results/data.json and results/table.txt
Each case is identified by kind (strain | stress | biax | caxis) and its strain in percent.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mirror
import tb

RUNS = os.path.join(HERE, "..", "runs")
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)


def group(n):
    c = np.abs(n["cart"])
    return ("W1" if c[2] < 0.05 else "W2") + ("x" if c[0] > c[1] else "y")


def on_mirror(n, tol=2e-3):
    c = np.abs(n["cart"])
    return min(c[0], c[1]) < tol and c[2] > 0.05


def collect_case(d):
    s = json.load(open(os.path.join(d, "summary.json")))
    kind = os.path.basename(d).split("_")[0]
    cache = os.path.join(d, "rings.json")
    if os.path.exists(cache):
        rings = json.load(open(cache))
    else:
        model = tb.TB(d)
        rings = {ax: mirror.rings(model, ax) for ax in ("x", "y")}
        json.dump(rings, open(cache, "w"))
    weyl = [n for n in s["nodes"] if not on_mirror(n) and abs(n.get("chirality", 0)) == 1]
    odd = [n for n in s["nodes"] if not on_mirror(n) and abs(n.get("chirality", 0)) != 1]
    out = {"kind": kind, "strain": s["strain_percent"], "efermi": s["efermi"], "dos_ef": s["dos_at_ef"], "dir": d,
           "n_weyl": len(weyl), "chi_sum": int(sum(n["chirality"] for n in weyl)), "n_unclassified": len(odd),
           "weyl": weyl, "unclassified": odd, "groups": {}, "rings": {}}
    for g in ("W1x", "W1y", "W2x", "W2y"):
        m = [n for n in weyl if group(n) == g]
        if m:
            k = np.abs([n["cart"] for n in m])
            out["groups"][g] = {"count": len(m), "E_meV": float(1000 * np.mean([n["E"] for n in m])), "E_spread_meV": float(1000 * np.ptp([n["E"] for n in m])),
                                "k": k.mean(axis=0).tolist(), "k_spread": k.std(axis=0).max().item()}
    for ax in ("x", "y"):
        r = rings[ax]
        closed = [x for x in r["rings"] if x["closed"]]
        out["rings"][ax] = {"g_min_meV": 1000 * r["g_min"], "n_rings_quadrant": len(r["rings"]), "area": float(sum(x["area"] for x in r["rings"])),
                            "E_min_meV": 1000 * min([x["E_min"] for x in r["rings"]], default=float("nan")),
                            "E_max_meV": 1000 * max([x["E_max"] for x in r["rings"]], default=float("nan")),
                            "polygons": [x["polygon"] for x in r["rings"]], "all_closed": len(closed) == len(r["rings"])}
    return out


if __name__ == "__main__":
    data = []
    for f in sorted(glob.glob(os.path.join(RUNS, "*_*", "summary.json"))):
        d = os.path.dirname(f)
        if os.path.basename(d).startswith("_"):
            continue
        data.append(collect_case(d))
    data.sort(key=lambda c: (c["kind"], c["strain"]))
    json.dump(data, open(os.path.join(OUT, "data.json"), "w"))
    lines = []
    for c in data:
        g = c["groups"]
        gs = " | ".join("%s %2d %+7.1f" % (k, g[k]["count"], g[k]["E_meV"]) if k in g else "%s  0     --" % k for k in ("W1x", "W1y", "W2x", "W2y"))
        r = c["rings"]
        rs = " | ".join("M%s: g=%+6.2f meV, rings %d, area %.4f, E %.0f..%.0f" % (ax, r[ax]["g_min_meV"], r[ax]["n_rings_quadrant"], r[ax]["area"], r[ax]["E_min_meV"], r[ax]["E_max_meV"]) for ax in ("x", "y"))
        lines.append("%-6s %+5.1f%%  EF=%.4f  Weyl=%2d chi_sum=%+d other=%d | %s || %s || DOS(EF)=%.3f" % (c["kind"], c["strain"], c["efermi"], c["n_weyl"], c["chi_sum"], c["n_unclassified"], gs, rs, c["dos_ef"]))
    open(os.path.join(OUT, "table.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
