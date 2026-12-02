#!/usr/bin/env python3
"""Leave-one-out test of strain interpolation: predict each interior DFT strain from its two neighbours.
Usage: interp_check.py [kind]  -> results/interp_error.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import critical, tb
kind = sys.argv[1] if len(sys.argv) > 1 else "nk8"
models = critical.load_models(kind)
keys = sorted(models)
worst_e = worst_g = 0.0; sp = 0.0; rows = []
for i in range(1, len(keys) - 1):
    lo, s, hi = keys[i - 1], keys[i], keys[i + 1]
    if hi - lo > 1.01:
        continue
    mix = tb.TB.mix(models[lo], models[hi], (s - lo) / (hi - lo))
    summ = json.load(open(os.path.join(models[s].dir, "summary.json")))
    de = []
    for n in summ["nodes"]:
        if abs(n.get("chirality", 0)) != 1 or (min(abs(n["cart"][0]), abs(n["cart"][1])) < 2e-3 and abs(n["cart"][2]) > 0.05):
            continue
        kr, gap, e = critical.refine(mix, np.array(n["direct"]))
        if gap < 1e-6:
            de.append(abs(e - n["E"]))
    dg = max(abs(critical.gmin_plane(mix, ax)[0] - critical.gmin_plane(models[s], ax)[0]) for ax in ("x", "y"))
    rows.append((s, hi - lo, 1000 * max(de), 1000 * dg))
    worst_e = max(worst_e, 1000 * max(de)); worst_g = max(worst_g, 1000 * dg); sp = max(sp, hi - lo)
    print("strain %+.1f from %+.1f,%+.1f: max node dE %.2f meV, dg %.2f meV" % (s, lo, hi, 1000 * max(de), 1000 * dg), flush=True)
json.dump({"spacing": sp, "max_node_meV": worst_e, "max_g_meV": worst_g, "rows": rows}, open(os.path.join(HERE, "..", "results", "interp_error.json"), "w"))
