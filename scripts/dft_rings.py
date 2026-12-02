#!/usr/bin/env python3
"""Direct-DFT lines through the mirror-plane gap minimum for each strain (validates ring formation without Wannier interpolation).
Usage: dft_rings.py <kind> <nproc> s1 s2 ...   -> results/dft_ring_lines_<kind>.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dft_line, tb, critical
RUNS = os.path.join(HERE, "..", "runs"); OUT = os.path.join(HERE, "..", "results")
kind = sys.argv[1]; nproc = int(sys.argv[2])
jf = os.path.join(OUT, "dft_ring_lines_%s.json" % kind)
res = json.load(open(jf)) if os.path.exists(jf) else {}
for s in sys.argv[3:]:
    s = float(s)
    d = os.path.join(RUNS, "%s_%+.1f" % (kind, s))
    model = tb.TB(d)
    for ax in ("x", "y"):
        key = "%+.1f_%s" % (s, ax)
        if key in res:
            continue
        g, pos = critical.gmin_plane(model, ax)
        u = np.linspace(pos[0] - 0.07, pos[0] + 0.07, 57)
        k0 = [u[0], 0.0, pos[1]] if ax == "y" else [0.0, u[0], pos[1]]
        k1 = [u[-1], 0.0, pos[1]] if ax == "y" else [0.0, u[-1], pos[1]]
        o = dft_line.run(d, "ring_" + ax, k0, k1, len(u), nproc)
        gd = o[:, 4] - o[:, 3]; gw = o[:, 6] - o[:, 5]
        res[key] = {"strain": s, "axis": ax, "wannier_gmin": g, "pos": pos, "u": u.tolist(), "dft_gap": gd.tolist(), "wannier_gap": gw.tolist(),
                    "dft_EN": o[:, 3].tolist(), "dft_EN1": o[:, 4].tolist()}
        json.dump(res, open(jf, "w"))
        print(key, "Wannier g_min %.2f meV | DFT line gap min %.3f meV, minima count %d" % (1000 * g, 1000 * gd.min(), int(((gd[1:-1] < gd[:-2]) & (gd[1:-1] < gd[2:]) & (gd[1:-1] < 1.5e-3)).sum())), flush=True)
