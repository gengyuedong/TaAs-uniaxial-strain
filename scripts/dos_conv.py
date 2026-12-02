#!/usr/bin/env python3
"""Convergence of the tight-binding DOS with k mesh (unstrained, production model). Writes results/dos_conv.json."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tb
m = tb.TB(os.path.join(HERE, "..", "runs", "nk8_+0.0"))
out = {}
for n in (40, 60, 80, 100, 120):
    t = time.time(); e = m.grid_eigs(n)
    e = e[1] if isinstance(e, tuple) else e
    x, d = tb.TB.dos(e, emin=-0.2, emax=0.2, ne=161, sigma=0.01)
    out[n] = d.tolist(); print(n, "%.0fs" % (time.time() - t), "DOS(EF)=%.4f" % d[80], flush=True)
out["x"] = x.tolist(); json.dump(out, open(os.path.join(HERE, "..", "results", "dos_conv.json"), "w"))
ref = np.array(out[120])
for n in (40, 60, 80, 100):
    print(n, "max |diff| vs 120^3 within +-150 meV: %.4f" % abs(np.array(out[n]) - ref)[20:141].max())
