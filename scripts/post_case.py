#!/usr/bin/env python3
"""Post-process one finished strain case with WannierTools: Weyl nodes, chiralities, DOS, (001) surface arcs.

Usage: post_case.py <strain_percent> [nproc]
Writes runs/strain_X/summary.json
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.path.expanduser("~/weyl-env/root/envs/weyl/bin")
WT = os.path.expanduser("~/weyl-env/wannier_tools/bin/wt.x")
os.environ["PATH"] = ENV + ":" + os.environ["PATH"]
os.environ["OMP_NUM_THREADS"] = "1"


def wt(run_dir, mode, nproc, extra=None, tag=None):
    args = [sys.executable, os.path.join(HERE, "make_wt.py"), run_dir, mode]
    if extra is not None or tag is not None:
        args.append(extra or "")
    if tag is not None:
        args.append(tag)
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    d = os.path.join(run_dir, "wt_" + (tag or mode))
    done = os.path.join(d, "WT.out")
    if os.path.exists(done) and "See you next time" in open(done).read():
        return d
    with open(os.path.join(d, "wt.log"), "w") as f:
        subprocess.run(f"mpirun -np {nproc} {WT}", shell=True, cwd=d, stdout=f, stderr=subprocess.STDOUT)
    return d


if __name__ == "__main__":
    strain = float(sys.argv[1])
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    kind = sys.argv[3] if len(sys.argv) > 3 else "strain"
    run_dir = os.path.abspath(os.path.join(HERE, "..", "runs", "%s_%+.1f" % (kind, strain)))
    if not os.path.exists(os.path.join(run_dir, "TaAs_hr_ws.dat")):
        sys.path.insert(0, HERE)
        import fix_hr
        fix_hr.main(run_dir)
    summ = {"strain_percent": strain, "efermi": float(open(os.path.join(run_dir, "EFERMI")).read())}

    sys.path.insert(0, HERE)
    import numpy as np
    import tb
    model = tb.TB(run_dir)
    cand, (kgrid, egrid) = model.find_nodes(n=40, seed_gap=0.1)
    nodes = [n for n in cand if n["gap"] < 1e-5]
    summ["gap_minima"] = [n for n in cand if n["gap"] >= 1e-5]
    x, dd = model.dos(egrid)
    np.savetxt(os.path.join(run_dir, "dos_tb.dat"), np.column_stack([x, dd]), header="E-EF (eV)   DOS (states/eV/cell), 40^3 k, Gaussian 10 meV")
    summ["dos_at_ef"] = float(dd[np.argmin(abs(x))])
    summ["n_nodes"] = len(nodes)

    if nodes:
        nf = os.path.join(run_dir, "nodes_direct.txt")
        with open(nf, "w") as f:
            for n in nodes:
                f.write("%.8f %.8f %.8f\n" % tuple(n["direct"]))
        d = wt(run_dir, "chirality", min(nproc, 4), extra=nf)
        txt = open(os.path.join(d, "WT.out")).read()
        m = re.search(r"Chiralities\n#.*\n((?:\s*[-\d. ]+\n)+)", txt)
        chi = [int(l.split()[-1]) for l in m.group(1).strip().splitlines()] if m else []
        for n, c in zip(nodes, chi):
            n["chirality"] = c
        summ["chirality_sum"] = sum(chi)
        summ["n_nonzero_chirality"] = sum(1 for c in chi if c != 0)
    summ["nodes"] = nodes

    wt(run_dir, "arc", nproc, extra="0.0")
    json.dump(summ, open(os.path.join(run_dir, "summary.json"), "w"), indent=1)
    print("post", strain, "nodes", summ["n_nodes"], "chi_sum", summ.get("chirality_sum"), "nonzero", summ.get("n_nonzero_chirality"), "DOS(EF)", summ["dos_at_ef"], flush=True)
