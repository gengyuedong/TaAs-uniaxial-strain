#!/usr/bin/env python3
"""Run one TaAs strain case end to end: relax -> scf -> nscf -> pw2wannier90 -> wannier90.

Usage: run_case.py <strain_percent> [nproc]
"""
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_inputs as mi

ENV = os.path.expanduser("~/weyl-env/root/envs/weyl/bin")
os.environ["PATH"] = ENV + ":" + os.environ["PATH"]
os.environ["OMP_NUM_THREADS"] = "1"


def run(cmd, out, cwd):
    t = time.time()
    with open(os.path.join(cwd, out), "w") as f:
        r = subprocess.run(cmd, shell=True, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    print(f"  {out}: exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"FAILED: {cmd}")


def final_positions(text):
    blocks = re.findall(r"ATOMIC_POSITIONS \(crystal\)\n((?:\s*[A-Z][a-z]?\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\n)+)", text)
    pos = []
    for line in blocks[-1].strip().splitlines():
        s, x, y, z = line.split()[:4]
        pos.append((s, float(x), float(y), float(z)))
    return pos


def fermi(text):
    return float(re.findall(r"the Fermi energy is\s+([-\d.]+)", text)[-1])


if __name__ == "__main__":
    strain = float(sys.argv[1])
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    kind = sys.argv[3] if len(sys.argv) > 3 else "strain"
    if kind == "stress":
        import json
        pj = json.load(open(os.path.join(HERE, "..", "runs_poisson", "poisson.json")))
        mi.SY, mi.SZ = pj["%+.1f" % strain]
        print("transverse scale factors", mi.SY, mi.SZ, flush=True)
    if kind.startswith("biax"):      # equal in-plane strain, c clamped (keeps C4)
        mi.SY = 1.0 + strain / 100.0
    if kind.startswith("caxis"):     # strain along c only
        mi.SZ = 1.0 + strain / 100.0
    d = os.path.join(HERE, "..", "runs", "%s_%+.1f" % (kind, strain))
    d = os.path.abspath(d)
    os.makedirs(d, exist_ok=True)
    eps = 0.0 if kind.startswith("caxis") else strain / 100.0
    print("lattice", mi.A, mi.C, "Wannier mesh", mi.NK_W, flush=True)
    mpi = f"mpirun -np {nproc}"
    print("case", strain, "->", d, flush=True)

    reuse = os.environ.get("REUSE_FROM")
    src = os.path.join(HERE, "..", "runs", "%s_%+.1f" % (reuse, strain)) if reuse else None
    if src and os.path.exists(os.path.join(src, "tmp", "TaAs.save", "charge-density.hdf5")):
        import shutil
        print("reusing relaxation and SCF from", src, flush=True)
        mi.POS = [(l.split()[0],) + tuple(float(x) for x in l.split()[1:4]) for l in open(os.path.join(src, "relaxed_positions.txt"))]
        for f in ("relaxed_positions.txt", "EFERMI", "TaAs.scf.in", "TaAs.scf.out", "TaAs.relax.out"):
            shutil.copy(os.path.join(src, f), d)
        os.makedirs(os.path.join(d, "tmp", "TaAs.save"), exist_ok=True)
        for f in os.listdir(os.path.join(src, "tmp", "TaAs.save")):
            if not f.startswith("wfc"):
                shutil.copy(os.path.join(src, "tmp", "TaAs.save", f), os.path.join(d, "tmp", "TaAs.save"))
        ef = float(open(os.path.join(d, "EFERMI")).read())
    else:
        open(os.path.join(d, "TaAs.relax.in"), "w").write(mi.pw_input("relax", eps, 0.4176))
        run(f"{mpi} pw.x -nk 4 -in TaAs.relax.in", "TaAs.relax.out", d)
        txt = open(os.path.join(d, "TaAs.relax.out")).read()
        mi.POS = final_positions(txt)
        with open(os.path.join(d, "relaxed_positions.txt"), "w") as f:
            for p in mi.POS:
                f.write("%s %.10f %.10f %.10f\n" % p)

        open(os.path.join(d, "TaAs.scf.in"), "w").write(mi.pw_input("scf", eps, None))
        run(f"{mpi} pw.x -nk 4 -in TaAs.scf.in", "TaAs.scf.out", d)
        ef = fermi(open(os.path.join(d, "TaAs.scf.out")).read())
        open(os.path.join(d, "EFERMI"), "w").write("%.4f\n" % ef)

    open(os.path.join(d, "TaAs.nscf.in"), "w").write(mi.pw_input("nscf", eps, None))
    run(f"{mpi} pw.x -nk 8 -in TaAs.nscf.in", "TaAs.nscf.out", d)

    open(os.path.join(d, "TaAs.win"), "w").write(mi.win_input(eps, None, efermi=ef, froz_max=ef + 1.0))
    open(os.path.join(d, "TaAs.p2w.in"), "w").write(mi.P2W)
    run("wannier90.x -pp TaAs", "w90pp.log", d)
    run(f"{mpi} pw2wannier90.x -in TaAs.p2w.in", "TaAs.p2w.out", d)
    run("wannier90.x TaAs", "w90.log", d)
    # free disk space: wavefunctions and overlap matrices are not needed once the Hamiltonian is written
    import glob
    for f in glob.glob(os.path.join(d, "tmp", "TaAs.save", "wfc*")) + [os.path.join(d, x) for x in ("TaAs.mmn", "TaAs.amn", "TaAs.chk")]:
        if os.path.exists(f):
            os.remove(f)
    print("done", strain, "EF", ef, flush=True)
