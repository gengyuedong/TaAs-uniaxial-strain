#!/usr/bin/env python3
"""Transverse (Poisson) relaxation of TaAs under fixed strain along [100].

Scalar-relativistic PBE vc-relax in the conventional 8-atom cell. For strain 0 all cell lengths relax
(reference a0, c0). For strain eps the a axis is clamped at a0_PBE*(1+eps) and b, c relax.
Usage: poisson.py <nproc> <strain_percent> [<strain_percent> ...]   (0 must be run first)
Writes runs_poisson/eps_X/ and appends to runs_poisson/poisson.json {strain: [b/b0, c/c0]}.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "runs_poisson"))
PSEUDO = os.path.abspath(os.path.join(HERE, "..", "pseudo"))
ENV = os.path.expanduser("~/weyl-env/root/envs/weyl/bin")
os.environ["PATH"] = ENV + ":" + os.environ["PATH"]
os.environ["OMP_NUM_THREADS"] = "1"
A, C, U = 3.437, 11.656, 0.4176


def inp(a, b, c, dofree):
    pos = []
    for s, z0 in (("Ta", 0.0), ("As", U)):
        for x, y, z in ((0, 0, 0), (0, 0.5, 0.25), (0.5, 0.5, 0.5), (0.5, 0, 0.75)):
            pos.append("%s %.6f %.6f %.10f" % (s, x, y, (z + z0) % 1.0))
    return f"""&CONTROL
  calculation = 'vc-relax', prefix = 'TaAs', outdir = './tmp', pseudo_dir = '{PSEUDO}'
  forc_conv_thr = 1.0d-4, etot_conv_thr = 1.0d-6
/
&SYSTEM
  ibrav = 0, nat = 8, ntyp = 2, ecutwfc = 60, ecutrho = 480
  occupations = 'smearing', smearing = 'mv', degauss = 0.01
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
&IONS
/
&CELL
  cell_dofree = '{dofree}', press_conv_thr = 0.1
/
ATOMIC_SPECIES
Ta 180.94788 Ta.pbe-spn-kjpaw_psl.1.0.0.UPF
As 74.92160  As.pbe-n-kjpaw_psl.1.0.0.UPF
CELL_PARAMETERS angstrom
  {a:.10f} 0.0 0.0
  0.0 {b:.10f} 0.0
  0.0 0.0 {c:.10f}
ATOMIC_POSITIONS crystal
""" + "\n".join(pos) + "\nK_POINTS automatic\n8 8 3 0 0 0\n"


def final_cell(txt):
    m = re.findall(r"CELL_PARAMETERS \((.*?)\)\n\s*([-\d.]+)\s+[-\d.]+\s+[-\d.]+\n\s*[-\d.]+\s+([-\d.]+)\s+[-\d.]+\n\s*[-\d.]+\s+[-\d.]+\s+([-\d.]+)", txt)[-1]
    unit = m[0]
    f = 1.0
    if "alat" in unit:
        f = float(re.search(r"alat=\s*([\d.]+)", unit).group(1)) * 0.529177210903
    elif "bohr" in unit:
        f = 0.529177210903
    return [float(x) * f for x in m[1:]]


if __name__ == "__main__":
    nproc = int(sys.argv[1])
    os.makedirs(ROOT, exist_ok=True)
    jf = os.path.join(ROOT, "poisson.json")
    res = json.load(open(jf)) if os.path.exists(jf) else {}
    for s in sys.argv[2:]:
        eps = float(s) / 100
        d = os.path.join(ROOT, "eps_%+.1f" % float(s))
        os.makedirs(d, exist_ok=True)
        if eps == 0:
            text = inp(A, A, C, "all")
        else:
            a0, b0, c0 = res["ref"]
            text = inp(a0 * (1 + eps), b0, c0, "yz")
        open(os.path.join(d, "vc.in"), "w").write(text)
        with open(os.path.join(d, "vc.out"), "w") as f:
            r = subprocess.run(f"mpirun -np {nproc} pw.x -nk 2 -in vc.in", shell=True, cwd=d, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            print("FAILED", s, flush=True)
            continue
        a, b, c = final_cell(open(os.path.join(d, "vc.out")).read())
        if eps == 0:
            res["ref"] = [a, b, c]
        else:
            res["%+.1f" % float(s)] = [b / res["ref"][1], c / res["ref"][2]]
        json.dump(res, open(jf, "w"), indent=1)
        print("poisson", s, a, b, c, flush=True)
