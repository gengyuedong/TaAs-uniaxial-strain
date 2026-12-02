#!/usr/bin/env python3
"""Direct DFT check: eigenvalues of bands N, N+1 along a straight k-line (Cartesian, 1/Angstrom), compared with the Wannier model.
Usage: dft_line.py <run_dir> <tag> x0 y0 z0 x1 y1 z1 npts [nproc]"""
import os, re, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tb
ENV = os.path.expanduser("~/weyl-env/root/envs/weyl/bin")
os.environ["PATH"] = ENV + ":" + os.environ["PATH"]; os.environ["OMP_NUM_THREADS"] = "1"

def run(run_dir, tag, k0, k1, n, nproc=4):
    import xml.etree.ElementTree as ET
    model = tb.TB(run_dir)
    kc = np.array([np.array(k0) + (np.array(k1) - np.array(k0)) * i / (n - 1) for i in range(n)])
    kr = model.cart2red(kc)
    txt = open(os.path.join(run_dir, "TaAs.scf.in")).read()
    txt = txt.replace("calculation = 'scf'", "calculation = 'bands'").replace("  noncolin", "  nbnd = 44\n  noncolin")
    txt = txt.replace("conv_thr = 1.0d-9", "conv_thr = 1.0d-11\n  diago_thr_init = 1.0d-9")
    txt = re.sub(r"K_POINTS automatic\n.*\n", "", txt)
    txt += "K_POINTS crystal\n%d\n" % n + "".join("%.10f %.10f %.10f 1.0\n" % tuple(k) for k in kr)
    open(os.path.join(run_dir, f"line_{tag}.in"), "w").write(txt)
    with open(os.path.join(run_dir, f"line_{tag}.out"), "w") as f:
        subprocess.run(f"mpirun -np {nproc} pw.x -nk {nproc} -in line_{tag}.in", shell=True, cwd=run_dir, stdout=f, stderr=subprocess.STDOUT, check=True)
    root = ET.parse(os.path.join(run_dir, "tmp", "TaAs.save", "data-file-schema.xml")).getroot()
    e = np.array([[float(x) * 27.211386245988 for x in ks.find("eigenvalues").text.split()] for ks in root.iter("ks_energies")]) - model.ef
    ew = model.eig(kr)
    out = np.column_stack([kc, e[:, 35], e[:, 36], ew[:, 15], ew[:, 16]])
    np.savetxt(os.path.join(run_dir, f"line_{tag}.dat"), out, header="kx ky kz (1/A)  E_N E_N+1 (DFT, eV rel. E_F)  E_N E_N+1 (Wannier)")
    return out

if __name__ == "__main__":
    a = sys.argv
    o = run(a[1], a[2], [float(x) for x in a[3:6]], [float(x) for x in a[6:9]], int(a[9]), int(a[10]) if len(a) > 10 else 4)
    gd = o[:, 4] - o[:, 3]; gw = o[:, 6] - o[:, 5]
    print("DFT gap: min %.3f meV at index %d ; Wannier gap: min %.3f meV at index %d" % (1000 * gd.min(), gd.argmin(), 1000 * gw.min(), gw.argmin()))
    for r, a_, b_ in zip(o, gd, gw):
        print("%.4f %.4f %.4f  DFT gap %7.3f  W gap %7.3f  dE_N %6.2f meV" % (r[0], r[1], r[2], 1000 * a_, 1000 * b_, 1000 * (r[3] - r[5])))
