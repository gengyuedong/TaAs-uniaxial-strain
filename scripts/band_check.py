#!/usr/bin/env python3
"""Compare Wannier-interpolated bands (plain Fourier sum over TaAs_hr.dat, as WannierTools does)
with direct DFT bands along G-X-M-G-Z. Usage: band_check.py <run_dir> [nproc]"""
import os
import re
import subprocess
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ENV = os.path.expanduser("~/weyl-env/root/envs/weyl/bin")
os.environ["PATH"] = ENV + ":" + os.environ["PATH"]
os.environ["OMP_NUM_THREADS"] = "1"

PATH = [("G", (0, 0, 0)), ("X", (0.5, 0, 0)), ("M", (0.5, 0.5, 0)), ("G", (0, 0, 0)), ("Z", (0, 0, 0.5))]
NSEG = 30


def kpath():
    ks = []
    for (_, a), (_, b) in zip(PATH[:-1], PATH[1:]):
        for i in range(NSEG):
            ks.append(np.array(a) + (np.array(b) - np.array(a)) * i / NSEG)
    ks.append(np.array(PATH[-1][1]))
    return np.array(ks, dtype=float)


def read_hr(path):
    with open(path) as f:
        f.readline()
        nw = int(f.readline()); nr = int(f.readline())
        deg = []
        while len(deg) < nr:
            deg += [int(x) for x in f.readline().split()]
        data = np.loadtxt(f)
    R = data[:, :3].astype(int).reshape(nr, nw * nw, 3)[:, 0, :]
    H = (data[:, 5] + 1j * data[:, 6]).reshape(nr, nw, nw).transpose(0, 2, 1)
    return R, H, np.array(deg)


def wannier_bands(run_dir, ks):
    R, H, deg = read_hr(os.path.join(run_dir, "TaAs_hr_ws.dat"))
    out = []
    for k in ks:
        ph = np.exp(2j * np.pi * (R @ k)) / deg
        out.append(np.linalg.eigvalsh(np.tensordot(ph, H, axes=(0, 0))))
    return np.array(out)


def dft_bands(run_dir, ks, nproc):
    txt = open(os.path.join(run_dir, "TaAs.scf.in")).read()
    txt = txt.replace("calculation = 'scf'", "calculation = 'bands'")
    txt = txt.replace("  noncolin", "  nbnd = 56\n  noncolin")
    txt = re.sub(r"K_POINTS automatic\n.*\n", "", txt)
    txt += "K_POINTS crystal\n%d\n" % len(ks) + "".join("%.8f %.8f %.8f 1.0\n" % tuple(k) for k in ks)
    open(os.path.join(run_dir, "TaAs.bands.in"), "w").write(txt)
    with open(os.path.join(run_dir, "TaAs.bands.out"), "w") as f:
        subprocess.run(f"mpirun -np {nproc} pw.x -nk {nproc} -in TaAs.bands.in", shell=True, cwd=run_dir, stdout=f, stderr=subprocess.STDOUT, check=True)
    return read_xml_bands(run_dir)


def read_xml_bands(run_dir):
    import xml.etree.ElementTree as ET
    root = ET.parse(os.path.join(run_dir, "tmp", "TaAs.save", "data-file-schema.xml")).getroot()
    e = [[float(x) * 27.211386245988 for x in ks.find("eigenvalues").text.split()] for ks in root.iter("ks_energies")]
    return np.array(e)


if __name__ == "__main__":
    run_dir = os.path.abspath(sys.argv[1])
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 8
    ef = float(open(os.path.join(run_dir, "EFERMI")).read())
    ks = kpath()
    ew = wannier_bands(run_dir, ks) - ef
    ed = (read_xml_bands(run_dir) if "--reuse" in sys.argv else dft_bands(run_dir, ks, nproc)) - ef
    edv = ed[:, 20:52]  # the 32 bands of the Ta-d / As-p manifold start after 20 semicore spinor bands
    x = np.arange(len(ks))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, edv, color="k", lw=1.0)
    ax.plot(x, ew, color="r", lw=0.7, ls="--")
    ax.plot([], [], color="k", label="DFT"); ax.plot([], [], color="r", ls="--", label="Wannier")
    for i in range(len(PATH)):
        ax.axvline(i * NSEG, color="gray", lw=0.4)
    ax.set_xticks([i * NSEG for i in range(len(PATH))]); ax.set_xticklabels([p[0] for p in PATH])
    ax.axhline(0, color="gray", lw=0.4); ax.set_ylim(-2, 2); ax.set_ylabel("$E-E_F$ (eV)"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(run_dir, "band_check.png"), dpi=160)
    rep = []
    for lo, hi in ((-1.0, 1.0), (-0.5, 0.5), (-0.2, 0.2)):
        m = (edv > lo) & (edv < hi)
        diff = np.abs(ew - edv)[m]
        rep.append("window [%.1f, %.1f] eV: n=%d  mean |dE| = %.2f meV  max |dE| = %.2f meV" % (lo, hi, m.sum(), 1000 * diff.mean(), 1000 * diff.max()))
    open(os.path.join(run_dir, "band_check.txt"), "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))
