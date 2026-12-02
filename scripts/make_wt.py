#!/usr/bin/env python3
"""Write a WannierTools wt.in for a finished TaAs strain case.

Usage: make_wt.py <run_dir> <mode> [extra]
  modes: bands | nodes | chirality | arc | dos
Reads TaAs.win (cell, positions) and EFERMI from <run_dir>; writes <run_dir>/wt_<mode>/wt.in
with a symlink to TaAs_hr.dat.
"""
import os
import re
import sys


def read_win(path):
    txt = open(path).read()
    cell = re.search(r"begin unit_cell_cart\s*\n\s*ang\s*\n(.*?)end unit_cell_cart", txt, re.S).group(1).strip()
    atoms = re.search(r"begin atoms_frac\s*\n(.*?)end atoms_frac", txt, re.S).group(1).strip()
    return cell, atoms


def wt_input(run_dir, mode, extra=None):
    cell, atoms = read_win(os.path.join(run_dir, "TaAs.win"))
    ef = float(open(os.path.join(run_dir, "EFERMI")).read())
    flags = {
        "bands": "BulkBand_calc = T",
        "nodes": "FindNodes_calc = T",
        "chirality": "WeylChirality_calc = T",
        "arc": "SlabArc_calc = T",
        "dos": "DOS_calc = T",
        "ss": "SlabSS_calc = T",
    }[mode]
    out = []
    out.append("&TB_FILE\nHrfile = 'TaAs_hr_ws.dat'\nPackage = 'QE'\n/")
    out.append("&CONTROL\n" + flags + "\n/")
    out.append("&SYSTEM\nNumOccupied = 16\nSOC = 1\nE_FERMI = %.4f\n/" % ef)
    par = ["&PARAMETERS"]
    if mode == "nodes":
        par += ["Nk1 = 8", "Nk2 = 8", "Nk3 = 8", "Gap_threshold = 0.0001"]
    elif mode == "chirality":
        par += ["Nk1 = 41", "Nk2 = 41", "Nk3 = 41"]
    elif mode == "arc":
        par += ["Eta_Arc = 0.002", "E_arc = %s" % (extra or "0.0"), "OmegaNum = 201", "OmegaMin = -0.4", "OmegaMax = 0.4",
                "Nk1 = 141", "Nk2 = 141", "NP = 2"]
    elif mode == "ss":
        par += ["Eta_Arc = 0.002", "OmegaNum = 241", "OmegaMin = -0.20", "OmegaMax = 0.20", "Nk1 = 121", "NP = 2"]
    elif mode == "dos":
        par += ["OmegaNum = 401", "OmegaMin = -1.0", "OmegaMax = 1.0", "Nk1 = 40", "Nk2 = 40", "Nk3 = 40", "Eta_Arc = 0.02"]
    else:
        par += ["Nk1 = 101"]
    par.append("/")
    out.append("\n".join(par))
    out.append("LATTICE\nAngstrom\n" + cell)
    out.append("ATOM_POSITIONS\n4\nDirect\n" + atoms)
    out.append("PROJECTORS\n5 5 3 3\nTa dz2 dxz dyz dx2-y2 dxy\nTa dz2 dxz dyz dx2-y2 dxy\nAs pz px py\nAs pz px py")
    out.append("SURFACE\n 1 0 0\n 0 1 0")
    out.append("KPATH_BULK\n4\nG 0.0 0.0 0.0 X 0.5 0.0 0.0\nX 0.5 0.0 0.0 M 0.5 0.5 0.0\nM 0.5 0.5 0.0 G 0.0 0.0 0.0\nG 0.0 0.0 0.0 Z 0.0 0.0 0.5")
    out.append("KPATH_SLAB\n2\nX 0.5 0.0 G 0.0 0.0\nG 0.0 0.0 Y 0.0 0.5")
    out.append("KPLANE_SLAB\n-0.5 -0.5\n 1.0  0.0\n 0.0  1.0")
    out.append("KCUBE_BULK\n-0.50 -0.50 -0.50\n 1.00  0.00  0.00\n 0.00  1.00  0.00\n 0.00  0.00  1.00")
    if mode == "chirality" and extra:
        nodes = [l for l in open(extra).read().strip().splitlines() if l.strip()]
        out.append("WEYL_CHIRALITY\n%d\nDirect\n0.004\n" % len(nodes) + "\n".join(nodes))
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    run_dir, mode = sys.argv[1], sys.argv[2]
    extra = sys.argv[3] if len(sys.argv) > 3 else None
    tag = sys.argv[4] if len(sys.argv) > 4 else mode
    d = os.path.join(run_dir, "wt_" + tag)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "wt.in"), "w").write(wt_input(run_dir, mode, extra))
    link = os.path.join(d, "TaAs_hr_ws.dat")
    if not os.path.lexists(link):
        os.symlink(os.path.join("..", "TaAs_hr_ws.dat"), link)
    print("wrote", os.path.join(d, "wt.in"))
