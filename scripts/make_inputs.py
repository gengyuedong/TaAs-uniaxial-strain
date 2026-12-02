#!/usr/bin/env python3
"""Generate Quantum ESPRESSO + Wannier90 inputs for TaAs under uniaxial strain along [100].

Usage: make_inputs.py <run_dir> <strain_percent> [u_As]

Cell convention matches the WannierTools TaAs tutorial (open-source Hamiltonian):
  A1 = (a,0,0), A2 = (0,a,0), A3 = (-a/2,-a/2,c/2), a = 3.437 A, c = 11.656 A
Strain eps along x scales every x Cartesian component by (1+eps); y and z are held fixed.
"""
import os
import sys

A = float(os.environ.get('LATT_A', '3.437'))
C = float(os.environ.get('LATT_C', '11.656'))
NK_SCF = 8
NK_W = int(os.environ.get('NKW', '6'))
NBND = 72
PSEUDO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "pseudo"))


SY = 1.0  # transverse scale factors (Poisson relaxation); 1.0 = clamped
SZ = 1.0


def cell(eps):
    s = 1.0 + eps
    return [(A * s, 0.0, 0.0), (0.0, A * SY, 0.0), (-A / 2 * s, -A / 2 * SY, C / 2 * SZ)]


POS = None


def frac_positions(u):
    if POS is not None:
        return POS
    return [
        ("Ta", 0.25, 0.75, 0.50),
        ("Ta", 0.00, 0.00, 0.00),
        ("As", u + 0.25, u - 0.25, 2 * u - 0.5),
        ("As", u, u, 2 * u),
    ]


def kgrid(n):
    lines = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                lines.append((i / n, j / n, k / n))
    return lines


def pw_input(calc, eps, u, prefix="TaAs"):
    cp = cell(eps)
    out = []
    out.append("&CONTROL")
    out.append(f"  calculation = '{calc}'")
    out.append(f"  prefix = '{prefix}'")
    out.append("  outdir = './tmp'")
    out.append(f"  pseudo_dir = '{PSEUDO}'")
    out.append("  verbosity = 'high'")
    if calc == "relax":
        out.append("  forc_conv_thr = 1.0d-3")
    out.append("/")
    out.append("&SYSTEM")
    out.append("  ibrav = 0, nat = 4, ntyp = 2")
    out.append("  ecutwfc = 50, ecutrho = 400")
    out.append("  occupations = 'smearing', smearing = 'mv', degauss = 0.01")
    out.append("  noncolin = .true., lspinorb = .true.")
    if calc == "nscf":
        out.append(f"  nbnd = {NBND}")
        out.append("  nosym = .true., noinv = .true.")
    out.append("/")
    out.append("&ELECTRONS")
    out.append("  conv_thr = 1.0d-9" if calc != "nscf" else "  conv_thr = 1.0d-10")
    out.append("  mixing_beta = 0.4")
    if calc == "nscf":
        out.append("  diago_full_acc = .true.")
    out.append("/")
    if calc == "relax":
        out.append("&IONS\n/")
    out.append("ATOMIC_SPECIES")
    out.append("Ta 180.94788 Ta.rel-pbe-spn-kjpaw_psl.1.0.0.UPF")
    out.append("As 74.92160  As.rel-pbe-n-kjpaw_psl.1.0.0.UPF")
    out.append("CELL_PARAMETERS angstrom")
    for v in cp:
        out.append("  %.10f %.10f %.10f" % v)
    out.append("ATOMIC_POSITIONS crystal")
    for s, x, y, z in frac_positions(u):
        out.append("%s %.10f %.10f %.10f" % (s, x, y, z))
    if calc == "nscf":
        ks = kgrid(NK_W)
        out.append("K_POINTS crystal")
        out.append(str(len(ks)))
        w = 1.0 / len(ks)
        for k in ks:
            out.append("%.10f %.10f %.10f %.10e" % (k + (w,)))
    else:
        out.append("K_POINTS automatic")
        out.append(f"{NK_SCF} {NK_SCF} {NK_SCF} 0 0 0")
    return "\n".join(out) + "\n"


def win_input(eps, u, efermi=None, froz_max=None):
    cp = cell(eps)
    out = []
    out.append("num_wann = 32")
    out.append(f"num_bands = {NBND - 20}")
    out.append("exclude_bands = 1-20")
    out.append("spinors = .true.")
    out.append("num_iter = 0")
    out.append("dis_num_iter = 500")
    out.append("dis_conv_tol = 1.0e-10")
    if froz_max is not None:
        out.append("dis_froz_max = %.4f" % froz_max)
    out.append("write_hr = .true.")
    out.append("write_xyz = .true.")
    out.append("guiding_centres = .true.")
    if efermi is not None:
        out.append("fermi_energy = %.4f" % efermi)
    out.append("bands_plot = .true.")
    out.append("bands_num_points = 60")
    out.append("begin kpoint_path")
    out.append("G 0.0 0.0 0.0  X 0.5 0.0 0.0")
    out.append("X 0.5 0.0 0.0  M 0.5 0.5 0.0")
    out.append("M 0.5 0.5 0.0  G 0.0 0.0 0.0")
    out.append("G 0.0 0.0 0.0  Z 0.0 0.0 0.5")
    out.append("end kpoint_path")
    out.append("begin unit_cell_cart")
    out.append("ang")
    for v in cp:
        out.append("  %.10f %.10f %.10f" % v)
    out.append("end unit_cell_cart")
    out.append("begin atoms_frac")
    for s, x, y, z in frac_positions(u):
        out.append("%s %.10f %.10f %.10f" % (s, x, y, z))
    out.append("end atoms_frac")
    out.append("begin projections")
    out.append("Ta: d")
    out.append("As: p")
    out.append("end projections")
    out.append(f"mp_grid = {NK_W} {NK_W} {NK_W}")
    out.append("begin kpoints")
    for k in kgrid(NK_W):
        out.append("%.10f %.10f %.10f" % k)
    out.append("end kpoints")
    return "\n".join(out) + "\n"


P2W = """&inputpp
  outdir = './tmp'
  prefix = 'TaAs'
  seedname = 'TaAs'
  write_amn = .true.
  write_mmn = .true.
  write_unk = .false.
/
"""

if __name__ == "__main__":
    run_dir = sys.argv[1]
    eps = float(sys.argv[2]) / 100.0
    u = float(sys.argv[3]) if len(sys.argv) > 3 else 0.4176
    efermi = float(sys.argv[4]) if len(sys.argv) > 4 else None
    froz = float(sys.argv[5]) if len(sys.argv) > 5 else None
    os.makedirs(run_dir, exist_ok=True)
    for calc in ("relax", "scf", "nscf"):
        with open(os.path.join(run_dir, f"TaAs.{calc}.in"), "w") as f:
            f.write(pw_input(calc, eps, u))
    with open(os.path.join(run_dir, "TaAs.win"), "w") as f:
        f.write(win_input(eps, u, efermi, froz))
    with open(os.path.join(run_dir, "TaAs.p2w.in"), "w") as f:
        f.write(P2W)
    print("wrote inputs in", run_dir, "strain", eps, "u", u)
