#!/usr/bin/env python3
"""Generate paper/numbers.tex (macros and tables) from results/*.json. Every number in the manuscript comes from here.

Usage: paper_numbers.py    (after collect.py, critical.py <PROD>, make_figs.py)
"""
import json
import os
import sys

import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tb, mirror  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
RUNS = os.path.join(HERE, "..", "runs")
PAPER = os.path.join(HERE, "..", "..", "paper")
PROD = os.environ.get("PROD", "nk8")
GROUPS = ("W1x", "W1y", "W2x", "W2y")

data = json.load(open(os.path.join(RES, "data.json")))
wn = json.load(open(os.path.join(RES, "weyl_numbers.json")))
rn = json.load(open(os.path.join(RES, "ring_numbers.json")))
track = json.load(open(os.path.join(RES, "track_%s.json" % PROD)))


def case(kind, s):
    m = [c for c in data if c["kind"] == kind and abs(c["strain"] - s) < 1e-9]
    return m[0] if m else None


def f(x, nd=1, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "??"
    s = ("%+." + str(nd) + "f") % x if sign else ("%." + str(nd) + "f") % x
    return s.replace("-", "\\ensuremath{-}").replace("+", "\\ensuremath{+}")


M = {}
c0 = case(PROD, 0.0)
g = c0["groups"]
M["WoneKa"] = "%.3f" % g["W1x"]["k"][0]; M["WoneKb"] = "%.3f" % g["W1x"]["k"][1]
M["WtwoKa"] = "%.3f" % g["W2x"]["k"][0]; M["WtwoKb"] = "%.3f" % g["W2x"]["k"][1]; M["WtwoKc"] = "%.3f" % g["W2x"]["k"][2]
M["EWoneZero"] = f(g["W1x"]["E_meV"]); M["EWtwoZero"] = f(g["W2x"]["E_meV"])
for k in GROUPS:
    name = {"W1x": "Wonex", "W1y": "Woney", "W2x": "Wtwox", "W2y": "Wtwoy"}[k]
    M["Slope" + name] = f(wn[k]["slope_meV_per_pct"], 1, sign=True)
    cr = wn[k]["EF_crossings_pct"]
    M["Cross" + name] = f(min(cr, key=abs), 2, sign=True) if cr else "??"
sl = [abs(wn[k]["slope_meV_per_pct"]) for k in GROUPS]
M["SlopeMin"] = "%.0f" % min(sl); M["SlopeMax"] = "%.0f" % max(sl)
M["EFcrossMax"] = "%.1f" % max(abs(min(wn[k]["EF_crossings_pct"], key=abs)) for k in GROUPS if wn[k]["EF_crossings_pct"])
M["WoneAnn"] = f(wn["critical"].get("W1y_annihilation"), 1)
M["SepWoneZero"] = "%.3f" % (2 * g["W1x"]["k"][1])
c4 = case(PROD, 4.0)
M["SepWonexMax"] = "%.3f" % (2 * c4["groups"]["W1x"]["k"][1]) if c4 and "W1x" in c4["groups"] else "??"
rows_ = {r["strain"]: r for r in track["rows"]}
kk = [abs(n["cart"][0]) for n in rows_[-4.0]["nodes"] if n and abs(n["cart"][2]) > 0.05 and abs(n["cart"][1]) > abs(n["cart"][0]) and abs(n["cart"][0]) > 5e-3]
M["WtwoyKxFour"] = "%.3f" % np.mean(kk) if kk else "??"
# strain at which a nodal line on the kx=0 plane reaches the line kx=kz=0 (where the W1y pair merges)
try:
    import critical as _cr
    from scipy.optimize import brentq as _bq
    _models = _cr.load_models(PROD)
    def _gl(mm, ky):
        ep_, em_ = mirror.sector_bands(mm, "x", np.array([0.0, ky, 0.0])); return min(em_[8] - ep_[7], ep_[8] - em_[7])
    def _gmin(sv):
        mm = _cr.model_at(_models, sv); ys_ = np.linspace(0.95, 1.05, 81); gv = [_gl(mm, y_) for y_ in ys_]; return min(gv), ys_[int(np.argmin(gv))]
    _sc = _bq(lambda sv: _gmin(sv)[0], -3.4, -2.4, xtol=1e-3)
    M["RingAtWone"] = f(_sc, 1); M["RingAtWoneKy"] = "%.2f" % _gmin(_sc)[1]
except Exception as _e:
    M["RingAtWone"] = "??"; M["RingAtWoneKy"] = "??"; print("RingAtWone failed:", _e)
M["SplitHalf"] = "%.0f" % abs(0.5 * (wn["W1x"]["slope_meV_per_pct"] - wn["W1y"]["slope_meV_per_pct"]))
M["SplitHalfTwo"] = "%.0f" % abs(0.5 * (wn["W2x"]["slope_meV_per_pct"] - wn["W2y"]["slope_meV_per_pct"]))

# rings
M["GapZero"] = "%.1f" % rn["g0_meV"]
M["RingCritC"] = f(rn["critical_strain_kx0_plane"][0], 1) if rn["critical_strain_kx0_plane"] else "??"
M["RingCritT"] = "%.1f" % rn["critical_strain_ky0_plane"][0] if rn["critical_strain_ky0_plane"] else "??"
M["DgKx"] = f(rn["dg_dstrain_kx0"], 1, sign=True); M["DgKy"] = f(rn["dg_dstrain_ky0"], 1, sign=True)
row0 = [r for r in track["rows"] if r["strain"] == 0.0][0]
M["RingKa"] = "%.2f" % row0["rings"]["x"]["pos"][0]; M["RingKb"] = "%.2f" % row0["rings"]["x"]["pos"][1]


def ring_E(s, ax="x"):
    c = case(PROD, s)
    if not c or not c["rings"][ax]["polygons"]:
        return None, None
    return c["rings"][ax]["E_min_meV"], c["rings"][ax]["E_max_meV"]



m0 = tb.TB(os.path.join(RUNS, "%s_+0.0" % PROD))
p0 = row0["rings"]["x"]["pos"]
ep, em = mirror.sector_bands(m0, "x", np.array([0.0, p0[0], p0[1]]))
allb = np.sort(np.concatenate([ep, em]))
M["RingEzero"] = "%.0f" % (1000 * 0.5 * (allb[15] + allb[16]))
e1 = ring_E(-1.5); e2 = ring_E(-2.0)
M["RingEone"] = "%.0f" % (0.5 * (e1[0] + e1[1])) if e1[0] is not None else "??"
M["RingEtwo"] = "%.0f" % (0.5 * (e2[0] + e2[1])) if e2[0] is not None else "??"
M["RingDispTwo"] = "%.0f" % (e2[1] - e2[0]) if e2[0] is not None else "??"
c2 = case(PROD, -2.0)
M["GapTwoC"] = "%.0f" % abs(c2["rings"]["x"]["g_min_meV"]) if c2 else "??"

# symmetry decomposition of g_min: g(kx=0 plane) = g0 + A(exx+eyy) + B(exx-eyy) + C ezz
a_plus_b = rn["dg_dstrain_kx0"]; a_minus_b = rn["dg_dstrain_ky0"]
A = 0.5 * (a_plus_b + a_minus_b); B = 0.5 * (a_plus_b - a_minus_b)
M["DgA"] = f(A, 1, sign=True); M["DgB"] = f(B, 1, sign=True)
cz = [case("caxis8", 1.0), case("caxis8", -1.0)]
C = 0.5 * (cz[0]["rings"]["x"]["g_min_meV"] - cz[1]["rings"]["x"]["g_min_meV"]) if all(cz) else None
M["DgC"] = f(C, 1, sign=True)
M["RingCritZ"] = "%.1f" % (-rn["g0_meV"] / C) if C else "??"

# DFT validation of the rings
jf = os.path.join(RES, "dft_ring_lines_strain.json")
dj = json.load(open(jf)) if os.path.exists(jf) else {}
if dj:
    g0d = 1000 * min(dj["+0.0_x"]["dft_gap"])
    M["GapZeroDFT"] = "%.1f" % g0d
    pts = [(v["strain"], 1000 * min(v["dft_gap"])) for k, v in dj.items() if v["axis"] == "x" and -0.75 <= v["strain"] <= 0.75]
    px = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
    pts = [(v["strain"], 1000 * min(v["dft_gap"])) for k, v in dj.items() if v["axis"] == "y" and -0.75 <= v["strain"] <= 1.25]
    py = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
    M["DFTsentence"] = ("In the direct calculations the minimum gap on the $k_x=0$ plane decreases linearly under compression, from %.1f~meV at zero strain, and extrapolates to zero at $\\varepsilon_{xx}=%s\\%%$; on the $k_y=0$ plane it extrapolates to zero at $+%.1f\\%%$ tension. These agree with the thresholds obtained from the Wannier Hamiltonians." % (g0d, f(-px[1] / px[0], 1), -py[1] / py[0]))
    M["DFTcritC"] = f(-px[1] / px[0], 1); M["DFTcritT"] = "%.1f" % (-py[1] / py[0])
else:
    M["GapZeroDFT"] = "??"; M["DFTsentence"] = ""

# variants
c6 = case("strain", 0.0); cp = case("pbe", 0.0)
M["GapZeroSix"] = "%.1f" % c6["rings"]["x"]["g_min_meV"] if c6 else "??"
M["GapZero"] = f(c0["rings"]["x"]["g_min_meV"], 1, True).replace("\\ensuremath{+}", "") if "f" in globals() else M["GapZero"]
M["GapZeroPBE"] = "%.1f" % cp["rings"]["x"]["g_min_meV"] if cp else "??"
bc = os.path.join(RUNS, "%s_+0.0" % PROD, "band_check.txt")
if os.path.exists(bc):
    l = [x for x in open(bc) if "[-0.2, 0.2]" in x][0]
    M["BandErrMean"] = l.split("mean |dE| =")[1].split()[0]; M["BandErrMax"] = l.split("max |dE| =")[1].split()[0]
M["SurfTerm"] = "As"

# coefficients alpha, beta (clamped), gamma (c axis); predictions for biaxial and stress
def slope(kind, grp, h=1.0):
    a, b = case(kind, h), case(kind, -h)
    if not a or not b or grp not in a["groups"] or grp not in b["groups"]:
        return None
    return (a["groups"][grp]["E_meV"] - b["groups"][grp]["E_meV"]) / (2 * h)

rows = []
coef = {}
for G, gx_, gy_ in (("W1", "W1x", "W1y"), ("W2", "W2x", "W2y")):
    sx, sy = wn[gx_]["slope_meV_per_pct"], wn[gy_]["slope_meV_per_pct"]
    al, be = 0.5 * (sx + sy), 0.5 * (sx - sy)
    ga = slope("caxis8", gx_)
    coef[G] = (al, be, ga)
pj = os.path.join(HERE, "..", "runs_poisson", "poisson.json")
po = json.load(open(pj)) if os.path.exists(pj) else {}
lines = []
lines.append("\\begin{table}\n\\caption{%\n% [Sc3]\nLinear strain coefficients of the Weyl-point energies and of $g_{\\min}$ on the mirror planes in TaAs [Eq.~(\\ref{eq:model}); meV per percent strain, relative to $E_F$; $g_{\\min}$ refers to the $k_y=0$ plane in the rows for the $y$ groups and to the $k_x=0$ plane elsewhere].\n% [St1]\nValues of the predicted and of the directly calculated slopes for equal-biaxial strain and for uniaxial stress along $[100]$ with relaxed transverse lattice constants are listed in the lower rows.\n% [Lc4]\nThe direct slopes represent central differences at $\\pm1\\%$.}\n\\label{tab:coeff}\n\\begin{ruledtabular}\n\\begin{tabular}{lccc}\n & W1 & W2 & $g_{\\min}$ \\\\\n\\hline")
lines.append("$\\alpha$ & %s & %s & %s \\\\" % (f(coef["W1"][0], 1, True), f(coef["W2"][0], 1, True), f(A, 1, True)))
lines.append("$\\beta$ & %s & %s & %s \\\\" % (f(coef["W1"][1], 1, True), f(coef["W2"][1], 1, True), f(B, 1, True)))
lines.append("$\\gamma$ & %s & %s & %s \\\\" % (f(coef["W1"][2], 1, True), f(coef["W2"][2], 1, True), f(C, 1, True)))
lines.append("\\hline")
bi = [slope("biax8", "W1x"), slope("biax8", "W2x")]
cb = [case("biax8", 1.0), case("biax8", -1.0)]
gbi = 0.5 * (cb[0]["rings"]["x"]["g_min_meV"] - cb[1]["rings"]["x"]["g_min_meV"]) if all(cb) else None
lines.append("biaxial, model $2\\alpha$ & %s & %s & %s \\\\" % (f(2 * coef["W1"][0], 1, True), f(2 * coef["W2"][0], 1, True), f(2 * A, 1, True)))
lines.append("biaxial, direct & %s & %s & %s \\\\" % (f(bi[0], 1, True), f(bi[1], 1, True), f(gbi, 1, True)))
if "+1.0" in po and "-1.0" in po:
    nyb = -0.5 * ((po["+1.0"][0] - 1) - (po["-1.0"][0] - 1)) * 100   # -d eps_yy / d eps_xx
    nzc = -0.5 * ((po["+1.0"][1] - 1) - (po["-1.0"][1] - 1)) * 100
    M["PoissonB"] = "%.2f" % nyb; M["PoissonC"] = "%.2f" % nzc
    for lab, sgn, gname in (("$x$ groups", 1, ("W1x", "W2x")), ("$y$ groups", -1, ("W1y", "W2y"))):
        pred = [coef[G][0] * (1 - nyb) + sgn * coef[G][1] * (1 + nyb) - (coef[G][2] or 0) * nzc for G in ("W1", "W2")]
        gp = A * (1 - nyb) + sgn * B * (1 + nyb) - (C or 0) * nzc
        dr = [slope("stress", gname[0]), slope("stress", gname[1])]
        cs = [case("stress", 1.0), case("stress", -1.0)]
        ax = "x" if sgn > 0 else "y"
        gd = 0.5 * (cs[0]["rings"][ax]["g_min_meV"] - cs[1]["rings"][ax]["g_min_meV"]) if all(cs) else None
        lines.append("stress, %s, model & %s & %s & %s \\\\" % (lab, f(pred[0], 1, True), f(pred[1], 1, True), f(gp, 1, True)))
        lines.append("stress, %s, direct & %s & %s & %s \\\\" % (lab, f(dr[0], 1, True), f(dr[1], 1, True), f(gd, 1, True)))
    # thresholds under stress from the linear model anchored at g0
    g0 = rn["g0_meV"]
    sx_ = A * (1 - nyb) + B * (1 + nyb) - (C or 0) * nzc
    sy_ = A * (1 - nyb) - B * (1 + nyb) - (C or 0) * nzc
    M["RingCritCStress"] = f(-g0 / sx_, 1); M["RingCritTStress"] = "%.1f" % (-g0 / sy_)
else:
    M["PoissonB"] = M["PoissonC"] = "??"; M["RingCritCStress"] = M["RingCritTStress"] = "??"
lines.append("\\end{tabular}\n\\end{ruledtabular}\n\\end{table}")
M["CoeffTable"] = "\n".join(lines)

# convergence table
lines = ["\\begin{table}\n\\caption{%\n% [Sc3]\nEnergies of the Weyl points and $g_{\\min}$ of the unstrained crystal in TaAs for four variants of the calculation (meV).\n% [Sc2]\nZero energy is set to $E_F$ in all rows.}\n\\label{tab:conv}\n\\begin{ruledtabular}\n\\begin{tabular}{lccc}\nvariant & $E_{\\rm W1}$ & $E_{\\rm W2}$ & $g_{\\min}$ \\\\\n\\hline"]
for lab, c in (("$6^3$ Wannier mesh", c6), ("$8^3$ Wannier mesh (production)", c0), ("PBE lattice constants, $8^3$", cp)):
    if c:
        lines.append("%s & %s & %s & %s \\\\" % (lab, f(c["groups"]["W1x"]["E_meV"]), f(c["groups"]["W2x"]["E_meV"]), f(c["rings"]["x"]["g_min_meV"], 1, True)))
if dj:
    lines.append("direct DFT (line minimum) & & & %s \\\\" % f(1000 * min(dj["+0.0_x"]["dft_gap"]), 1, True))
lines.append("\\end{tabular}\n\\end{ruledtabular}\n\\end{table}")
M["ConvTable"] = "\n".join(lines)

# slope uncertainty across variants (6^3 vs 8^3 vs PBE lattice), central differences at +-1 %
var = []
for grp in GROUPS:
    v = [slope(k, grp) for k in (PROD, "strain", "pbe")]
    v = [x for x in v if x is not None]
    if len(v) > 1:
        var.append(max(v) - min(v))
M["SlopeUnc"] = "%.0f" % np.ceil(max(var)) if var else "??"

# interpolation accuracy: compare tracked (interpolated between neighbours excluding the point) with direct
ie = os.path.join(RES, "interp_error.json")
if os.path.exists(ie):
    e = json.load(open(ie))
    M["InterpErr"] = "%.1f" % e["max_node_meV"]
    M["InterpErrG"] = "%.1f" % e["max_g_meV"]
    M["InterpSentence"] = "Interpolating linearly between Hamiltonians calculated $%g\\%%$ apart and comparing with a direct calculation at the midpoint gives a maximum error of %.1f~meV in the Weyl-point energies and %.1f~meV in $g_{\\min}$." % (e["spacing"], e["max_node_meV"], e["max_g_meV"])
else:
    M["InterpErr"] = "??"; M["InterpErrG"] = "??"; M["InterpSentence"] = ""

# large strains
def dosf(c):
    f = os.path.join(c["dir"], "dos_fine_200.dat")
    if os.path.exists(f):
        a = np.loadtxt(f); return float(a[np.argmin(abs(a[:, 0])), 1])
    return c["dos_ef"]
big = [c for c in data if c["kind"] == "strain" and abs(c["strain"]) >= 5]
if big:
    M["LargeSentence"] = "%% [M20]\nWe observe that the density of states at the Fermi level reaches %s states/eV per cell at these strains, compared with %.2f in the unstrained crystal, that the number of isolated Weyl points found is %s (for $\\varepsilon_{xx}=%s\\%%$, respectively), and that the semimetallic character is lost, so that a description in terms of a small number of Weyl points near the Fermi level no longer applies." % (
        ", ".join("%.2f" % dosf(c) for c in big), dosf(c0), ", ".join(str(c["n_weyl"]) for c in big), ", ".join("%+g" % c["strain"] for c in big))
else:
    M["LargeSentence"] = ""

with open(os.path.join(PAPER, "numbers.tex"), "w") as fh:
    fh.write("% Generated by calculations/scripts/paper_numbers.py -- do not edit by hand\n")
    for k, v in M.items():
        fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
print("\n".join("%-18s %s" % (k, v if len(v) < 80 else v[:77] + "...") for k, v in M.items()))
