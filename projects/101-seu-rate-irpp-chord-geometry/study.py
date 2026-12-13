# Astron Built this AP
# Project 101 | Radiation shielding and effects | Heavy-ion SEU rate: exact RPP chord geometry, IRPP and the Petersen figure of merit
# Author: Aditya (aditya-astron)
# Date: 2026-12-13 IST
"""
SEU rate study for an SRAM cell characterised by a heavy-ion Weibull fit.

1. Exact chord distributions from the box covariogram vs ray tracing.
2. Rate integrator vs closed forms and Monte Carlo.
3. Reference cell: IRPP vs single-threshold RPP vs Petersen FOM.
4. How the unknown sensitive depth moves the answer.
5. When the thin-plate figure of merit holds, and why it overpredicts
   for real cell sizes: grazing chords are capped by the lateral dimension.
"""
import numpy as np
from seu_rate import (Box, Sphere, LETSpectrum, Weibull, rpp_rate, irpp_rate,
                      fom_rate, plate_rate, mc_rate, K_PC_PER_UM, SEC_PER_DAY)

rng = np.random.default_rng(20261213)


def section(t):
    print("\n" + t + "\n" + "-" * len(t))


section("1. Chord distributions: covariogram vs identities and ray tracing")
print(f"charge per unit LET in Si: {K_PC_PER_UM:.5f} pC/um per MeV cm^2/mg "
      f"(1 pC/um = {1 / K_PC_PER_UM:.1f} MeV cm^2/mg)")
print(" box (um)            <s> err     <s^4> err   Fbar(0+)-1  max|Fbar - MC|  (2e6 chords)")
for dims in [(1, 1, 1), (3, 2, 0.5), (1.41, 1.41, 0.3), (10, 10, 0.2)]:
    b = Box(*dims)
    e1 = b.chord_moment(1) / (4 * b.V / b.S) - 1
    e4 = b.chord_moment(4) / (12 * b.V ** 2 / (np.pi * b.S)) - 1
    s = np.sort(b.sample_chords(2_000_000, rng))
    r = np.linspace(0, b.diag, 400)
    emp = 1 - np.searchsorted(s, r, side="right") / s.size
    dev = np.max(np.abs(b.fbar(r) - emp))
    print(f" {str(dims):18s} {e1:9.1e} {e4:11.1e} {b.fbar(1e-12)[0] - 1:9.1e}"
          f" {dev:12.2e}")
p = Box(10, 10, 0.2)
print(" thin plate 10x10x0.2: Fbar(r)/(t/r)^2 at r = 0.4, 1, 2 um:",
      ", ".join(f"{p.fbar(r)[0] / (0.2 / r) ** 2:.3f}" for r in (0.4, 1.0, 2.0)),
      "(-> 1 as t/r and r/a -> 0)")

section("2. Rate integral: closed forms and Monte Carlo")
pl = LETSpectrum(g1=1.8, Lk=1e7, Lmax=1e7, Lmin=1e-3)
b = Box(2.0, 1.5, 0.7)
for L0 in (5.0, 20.0):
    ex = np.pi * b.S * 1e-8 * pl.A * (0.7 * L0) ** -1.8 * b.chord_moment(1.8)
    print(f" pure L^-1.8, box, L0 = {L0:4.1f}: rel err vs A <s^g> (c L0)^-g = "
          f"{rpp_rate(b, pl, L0, 0.7) / ex - 1:.1e}")
sph = Sphere(0.8)
ex = np.pi * sph.S * 1e-8 * pl.A * (10 / 1.6) ** -1.8 * 2 / 3.8
print(f" pure L^-1.8, sphere R = 0.8 um: rel err vs 2/(g+2) closed form = "
      f"{rpp_rate(sph, pl, 10.0, 1.0) / ex - 1:.1e}")
spec = LETSpectrum(g1=2.0)
for L0 in (3.0, 15.0, 40.0):
    r = rpp_rate(b, spec, L0, 0.7)
    m, se = mc_rate(b, spec, L0, 0.7, 4_000_000, rng)
    print(f" model spectrum, L0 = {L0:4.1f}: quadrature {r:.4e}/s, MC {m:.4e} +- {se:.1e}"
          f" ({(m - r) / se:+.2f} sigma)")
wb = Weibull(1.0, 15.0, 1.5, 2e-8)
r32, r64, r128 = (irpp_rate(wb, spec, 1.0, nodes_u=n) for n in (32, 64, 128))
print(f" IRPP Weibull quadrature 32/64/128 nodes: rel change {r32 / r128 - 1:.1e},"
      f" {r64 / r128 - 1:.1e}")

section("3. Model environment and reference cell")
print(" Spectrum: I(>L) = A L^-g1 to the iron knee Lk = 28, then (L/Lk)^-10 to 100;")
print(" A set so the thin-plate constant 2 pi M2 is 200 per day, the size of Petersen's")
print(" GEO solar-minimum constant. Absolute rates belong to this model spectrum.")
print("  g1   I(>1)     I(>10)    I(>28)   omnidirectional, per cm^2 day")
for g in (1.5, 2.0, 2.5):
    sp = LETSpectrum(g1=g)
    f = 4 * np.pi * SEC_PER_DAY
    print(f"  {g:3.1f} {sp.I(1.0) * f:8.3f} {sp.I(10.0) * f:9.4f} {sp.I(28.0) * f:9.5f}")
print(f"\n Cell: Weibull Lth = {wb.Lth}, W = {wb.w}, s = {wb.s}, sigma_sat = {wb.sat:.0e} cm^2"
      f" (1.41 x 1.41 um), L_0.25 = {wb.L25:.2f}")
day = SEC_PER_DAY
r_irpp = irpp_rate(wb, spec, 1.0) * day
r_fom = fom_rate(wb, 200.0) * day
side = np.sqrt(2.0)
cell = Box(side, side, 1.0)
r_th = rpp_rate(cell, spec, wb.Lth, 1.0) * day
r_25 = rpp_rate(cell, spec, wb.L25, 1.0) * day
print(f" depth 1 um, Qcrit at L_0.25 = {K_PC_PER_UM * wb.L25 * 1.0 * 1e3:.1f} fC")
print(f"  IRPP (Weibull)          {r_irpp:.3e} upsets/bit-day")
print(f"  RPP step at Lth         {r_th:.3e}  ({r_th / r_irpp:.2f} x IRPP)")
print(f"  RPP step at L_0.25      {r_25:.3e}  ({r_25 / r_irpp:.2f} x IRPP)")
print(f"  Petersen FOM, C = 200   {r_fom:.3e}  ({r_fom / r_irpp:.2f} x IRPP)")
print(f"  4 Gbit memory: {r_irpp * 4 * 2 ** 30:.0f} upsets/day (IRPP) vs"
      f" {r_fom * 4 * 2 ** 30:.0f} (FOM)")

section("4. Sensitive depth: same Weibull, depth unknown")
print("  depth um   t/a    IRPP /bit-day   vs 1 um   C_eff = R L25^2/sigma")
for t in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
    r = irpp_rate(wb, spec, t) * day
    print(f"  {t:7.2f} {t / side:6.3f}   {r:.3e}      {r / r_irpp:5.2f}    "
          f"{r * wb.L25 ** 2 / wb.sat:6.1f}")

section("5. Thin plate vs finite cell: where the 1/L^2 law comes from and fails")
print(" Step threshold, square 1.41 um cell; ratio of RPP to the thin-plate formula")
print("  L0    plate/FOM   t=0.01  0.03   0.1    0.3    1.0 um")
for L0 in (5.0, 15.0, 31.0, 50.0):
    pr = plate_rate(wb.sat, spec, L0)
    rs = [rpp_rate(Box(side, side, t), spec, L0, t) / pr for t in (0.01, 0.03, 0.1, 0.3, 1.0)]
    print(f"  {L0:4.0f}  {pr / fom_rate(Weibull(L0, 1e-9, 1, wb.sat), 200):8.3f}   "
          + " ".join(f"{x:6.3f}" for x in rs))
# How much of M2 needs a chord longer than the cell: particles with L < c L0 / a
L0, t = 31.0, 0.3
Lcut = t * L0 / (side * np.sqrt(2))
print(f" L0 = {L0}, t = {t}: chords beyond the face diagonal would be needed below"
      f" L = {Lcut:.2f}, which carries {spec.moment(2, Lcut) / spec.moment(2):.0%} of M2")

print("\n IRPP effective constant C_eff = R L25^2 / sigma (FOM assumes 200)")
cells = [(0.5, 5, 1.5), (1, 15, 1.5), (5, 20, 1.5), (15, 30, 2), (30, 40, 2)]
for g in (1.5, 2.0, 2.5):
    sp = LETSpectrum(g1=g)
    print(f"  g1 = {g}:  L25 ->  " + "  ".join(f"{Weibull(*c, 1).L25:6.2f}" for c in cells))
    for t in (0.1, 0.3, 1.0):
        row = []
        for c in cells:
            w = Weibull(*c, wb.sat)
            row.append(irpp_rate(w, sp, t) * day * w.L25 ** 2 / w.sat)
        print(f"     t = {t:3.1f} um         " + "  ".join(f"{x:6.1f}" for x in row))
