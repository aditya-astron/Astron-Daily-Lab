# Astron Built this AP
# Project 091 | Rocket propulsion | LOX/LH2 equilibrium combustion and shifting vs frozen nozzle expansion
# Author: Aditya (aditya-astron)
# Date: 2026-12-10 IST
"""LOX/LH2 ideal performance study.

1. Reproduce NASA CEA's RP-1311 Example 8 (O/F 5.55157, 53.3172 bar, IAC,
   eps 25/50/75) and trace the residual to the OH heat of formation.
2. Check the throat: u = a_eq, G maximal, and how far a_frozen is off.
3. Two operating points, a high-pressure booster (206.4 bar, eps 69) and a
   low-pressure upper stage (44.1 bar, eps 280): shifting, frozen at the
   chamber, frozen at the throat.
4. O/F sweeps and the Isp-optimal mixture ratio for each flow model.
5. What dissociation costs in the chamber and what recombination returns.
"""
import copy

import numpy as np
from scipy.optimize import minimize_scalar

from equilibrium import HO, NASA7, R, Species
from nozzle import G0, MODES, Nozzle, no_dissociation_temperature

BAR = 1e5

# CEA output for RP-1311 Example 8 (nasa.github.io/cea, rocket example 8)
CEA8 = {
    "Tc": 3383.845, "Mc": 12.716, "Pt": 30.655, "Tt": 3185.673, "cstar": 2332.34,
    "son_t": 1537.92, "ivac": {25: 4348.510, 50: 4487.303, 75: 4554.913},
    "Te": {25: 1468.163, 50: 1219.613, 75: 1088.640},
    "x": {"H": 0.033498, "H2": 0.29479, "H2O": 0.63456, "O": 0.0020678,
          "O2": 0.0017218, "OH": 0.033341},
}


def with_oh_enthalpy(hf):
    """Species set with the OH heat of formation (J/mol at 298.15 K) moved to hf."""
    d = copy.deepcopy(NASA7)
    T = 298.15
    current = HO.h_RT(T)[HO.index("OH")] * R * T
    for k in (1, 2):
        d["OH"][k][5] += (hf - current) / R
    return Species(d)


def part1():
    print("1. CEA RP-1311 Example 8: LOX/LH2, O/F 5.55157, Pc 53.3172 bar, shifting")
    sets = [("TM-4513 data (OH 39.35 kJ/mol)", HO),
            ("OH moved to 37.28 kJ/mol", with_oh_enthalpy(37278.0))]
    rows = []
    for label, sp in sets:
        nz = Nozzle(5.55157, 53.3172 * BAR, "shifting", sp=sp)
        rows.append((label, nz))
    print(f"   {'':34s}{'CEA':>11s}" + "".join(f"{lab.split(' (')[0][:20]:>22s}" for lab, _ in rows))

    def line(name, ref, vals, fmt="{:.3f}"):
        print(f"   {name:34s}{fmt.format(ref):>11s}" + "".join(f"{fmt.format(v):>22s}" for v in vals))

    line("Tc [K]", CEA8["Tc"], [nz.chamber.T for _, nz in rows])
    line("M chamber [kg/kmol]", CEA8["Mc"], [nz.chamber.M * 1e3 for _, nz in rows])
    for sname in ("H2O", "H2", "OH", "H", "O", "O2"):
        line(f"x_{sname} chamber", CEA8["x"][sname],
             [nz.chamber.mole_fractions()[sname] for _, nz in rows], "{:.5g}")
    line("P throat [bar]", CEA8["Pt"], [nz.throat.P / BAR for _, nz in rows])
    line("T throat [K]", CEA8["Tt"], [nz.throat.T for _, nz in rows])
    line("sonic velocity throat [m/s]", CEA8["son_t"], [nz.throat.u for _, nz in rows], "{:.2f}")
    line("c* [m/s]", CEA8["cstar"], [nz.cstar for _, nz in rows], "{:.2f}")
    for eps in (25, 50, 75):
        line(f"T exit eps {eps} [K]", CEA8["Te"][eps],
             [nz.exit_for_area_ratio(eps).T for _, nz in rows])
        line(f"Ivac eps {eps} [m/s]", CEA8["ivac"][eps],
             [nz.isp_vac(eps) * G0 for _, nz in rows], "{:.2f}")
    worst = max(abs(nz.isp_vac(e) * G0 / CEA8["ivac"][e] - 1) for _, nz in rows[:1] for e in (25, 50, 75))
    worst_rev = max(abs(nz.isp_vac(e) * G0 / CEA8["ivac"][e] - 1) for _, nz in rows[1:] for e in (25, 50, 75))
    print(f"   worst Ivac error: {worst * 100:.4f} % with TM-4513 data, "
          f"{worst_rev * 100:.4f} % with the revised OH value\n")


def part2():
    print("2. Throat consistency (O/F 6, 206.4 bar)")
    for mode in ("shifting", "frozen"):
        nz = Nozzle(6.0, 206.4 * BAR, mode)
        Pt = nz.throat.P
        G = [nz.station(Pt * (1 + k)).G for k in (-1e-3, 0.0, 1e-3)]
        st = nz.throat.state
        print(f"   {mode:9s} Pt/Pc {Pt / nz.Pc:.5f}  u_t {nz.throat.u:.3f} m/s  "
              f"a_process {nz.sound_speed(Pt):.3f}  a_frozen {st.a_frozen:.3f}  "
              f"G(+-0.1 %)/G_t - 1 = {G[0] / G[1] - 1:.2e}, {G[2] / G[1] - 1:.2e}")
    nz = Nozzle(6.0, 206.4 * BAR, "shifting")
    st = nz.throat.state
    gamma_s = nz.throat.u ** 2 * st.rho / st.P
    print(f"   equilibrium isentropic exponent at the throat {gamma_s:.4f} vs frozen "
          f"{st.gamma_frozen:.4f}; the frozen sound speed overstates a_eq by "
          f"{(st.a_frozen / nz.throat.u - 1) * 100:.2f} %")
    ft = Nozzle(6.0, 206.4 * BAR, "frozen_throat")
    Pt = ft.throat.P
    res = minimize_scalar(lambda P: -ft.station(P).G, bounds=(0.9 * Pt, Pt),
                          method="bounded", options={"xatol": 1e-6 * Pt})
    print(f"   frozen_throat: frozen Mach at the freeze point {ft.throat.u / ft.throat.state.a_frozen:.4f}, "
          f"so G keeps rising to {(-res.fun / ft.throat.G - 1) * 100:.3f} % above G_t at "
          f"P = {res.x / Pt:.4f} Pt\n")


ENGINES = [("booster", 6.0, 206.4, 69.0), ("upper stage", 5.88, 44.1, 280.0)]


def part3():
    print("3. Operating points: vacuum Isp by flow model")
    for name, of, pc, eps in ENGINES:
        print(f"   {name}: O/F {of}, Pc {pc} bar, eps {eps:g}")
        ref = None
        for mode in MODES:
            nz = Nozzle(of, pc * BAR, mode)
            e = nz.exit_for_area_ratio(eps)
            isp = nz.isp_vac(eps)
            ref = ref or isp
            print(f"     {mode:14s} Tc {nz.chamber.T:7.1f} K  c* {nz.cstar:7.1f} m/s  "
                  f"Te {e.T:7.1f} K  Pe {e.P:8.1f} Pa  Ivac {isp:6.1f} s ({(isp / ref - 1) * 100:+5.2f} %)  "
                  f"x_H2O exit {e.state.mole_fractions()['H2O']:.4f}")
    print()


def optimum_of(pc, eps, mode):
    res = minimize_scalar(lambda of: -Nozzle(of, pc * BAR, mode).isp_vac(eps),
                          bounds=(3.8, 7.0), method="bounded", options={"xatol": 1e-4})
    return res.x, -res.fun


def part4():
    print("4. Mixture ratio sweep, vacuum Isp [s]")
    ofs = np.arange(4.0, 8.01, 0.5)
    for name, _, pc, eps in ENGINES:
        print(f"   {name} (Pc {pc} bar, eps {eps:g})")
        print("     O/F   " + "".join(f"{o:7.1f}" for o in ofs))
        for mode in MODES:
            print(f"     {mode:14s}"[:15] + "".join(f"{Nozzle(o, pc * BAR, mode).isp_vac(eps):7.1f}" for o in ofs))
        print("     Tc [K]    " + "".join(f"{Nozzle(o, pc * BAR, 'frozen').chamber.T:7.0f}" for o in ofs))
        for mode in MODES:
            of_opt, isp = optimum_of(pc, eps, mode)
            print(f"     optimum {mode:14s} O/F {of_opt:.3f}  Ivac {isp:.2f} s")
    print()


def part5():
    print("5. Dissociation and recombination at 206.4 bar")
    for of in (4.0, 6.0, 8.0):
        nz = Nozzle(of, 206.4 * BAR, "shifting")
        t_nd = no_dissociation_temperature(of, 206.4 * BAR)
        x = nz.chamber.mole_fractions()
        radicals = x["H"] + x["O"] + x["OH"]
        sh = nz.isp_vac(69.0)
        fr = Nozzle(of, 206.4 * BAR, "frozen").isp_vac(69.0)
        print(f"   O/F {of:.0f}: Tc {nz.chamber.T:7.1f} K vs {t_nd:7.1f} K undissociated "
              f"(-{t_nd - nz.chamber.T:5.1f} K), radicals H+O+OH {radicals * 100:5.2f} %, "
              f"recombination worth {sh - fr:5.1f} s of Ivac at eps 69")
    print()


if __name__ == "__main__":
    part1()
    part2()
    part3()
    part4()
    part5()
