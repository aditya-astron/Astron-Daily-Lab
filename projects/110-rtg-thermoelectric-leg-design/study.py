# Astron Built this AP
# Project 110 | Spacecraft power systems | RTG thermoelectric leg design with temperature-dependent properties
# Author: Aditya (aditya-astron)
# Date: 2026-12-16 IST
"""
Design study for an RTG unicouple (TAGS-type p, PbTe-type n) between an
811 K hot shoe and a 483 K cold side, then the same couple with Bi2Te3-type
cold segments as the radiator is run colder.

    python3 study.py
"""
import warnings

import numpy as np
from scipy.optimize import minimize_scalar

from teg import (BITE_N, BITE_P, PBTE_N, TAGS_P, Leg, const_eta_max, couple,
                 couple_opt, couple_phi, max_eta_u, mean_prop, solve_leg_x)

warnings.filterwarnings("ignore", category=RuntimeWarning)

SIGMA = 5.670374419e-8
TH, TC = 811.0, 483.0
Q_TH = 2000.0           # thermal input to the couples, W
V_BUS = 28.0
L_LEG = 5e-3


def approx_table():
    print("1. Leg efficiency: exact vs constant-property estimates "
          f"(Th {TH:.0f} K, Tc {TC:.0f} K)")
    print(f"   {'leg':9s} {'exact':>8s} {'zT(Tm)':>8s} {'avg props':>10s} {'avg zT':>8s}   u_h [1/V]")
    Tm = 0.5 * (TH + TC)
    for m in (TAGS_P, PBTE_N):
        e, uh = max_eta_u(Leg([m]), TH, TC)
        a = mean_prop(lambda T: abs(m.alpha(T)), TC, TH)
        r = mean_prop(m.rho, TC, TH)
        k = mean_prop(m.kappa, TC, TH)
        ests = [const_eta_max(m.zT(Tm) / Tm, TH, TC),
                const_eta_max(a * a / (r * k), TH, TC),
                const_eta_max(mean_prop(m.zT, TC, TH) / Tm, TH, TC)]
        rel = "  ".join(f"{100 * (x / e - 1):+.1f}%" for x in ests)
        print(f"   {m.name:9s} {100 * e:7.3f}% " +
              " ".join(f"{100 * x:8.3f}%" for x in ests) + f"   {uh:.3f}   ({rel})")
    print()


def couple_design():
    p, n = Leg([TAGS_P]), Leg([PBTE_N])
    eta, ratio, uhp, uhn = couple_opt(p, n, TH, TC)
    _, _, rp, rn = couple_phi(p, n, TH, TC, 1 / uhp, 1 / uhn)
    print("2. Unicouple at maximum efficiency")
    print(f"   eta = {100 * eta:.3f} %  (p leg alone {100 * max_eta_u(p, TH, TC)[0]:.3f} %, "
          f"n leg alone {100 * max_eta_u(n, TH, TC)[0]:.3f} %)")
    # Constant-property area ratio from mean properties
    mp = {f: mean_prop(getattr(TAGS_P, f), TC, TH) for f in ("rho", "kappa")}
    mn = {f: mean_prop(getattr(PBTE_N, f), TC, TH) for f in ("rho", "kappa")}
    ratio_cp = np.sqrt(mn["rho"] * mp["kappa"] / (mp["rho"] * mn["kappa"]))
    print(f"   An/Ap = {ratio:.4f}  (constant-property sqrt(rho_n k_p / rho_p k_n) = {ratio_cp:.4f})")

    # Size: N couples in series for the bus, area from the heat input.
    Jp, Jn = rp[1] / L_LEG, rn[1] / L_LEG
    V_couple = rp[3] - rp[2] + rn[3] - rn[2]
    N = int(np.ceil(V_BUS / V_couple))
    Phi_h = rp[4] + rn[4]
    I = Q_TH / (N * Phi_h)
    Ap, An = I / Jp, I / Jn
    c = couple(p, n, TH, TC, I, Ap, An, L_LEG, solver=solve_leg_x)
    a = mean_prop(lambda T: TAGS_P.alpha(T) - PBTE_N.alpha(T), TC, TH)
    Rcp = mp["rho"] * L_LEG / Ap + mn["rho"] * L_LEG / An
    Kcp = mp["kappa"] * Ap / L_LEG + mn["kappa"] * An / L_LEG
    M = np.sqrt(1 + a * a / (Rcp * Kcp) * 0.5 * (TH + TC))
    print(f"   {N} couples in series for {V_BUS:.0f} V at max efficiency, {V_couple * 1e3:.2f} mV each")
    print(f"   L = {L_LEG * 1e3:.1f} mm legs: Ap = {Ap * 1e6:.2f} mm^2, An = {An * 1e6:.2f} mm^2, I = {I:.3f} A")
    print(f"   x-domain check on that geometry: eta = {100 * c['eta']:.4f} %, P = {N * c['P']:.2f} W, "
          f"Qh = {N * c['Qh']:.2f} W")
    print(f"   load ratio R_L/R_int = {c['m']:.4f}  (constant-property sqrt(1 + Z Tm) = {M:.4f})")
    print()
    return eta


def best_segment(cold, hot, Tc):
    """Interface temperature maximising the leg's own efficiency."""
    if Tc >= 480.0:
        return None, max_eta_u(Leg([hot]), TH, Tc)[0]
    r = minimize_scalar(lambda Ts: -max_eta_u(Leg([cold, hot], [Ts]), TH, Tc)[0],
                        bounds=(Tc + 10.0, 650.0), method="bounded",
                        options={"xatol": 0.05})
    return r.x, -r.fun


def zt_cross(a, b):
    from scipy.optimize import brentq
    return brentq(lambda T: a.zT(T) - b.zT(T), 350.0, 650.0)


def segmentation():
    print("3. Bi2Te3 cold segments vs cold-side temperature")
    print(f"   zT crossover: p {zt_cross(BITE_P, TAGS_P):.1f} K, n {zt_cross(BITE_N, PBTE_N):.1f} K")
    print(f"   {'Tc':>5s} {'Ts_p':>7s} {'Ts_n':>7s} {'s ratio p':>9s} {'s ratio n':>9s} "
          f"{'eta single':>10s} {'eta seg':>8s} {'P_e':>7s} {'A_rad':>7s} {'W/m^2':>7s}")
    rows = []
    for Tc in sorted(np.arange(300.0, 701.0, 25.0).tolist() + [483.0]):
        e1, *_ = couple_opt(Leg([TAGS_P]), Leg([PBTE_N]), TH, Tc)
        tsp, _ = best_segment(BITE_P, TAGS_P, Tc)
        tsn, _ = best_segment(BITE_N, PBTE_N, Tc)
        if tsp is None:
            e2, sr_p, sr_n = e1, float("nan"), float("nan")
        else:
            e2, *_ = couple_opt(Leg([BITE_P, TAGS_P], [tsp]),
                                Leg([BITE_N, PBTE_N], [tsn]), TH, Tc)
            sr_p = BITE_P.compat(tsp) / TAGS_P.compat(tsp)
            sr_n = BITE_N.compat(tsn) / PBTE_N.compat(tsn)
        e = max(e1, e2)
        Pe = e * Q_TH
        A = (Q_TH - Pe) / (0.85 * SIGMA * Tc ** 4)
        rows.append((Tc, e, Pe, A))
        f = lambda x: "    -  " if x is None else f"{x:7.1f}"
        if Tc % 25 and Tc != 483.0:
            continue
        print(f"   {Tc:5.0f} {f(tsp)} {f(tsn)} {sr_p:9.3f} {sr_n:9.3f} "
              f"{100 * e1:9.3f}% {100 * e2:7.3f}% {Pe:7.1f} {A:7.3f} {Pe / A:7.1f}")
    print("   (Q_th 2000 W, ideal radiator at Tc, emissivity 0.85, 0 K sink)")
    return rows


def radiator_optimum(rows):
    """System mass per electrical watt: heat source plus radiator.  Both
    specific masses are round illustrative numbers, not a design basis."""
    k_src = 5.7e-3          # kg per W thermal (GPHS-class: ~1.4 kg per 250 W)
    rho_rad = 4.0           # kg per m^2 of radiator
    rows = sorted(rows)
    Tc = np.array([r[0] for r in rows])
    eta = np.array([r[1] for r in rows])
    T = np.linspace(Tc[0], Tc[-1], 4001)
    e = np.interp(T, Tc, eta)
    a_rad = (1 - e) / (e * 0.85 * SIGMA * T ** 4)          # m^2 per W_e
    spec = 1.0 / e * k_src + a_rad * rho_rad               # kg per W_e
    i = np.argmin(spec)
    w = e * 0.85 * SIGMA * T ** 4 / (1 - e)
    print(f"4. Heat source ({k_src * 1e3:.1f} kg/kWt) + radiator ({rho_rad:.0f} kg/m^2) mass per W_e")
    for t in (300.0, 400.0, 483.0, 550.0, 600.0, 650.0, 700.0):
        j = np.argmin(abs(T - t))
        print(f"   Tc {t:5.0f} K: eta {100 * e[j]:6.3f} %, {w[j]:6.1f} W_e/m^2, "
              f"{spec[j] * 1e3:6.1f} g/W_e")
    print(f"   minimum {spec[i] * 1e3:.1f} g/W_e at Tc = {T[i]:.0f} K "
          f"(eta {100 * e[i]:.2f} %, {w[i]:.0f} W_e/m^2)")
    print()


if __name__ == "__main__":
    approx_table()
    couple_design()
    rows = segmentation()
    radiator_optimum(rows)
