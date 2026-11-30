# Astron Built this AP
# Project 071 | ECLSS | Trace contaminant control: charcoal bed breakthrough and catalytic oxidizer sizing
# Author: Aditya (aditya-astron)
# Date: 2026-11-30 IST
"""
Trace contaminant control for a sealed 4-crew habitat on a 180-day mission:
a single-pass charcoal bed for ammonia and heavier organics, a catalytic
oxidizer for CO, H2, CH4 and the light oxygenates.

Questions:
  1. What catalytic oxidizer flow keeps the light species well under limits?
  2. What charcoal bed flow and mass reach 180 days (x 1.25) before 5 %
     breakthrough of anything the bed is responsible for, and what does
     the flow choice do to bed mass?
  3. What does a weakly adsorbed compound (dichloromethane) do in the bed?
  4. How long does the crew have if the whole system stops?

Generation rates, limits and isotherms are representative design values,
not a specific vehicle's load model. Limits approximate 180-day SMACs;
check the current JSC 20584 table before using them.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from tcc import (breakthrough_tau, cabin_steady, ergun_dp,
                 kfa_wakao_funazkri, solve_bed, time_to_limit_no_removal)

V_CABIN = 120.0          # m^3 free volume
MISSION_D = 180.0
LIFE_MARGIN = 1.25
X_BREAK = 0.05           # outlet/inlet fraction that ends bed life

# bed hardware
RHO_B = 480.0            # kg/m^3 bulk density of granular activated carbon
DP = 3.0e-3              # m
EPS = 0.40
U_S = 0.15               # m/s superficial, set by the Ergun/fan trade below
FAN_EFF = 0.30


@dataclass
class Species:
    name: str
    G: float             # mg/day, crew metabolic + equipment offgassing
    smac: float          # mg/m^3
    eta_co: float        # single-pass catalytic oxidizer efficiency
    qm: float = 0.0      # mg/kg Langmuir capacity (0: not retained by charcoal)
    b: float = 0.0       # m^3/mg Langmuir affinity
    D: float = 1.0e-5    # m^2/s gas diffusivity in air


SPECIES = [
    Species("carbon monoxide", 120.0, 10.0, 1.00),
    Species("hydrogen", 170.0, 340.0, 1.00),
    Species("methane", 1320.0, 3800.0, 0.90),
    Species("methanol", 12.0, 9.0, 1.00),
    Species("ethanol", 36.0, 1900.0, 1.00),
    Species("formaldehyde", 0.40, 0.05, 1.00),
    Species("acetaldehyde", 4.4, 4.0, 1.00),
    # phosphoric-acid-treated section: near-irreversible chemisorption
    Species("ammonia", 200.0, 7.0, 0.00, qm=6.0e4, b=5.0, D=2.2e-5),
    Species("toluene", 15.0, 60.0, 1.00, qm=2.5e5, b=4.0, D=8.5e-6),
    Species("acetone", 11.0, 52.0, 1.00, qm=1.5e5, b=0.5, D=1.0e-5),
    Species("dichloromethane", 10.0, 10.0, 0.50, qm=1.0e5, b=2.0e-3, D=1.0e-5),
]
ADSORBED = ("ammonia", "toluene", "acetone")
BACKUP_LIMIT = 0.25      # C/SMAC a species may reach with the bed spent


def per_day(q_m3h):
    return 24.0 * q_m3h


def sink(sp, q_co, q_cb, bed_active=True):
    """Clearance m^3/day. Bed and oxidizer are parallel single-pass sinks."""
    s = per_day(q_co) * sp.eta_co
    if bed_active and sp.qm > 0:
        s += per_day(q_cb)
    return s


def bed_life_days(sp, q_cb, L, cache):
    """Days to X_BREAK outlet fraction for one species at bed flow q_cb, length L.

    Before breakthrough the bed takes everything that reaches it, so the cabin
    feed is the steady c0 = G / (Q_cb + Q_co eta_co). Bed life is the
    stoichiometric time scaled by tau_b / N from the dimensionless solution.
    """
    c0 = sp.G / sink(sp, Q_CO, q_cb)
    r = 1.0 / (1.0 + sp.b * c0)
    q0 = sp.qm * sp.b * c0 / (1.0 + sp.b * c0)
    kfa = kfa_wakao_funazkri(U_S, DP, EPS, sp.D)
    N = kfa * L / U_S
    key = (round(r, 6), round(N, 4))
    if key not in cache:
        _, tau, x, _ = solve_bed(r, N, 1.3 * N + 25.0, h=0.1, d=0.1)
        cache[key] = breakthrough_tau(tau, x[-1], X_BREAK)
    tau_b = cache[key]
    mass = RHO_B * (q_cb / 3600.0 / U_S) * L
    theta_s = mass * q0 / (per_day(q_cb) * c0)   # days
    return theta_s * tau_b / N, dict(c0=c0, r=r, q0=q0, N=N, tau_b=tau_b, theta_s=theta_s)


def required_length(sp, q_cb, cache):
    target = MISSION_D * LIFE_MARGIN
    f = lambda L: bed_life_days(sp, q_cb, L, cache)[0] - target
    hi = 0.05
    while f(hi) < 0:
        hi *= 2.0
    return brentq(f, 1e-3, hi, xtol=1e-5)


def t_value(q_co, q_cb, bed_active=True, names=None):
    tot = 0.0
    for sp in SPECIES:
        if names is not None and sp.name not in names:
            continue
        tot += cabin_steady(sp.G, sink(sp, q_co, q_cb, bed_active)) / sp.smac
    return tot


def main():
    global Q_CO
    print("Trace contaminant control, 4 crew, %.0f m^3, %.0f days" % (V_CABIN, MISSION_D))

    # ---- 1. catalytic oxidizer: light species carry T <= 0.30
    light = [s.name for s in SPECIES if s.qm == 0] + ["dichloromethane"]
    Q_CO = brentq(lambda q: t_value(q, 0.0, False, light) - 0.30, 0.05, 50.0)
    print("\n1. Catalytic oxidizer")
    print("   flow for light-species T = 0.30 (DCM counted with the bed saturated): %.2f m^3/h" % Q_CO)
    Q_CO = np.ceil(Q_CO * 2) / 2
    print("   chosen %.1f m^3/h" % Q_CO)
    for sp in SPECIES:
        if sp.name in light:
            C = cabin_steady(sp.G, sink(sp, Q_CO, 0.0, False))
            print("   %-16s C = %8.4f mg/m^3   C/SMAC = %.3f" % (sp.name, C, C / sp.smac))

    # ---- 2. charcoal bed flow vs mass. A species sizes the bed only if the
    # oxidizer alone cannot hold it below BACKUP_LIMIT once the bed is spent.
    sizing = []
    for n in ADSORBED:
        sp = next(s for s in SPECIES if s.name == n)
        clear = sink(sp, Q_CO, 0.0, False)
        if clear == 0 or sp.G / clear / sp.smac > BACKUP_LIMIT:
            sizing.append(n)
    print("\n2. Charcoal bed (u_s = %.2f m/s, %.0f mm granules, life = %.0f d to %.0f %% breakthrough)"
          % (U_S, DP * 1e3, MISSION_D * LIFE_MARGIN, X_BREAK * 100))
    print("   sizing species: %s (others held by the oxidizer if the bed lets them through)"
          % ", ".join(sizing))
    print("   Q m3/h   NH3 C/SMAC   L m    N(NH3)  mass kg  dp Pa   fan W")
    cache = {}
    rows = []
    for q in (4.0, 6.0, 9.0, 12.0, 15.0, 20.0, 30.0, 45.0):
        Ls = {n: required_length(next(s for s in SPECIES if s.name == n), q, cache) for n in sizing}
        L = max(Ls.values())
        A = q / 3600.0 / U_S
        mass = RHO_B * A * L
        nh3 = next(s for s in SPECIES if s.name == "ammonia")
        cn = cabin_steady(nh3.G, sink(nh3, Q_CO, q)) / nh3.smac
        dp = ergun_dp(U_S, L, DP, EPS)
        fan = q / 3600.0 * dp / FAN_EFF
        N = kfa_wakao_funazkri(U_S, DP, EPS, nh3.D) * L / U_S
        rows.append((q, cn, L, mass))
        print("   %5.1f    %7.3f    %6.3f  %6.1f  %6.2f  %6.0f  %6.2f"
              % (q, cn, L, N, mass, dp, fan))

    # ---- design point
    Q_CB = 12.0
    L = max(required_length(next(s for s in SPECIES if s.name == n), Q_CB, cache) for n in sizing)
    L = np.ceil(L * 100) / 100
    A = Q_CB / 3600.0 / U_S
    mass = RHO_B * A * L
    print("\n   design: Q_cb = %.0f m^3/h, bed %.0f mm dia x %.2f m, %.2f kg carbon"
          % (Q_CB, 2e3 * np.sqrt(A / np.pi), L, mass))
    print("   species        c0 mg/m^3     r      q0 g/kg    N     stoich d   life d   unused %")
    for n in ADSORBED:
        sp = next(s for s in SPECIES if s.name == n)
        life, info = bed_life_days(sp, Q_CB, L, cache)
        print("   %-14s %9.4f  %6.3f  %9.3f  %6.1f  %8.1f  %7.1f  %7.1f"
              % (n, info["c0"], info["r"], info["q0"] / 1e3, info["N"],
                 info["theta_s"], life, 100 * (1 - life / info["theta_s"])))
        if n not in sizing and life < MISSION_D:
            C = sp.G / sink(sp, Q_CO, Q_CB, False)
            print("   %-14s breaks through on day %.0f; oxidizer alone then holds C/SMAC = %.4f"
                  % ("", life, C / sp.smac))

    # ---- 3. dichloromethane through the bed
    dcm = next(s for s in SPECIES if s.name == "dichloromethane")
    c0 = dcm.G / sink(dcm, Q_CO, Q_CB)
    r = 1.0 / (1.0 + dcm.b * c0)
    q0 = dcm.qm * dcm.b * c0 / (1 + dcm.b * c0)
    N = kfa_wakao_funazkri(U_S, DP, EPS, dcm.D) * L / U_S
    _, tau, x, _ = solve_bed(r, N, 3.0 * N + 40.0, 0.1, 0.1)
    theta_s = mass * q0 / (per_day(Q_CB) * c0)
    t05 = theta_s * breakthrough_tau(tau, x[-1], 0.05) / N
    t95 = theta_s * breakthrough_tau(tau, x[-1], 0.95) / N
    c_late = dcm.G / sink(dcm, Q_CO, Q_CB, False)
    print("\n3. Dichloromethane: r = %.4f (linear), q0 = %.3f g/kg, stoichiometric %.1f h"
          % (r, q0 / 1e3, 24 * theta_s))
    print("   outlet 5 %% at %.1f h, 95 %% at %.1f h: the bed is spent for DCM in the first day"
          % (24 * t05, 24 * t95))
    print("   cabin DCM %.3f -> %.3f mg/m^3 once only the oxidizer removes it (SMAC %.0f)"
          % (c0, c_late, dcm.smac))

    # ---- totals
    T_fresh = t_value(Q_CO, Q_CB, True)
    T_dcm = T_fresh - cabin_steady(dcm.G, sink(dcm, Q_CO, Q_CB)) / dcm.smac \
        + c_late / dcm.smac
    print("\n   cabin T = sum C/SMAC: %.3f (day 0), %.3f (DCM saturated, rest of mission)" % (T_fresh, T_dcm))

    # ---- 4. total system failure
    print("\n4. Whole TCC system off from steady state (V = %.0f m^3)" % V_CABIN)
    rate_T = 0.0
    first = []
    for sp in SPECIES:
        C = cabin_steady(sp.G, sink(sp, Q_CO, Q_CB, sp.name != "dichloromethane"))
        first.append((time_to_limit_no_removal(C, sp.G, V_CABIN, sp.smac), sp.name))
        rate_T += sp.G / (V_CABIN * sp.smac)
    first.sort()
    for t, n in first[:3]:
        print("   %-16s reaches its SMAC in %5.1f days" % (n, t))
    print("   sum C/SMAC reaches 1 in %.1f days" % ((1.0 - T_dcm) / rate_T))
    print("   cabin time constant on restart: V/(Q_cb) = %.1f h for ammonia, V/(Q_co) = %.1f h for CO"
          % (V_CABIN / Q_CB, V_CABIN / Q_CO))


if __name__ == "__main__":
    main()
