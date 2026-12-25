# Astron Built this AP
# Project 126 | ECLSS | Two-gas atmosphere control for an 8.2 psia / 34 % O2 exploration cabin
# Author: Aditya (aditya-astron)
# Date: 2026-12-25 IST
"""Design study: hypoxia margin, two-gas control over 30 days, consumables
vs leak rate, and why a single premixed makeup gas fails in a tight cabin.

Run: python3 study.py
"""

import numpy as np

from atmosphere import (Cabin, TwoGasController, simulate_two_gas, o2_cycle_period,
                        alveolar_po2, equivalent_air_altitude, premix_required_fraction,
                        premix_equilibrium_fraction, premix_fraction_history,
                        simulate_premix, PSI, MMHG, DAY, M_O2, M_N2)

P0 = 8.2 * PSI
X0 = 0.34
MISSION = 30 * DAY


def controller(p0=P0, x0=X0):
    # +-0.3 kPa on ppO2, +-0.1 psia on total pressure
    return TwoGasController(ppo2_low=x0 * p0 - 300.0, ppo2_high=x0 * p0 + 300.0,
                            p_low=p0 - 0.1 * PSI, p_high=p0 + 0.1 * PSI)


def hypoxia_table():
    print("1. Alveolar O2 and equivalent altitude in air")
    print(f"   {'atmosphere':<30}{'ppO2 kPa':>9}{'PAO2 mmHg':>11}{'equiv alt m':>13}")
    cases = [("sea-level air", 101325.0, 0.2095),
             ("14.7 psia / 21 %", 14.7 * PSI, 0.21),
             ("10.2 psia / 26.5 %", 10.2 * PSI, 0.265),
             ("8.2 psia / 34 %", 8.2 * PSI, 0.34),
             ("8.2 psia / 21 % (no O2 enr.)", 8.2 * PSI, 0.21)]
    for name, p, f in cases:
        print(f"   {name:<30}{p * f / 1e3:9.2f}{alveolar_po2(p, f) / MMHG:11.1f}"
              f"{equivalent_air_altitude(p, f):13.0f}")
    print()


def two_gas_run():
    cab, ctl = Cabin(), controller()
    res = simulate_two_gas(cab, ctl, P0, X0, MISSION)
    led = res.ledger
    t = np.array(res.t)
    opens = np.array([ti for ti, k in zip(t, res.kind) if 'O2open' in k])
    periods = np.diff(opens)
    t_dec, t_inj = o2_cycle_period(cab, ctl)

    print("2. Two-gas control, 4 crew, 60 m^3, 0.1 %/day leak, 30 days")
    print(f"   ppO2 band {ctl.ppo2_low / 1e3:.2f}-{ctl.ppo2_high / 1e3:.2f} kPa, "
          f"P band {ctl.p_low / 1e3:.2f}-{ctl.p_high / 1e3:.2f} kPa")
    print(f"   O2 cycle: decay {t_dec / 3600:.3f} h + inject {t_inj / 60:.2f} min = "
          f"{(t_dec + t_inj) / 3600:.4f} h (closed form)")
    print(f"   simulated: {len(periods)} full cycles, max |period - closed form| = "
          f"{np.max(np.abs(periods - (t_dec + t_inj))):.2e} s")
    n2_events = [(ti / DAY, k) for ti, k in zip(t, res.kind) if 'N2' in k]
    print("   N2 events (day): " + ", ".join(f"{k} {d:.3f}" for d, k in n2_events))
    print(f"   envelope: P {res.p_min / 1e3:.3f}-{res.p_max / 1e3:.3f} kPa, "
          f"FiO2 {100 * res.fo2_min:.2f}-{100 * res.fo2_max:.2f} %")
    pa_worst = alveolar_po2(ctl.p_high, ctl.ppo2_low / ctl.p_high) / MMHG
    print(f"   worst corner (ppO2 low at P high): PAO2 {pa_worst:.1f} mmHg")
    print(f"   O2 used {led.o2_added * M_O2:.2f} kg (metabolic {led.o2_consumed * M_O2:.2f}, "
          f"leak {led.o2_leaked * M_O2:.3f}), N2 used {led.n2_added * M_N2:.3f} kg "
          f"(leak {led.n2_leaked * M_N2:.3f})")
    err_o = res.no[-1] - res.no[0] - (led.o2_added - led.o2_consumed - led.o2_leaked)
    err_n = res.nn[-1] - res.nn[0] - (led.n2_added - led.n2_leaked)
    print(f"   mass-balance residual: O2 {err_o:.1e} mol, N2 {err_n:.1e} mol")
    print()


def leak_sweep():
    print("3. 30-day makeup gas vs leak rate (sim vs averaged m T + lam x n T)")
    print(f"   {'leak %/d':>9}{'O2 sim kg':>11}{'O2 avg kg':>11}{'N2 sim kg':>11}"
          f"{'N2 avg kg':>11}{'N2 opens':>9}")
    for leak in (0.0005, 0.001, 0.002, 0.005, 0.01):
        cab = Cabin(leak_per_day=leak)
        res = simulate_two_gas(cab, controller(), P0, X0, MISSION)
        n = cab.moles(P0)
        o2_avg = (cab.m + cab.lam * X0 * n) * MISSION * M_O2
        n2_avg = cab.lam * (1 - X0) * n * MISSION * M_N2
        opens = sum('N2open' in k for k in res.kind)
        print(f"   {100 * leak:9.2f}{res.ledger.o2_added * M_O2:11.3f}{o2_avg:11.3f}"
              f"{res.ledger.n2_added * M_N2:11.3f}{n2_avg:11.3f}{opens:9d}")
    print("   (sim and average differ by the inventory left inside the bands at day 30)")
    print()


def premix_study():
    cab = Cabin()
    f = premix_required_fraction(cab, P0, X0)
    print("4. Single premixed makeup gas holding total pressure")
    print(f"   premix fraction for 34 % at the design leak: f = {100 * f:.3f} % O2")
    print(f"   x* = f - (1 - f) m / (lam n); m / (lam n) = "
          f"{cab.m / (cab.lam * cab.moles(P0)):.1f}")
    print(f"   {'actual leak':>12}{'x*':>9}{'day 30':>9}{'day 180':>9}{'day 500':>9}")
    for factor in (0.5, 0.8, 1.0, 1.25, 2.0):
        c = Cabin(leak_per_day=cab.leak_per_day * factor)
        xs = premix_equilibrium_fraction(c, P0, f)
        row = [premix_fraction_history(c, P0, f, X0, d * DAY) for d in (30, 180, 500)]
        print(f"   {factor:11.2f}x{100 * xs:8.1f}%" + "".join(f"{100 * x:8.1f}%" for x in row))
    # bang-bang check against the continuous-control closed form
    c = Cabin(leak_per_day=cab.leak_per_day * 2.0)
    ctl = controller()
    t, no, nn = simulate_premix(c, f, ctl.p_low, ctl.p_high, P0, X0, 180 * DAY)
    print(f"   bang-bang check, 2x leak, day 180: x = {100 * no / (no + nn):.2f} % "
          f"(closed form {100 * premix_fraction_history(c, P0, f, X0, 180 * DAY):.2f} %)")
    print()


if __name__ == "__main__":
    hypoxia_table()
    two_gas_run()
    leak_sweep()
    premix_study()
