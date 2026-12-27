# Astron Built this AP
# Project 130 | Electronics and circuit analysis | LDO output-capacitor ESR stability tunnel
# Author: Aditya (aditya-astron)
# Date: 2026-12-27 IST
#
# Builds the ESR tunnel for the 3.3 V -> 1.8 V / 300 mA LDO, finds the
# capacitor and ESR that hold phase margin over the whole load range, and
# checks the choice with nonlinear load-step transients.

import numpy as np
from scipy.optimize import minimize_scalar

import ldo

LOADS = np.logspace(-4, np.log10(0.3), 13)   # 0.1 mA .. 300 mA


def tunnel_table(cout):
    print(f"\nESR tunnel, Cout = {cout * 1e6:.1f} uF  (ESR in ohm)")
    print("  I_load   Rp(ohm)  f_load(Hz)  stable: min     max    approx max   PM>=45: min    max")
    for i in LOADS[::2]:
        op = ldo.op_point(i)
        fl = 1 / (2 * np.pi * op["Rp"] * cout)
        s = ldo.esr_window(i, 0.0, cout=cout)
        a = ldo.approx_edges(i, cout=cout)
        w = ldo.esr_window(i, 45.0, cout=cout)
        smin = "   none" if s[0] <= 1e-4 else f"{s[0]:7.4f}"
        wtxt = "     (none)" if w is None else (
            f"{'   none' if w[0] <= 1e-4 else f'{w[0]:7.4f}'}  {w[1]:7.3f}")
        print(f"  {i * 1e3:7.2f}mA {op['Rp']:9.2f} {fl:10.1f}   {smin}  {s[1]:7.3f}   {a[1]:7.3f}     {wtxt}")


def full_range(cout, pm):
    """Intersection of the per-load windows: the largest low edge and the
    smallest high edge over the load range, each refined between grid loads."""
    w = [ldo.esr_window(i, pm, cout=cout) for i in LOADS]
    if any(x is None for x in w):
        return None
    out = []
    for side, sgn in ((0, -1.0), (1, 1.0)):
        v = np.array([x[side] for x in w])
        k = int(np.argmin(sgn * v))
        if v[k] <= 1e-4:
            out += [v[k], LOADS[k]]
            continue
        a, b = np.log10(LOADS[max(k - 1, 0)]), np.log10(LOADS[min(k + 1, len(LOADS) - 1)])
        r = minimize_scalar(lambda li: sgn * ldo.esr_window(10**li, pm, cout=cout)[side],
                            bounds=(a, b), method="bounded", options={"xatol": 1e-4})
        best = min(sgn * v[k], r.fun)
        out += [sgn * best, LOADS[k] if best == sgn * v[k] else 10**r.x]
    return tuple(out)


def oscillation_freq(t, v):
    v = v - v.mean()
    z = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
    tz = t[z] - v[z] * (t[z + 1] - t[z]) / (v[z + 1] - v[z])
    return 1 / np.mean(np.diff(tz))


def main():
    d = ldo.DESIGN
    print("LDO: 3.3 V -> 1.8 V, 300 mA, PMOS pass, EA A0 = 200 with poles at "
          "15.9 kHz / 3.98 MHz, gate buffer pole 1.59 MHz")

    # --- model cross-checks -------------------------------------------------
    f = np.logspace(0, 8, 81)
    err = max(np.max(np.abs(ldo.loop_gain(f, i, e) / ldo.mna_loop_gain(f, i, e) - 1))
              for i in (1e-3, 0.1, 0.3) for e in (0.01, 0.3, 3.0))
    print(f"\nanalytic loop gain vs MNA netlist: max rel error {err:.1e}")
    for i in (0.01, 0.3):
        a, b = ldo.esr_window(i, 0.0), ldo.stability_edges(i)
        print(f"  {i * 1e3:5.0f} mA: PM = 0 edges {a[0]:.6f} / {a[1]:.5f} ohm, "
              f"closed-loop pole edges {b[0]:.6f} / {b[1]:.5f} ohm")

    m = ldo.margins(0.3, 0.3, cout=10e-6)
    print(f"  300 mA, 0.3 ohm, 10 uF: crossover {m['fc'][-1] / 1e3:.1f} kHz, "
          f"PM {m['pm'][-1]:.1f} deg, GM {m['gm_db']:.1f} dB")

    for c in (2.2e-6, 10e-6):
        tunnel_table(c)

    # --- capacitor choice over the full load range ---------------------------
    print("\nESR window holding the margin at every load from 0.1 mA to 300 mA")
    print("  Cout     PM>=0 (ohm)            PM>=30 (ohm)         PM>=45 (ohm)")
    for c in (1e-6, 2.2e-6, 4.7e-6, 10e-6, 22e-6):
        row = f"  {c * 1e6:4.1f}uF"
        for pm in (0.0, 30.0, 45.0):
            r = full_range(c, pm)
            if r is None:
                row += "   (none at heavy load) "
            else:
                lo = "0" if r[0] <= 1e-4 else f"{r[0]:.3f}"
                row += f"   {lo:>6} - {r[2]:6.3f}       "
        print(row)
    r = full_range(10e-6, 45.0)
    print(f"  10 uF, PM >= 45: low edge set at {r[1] * 1e3:.2f} mA, "
          f"high edge at {r[3] * 1e3:.0f} mA")

    # --- nonlinear load step -----------------------------------------------
    cout = 10e-6
    dd = ldo.with_bias()
    ramp = lambda t: 1e-3 if t < 2e-6 else (0.3 if t > 3e-6 else 1e-3 + 0.299 * (t - 2e-6) / 1e-6)
    print(f"\nNonlinear load step 1 mA -> 300 mA in 1 us, Cout = 10 uF")
    print("  ESR(ohm)  PM@300mA(deg)  undershoot(mV)  dI*ESR(mV)  settled p-p(uV)")
    for esr in (0.005, 0.03, 0.1, 0.3, 0.5, 1.0, 3.0, 8.0):
        t, vo, _ = ldo.simulate(ramp, esr, 100e-6, d=dd, cout=cout)
        vf = ldo.dc_state(0.3, dd)[3]
        late = vo[t > 80e-6]
        pm = ldo.phase_margin(0.3, esr, cout=cout)
        print(f"  {esr:7.3f}   {pm:10.1f}   {(vf - vo.min()) * 1e3:12.1f}  "
              f"{0.299 * esr * 1e3:10.1f}   {(late.max() - late.min()) * 1e6:13.2f}")
    for esr in (0.005, 8.0):
        t, vo, _ = ldo.simulate(ramp, esr, 100e-6, d=dd, cout=cout)
        m = t > 60e-6
        p = ldo.closed_loop_poles(0.3, esr, cout=cout)
        pu = p[p.real > 0]
        print(f"  ESR {esr} ohm: limit cycle at {oscillation_freq(t[m], vo[m]) / 1e3:.1f} kHz, "
              f"{(vo[m].max() - vo[m].min()) * 1e3:.1f} mV p-p; linear RHP pole "
              f"{pu[0].real:.3g} +/- j2pi*{abs(pu[0].imag) / 2 / np.pi / 1e3:.1f} kHz")


if __name__ == "__main__":
    main()
