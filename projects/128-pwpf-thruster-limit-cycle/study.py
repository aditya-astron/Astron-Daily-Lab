# Astron Built this AP
# Project 128 | Attitude control | PWPF thruster modulation and attitude limit cycles
# Author: Aditya (aditya-astron)
# Date: 2026-12-26 IST
#
# Design study: static PWPF characteristics, the zero-disturbance limit cycle
# against closed-form predictions, fuel rate versus disturbance torque, and a
# 20 deg slew, each for PWPF and for a plain Schmitt trigger with the same
# dead zone.

import numpy as np
from pwpf import (Modulator, Axis, ClosedLoop, open_loop_pulses, pulses,
                  steady_fuel_rate, firing_angle, pwpf_width, schmitt_width,
                  symmetric_rate, two_sided_cycle, one_sided_threshold,
                  one_sided_fuel_rate)


def static_table(m):
    print("1. PWPF static characteristics (Km 4.5, tau 0.15 s, Uon 0.45, Uoff 0.15)")
    print(f"   dead zone E_d = {m.dead_zone:.4f}, saturation E_s = {m.saturation:.4f}")
    print(f"   minimum pulse  = {1e3 * m.min_pulse():.4f} ms "
          f"(tau h / Km = {1e3 * m.min_pulse_approx():.4f} ms)")
    print("     E     T_on ms   T_off ms   duty    E-duty   f Hz    sim T_on err  sim T_off err")
    for E in (0.101, 0.12, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0, 1.03):
        ev = open_loop_pulses(m, E, 200.0)
        on = ev[3][0] - ev[2][0]       # third pulse: past the f=0 start
        off = ev[4][0] - ev[3][0]
        ton, toff = float(m.t_on(E)), float(m.t_off(E))
        print(f"   {E:5.3f} {1e3 * ton:9.3f} {1e3 * toff:10.3f} {ton / (ton + toff):7.4f}"
              f" {E - ton / (ton + toff):8.4f} {1 / (ton + toff):7.3f}"
              f"   {abs(on - ton):9.1e}   {abs(off - toff):9.1e}")
    E = np.linspace(m.dead_zone + 1e-6, m.saturation - 1e-6, 20001)
    dc = m.duty(E)
    k = np.argmax(np.abs(dc - E))
    fit = np.polyfit(E, dc, 1)
    print(f"   duty vs E: worst |duty - E| = {abs(dc[k] - E[k]):.4f} at E = {E[k]:.3f}; "
          f"best line duty = {fit[0]:.3f} E {fit[1]:+.3f}, "
          f"residual {np.max(np.abs(np.polyval(fit, E) - dc)):.4f}")
    print(f"   peak pulse frequency {m.frequency(E).max():.3f} Hz at E = "
          f"{E[np.argmax(m.frequency(E))]:.3f}")
    print()


def limit_cycle(ax, m):
    print("2. Zero-disturbance two-sided limit cycle "
          "(I 500 kg m^2, F L 1 N m, kp 20, kd 140, Isp 220 s)")
    print("                   width ms   theta_f mrad   rate urad/s   period s   fuel g/day")
    for kind in ("pwpf", "schmitt"):
        a = symmetric_rate(ax, m, kind)
        w = (pwpf_width if kind == "pwpf" else schmitt_width)(ax, m, a)
        th = firing_angle(ax, m, a, kind)
        cyc = two_sided_cycle(ax, th, w)
        x0 = [0.0, -a, m.Km * ax.kd * a / ax.torque if kind == "pwpf" else 0.0]
        sim = ClosedLoop(ax, m, kind=kind).simulate(x0, 4.5 * cyc["period"])
        p = pulses(sim["log"])
        starts = [e[2][0] for e in sim["log"] if e[1] != 0]
        per = p[2][0] - p[0][0]
        rate = steady_fuel_rate(ax, p, 0.0)
        print(f"   {kind:7s} theory {1e3 * w:9.5f} {1e3 * th:12.6f} {1e6 * a:13.5f}"
              f" {cyc['period']:10.4f} {86400e3 * cyc['fuel_rate']:10.4f}")
        print(f"   {'':7s} exact  {1e3 * p[1][1]:9.5f} {1e3 * abs(starts[0]):12.6f}"
              f" {1e6 * abs(sim['x'][-1, 1]):13.5f} {per:10.4f} {86400e3 * rate:10.4f}")
    print(f"   (PWPF minimum open-loop pulse {1e3 * m.min_pulse():.5f} ms; "
          f"8 theta_f / dw estimate of the PWPF period "
          f"{8 * firing_angle(ax, m, symmetric_rate(ax, m)) / (2 * symmetric_rate(ax, m)):.2f} s)")
    print()


def disturbance_sweep(m):
    print("3. Steady fuel rate vs constant disturbance torque (g/day)")
    base = Axis()
    thr = {}
    for kind in ("pwpf", "schmitt"):
        a = symmetric_rate(base, m, kind)
        w = (pwpf_width if kind == "pwpf" else schmitt_width)(base, m, a)
        thr[kind] = one_sided_threshold(base, w, firing_angle(base, m, a, kind))
    print(f"   one-sided above Td = {thr['pwpf']:.3e} N m (PWPF), "
          f"{thr['schmitt']:.3e} N m (Schmitt)")
    print("     Td N m     bound    PWPF   ratio  band mrad   Schmitt   ratio  band mrad")
    for td in (1e-6, 2e-6, 4e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2):
        ax = Axis(torque_dist=td)
        bound = 86400e3 * one_sided_fuel_rate(ax)
        row = f"   {td:8.0e} {bound:9.4f}"
        for kind in ("pwpf", "schmitt"):
            a = symmetric_rate(base, m, kind)
            w = (pwpf_width if kind == "pwpf" else schmitt_width)(base, m, a)
            spacing = max(w * ax.torque / td, 2 * two_sided_cycle(
                base, firing_angle(base, m, a, kind), w)["period"])
            t_end = min(max(8 * spacing, 600.0), 20000.0)
            sim = ClosedLoop(ax, m, kind=kind).simulate([0, 0, 0], t_end)
            p = pulses(sim["log"])
            r = 86400e3 * steady_fuel_rate(ax, p, t_end / 3)
            th = sim["x"][sim["t"] > t_end / 3, 0]
            row += f" {r:8.4f} {r / bound:6.2f} {1e3 * (th.max() - th.min()):9.3f} "
        print(row)
    print()


def slew(m):
    print("4. 20 deg rest-to-rest slew, 600 s")
    print("            fuel 0-60 s g  60-600 s g  pulses  peak rate deg/s  overshoot deg  settle to 1.0 / 0.5 deg s")
    ax = Axis()
    for kind in ("pwpf", "schmitt"):
        cl = ClosedLoop(ax, m, ref=np.radians(20.0), kind=kind)
        sim = cl.simulate([0.0, 0.0, 0.0], 600.0, h=0.01)
        err = np.degrees(sim["x"][:, 0]) - 20.0
        t = sim["t"]
        settle = [t[np.where(np.abs(err) > b)[0][-1] + 1] for b in (1.0, 0.5)]
        p = pulses(sim["log"])
        early = ax.mdot * sum(min(w, max(0.0, 60.0 - t0)) for t0, w, _ in p)
        print(f"   {kind:8s} {1e3 * early:12.3f} {1e3 * (sim['fuel'] - early):11.3f}"
              f" {len(p):7d} {np.degrees(sim['x'][:, 1].max()):16.4f} {err.max():14.4f}"
              f"   {settle[0]:9.2f} / {settle[1]:6.2f}")
    print()


if __name__ == "__main__":
    m = Modulator()
    static_table(m)
    limit_cycle(Axis(), m)
    disturbance_sweep(m)
    slew(m)
