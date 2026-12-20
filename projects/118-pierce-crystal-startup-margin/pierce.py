# Astron Built this AP
# Project 118 | Electronics and circuit analysis | Pierce crystal oscillator startup margin
# Author: Aditya (aditya-astron)
# Date: 2026-12-20 IST
"""
Will this Pierce oscillator start, how fast, and with what margin?

Circuit: an inverting amplifier (transconductance gm, output conductance Go)
with a bias resistor Rf from gate to drain, load capacitors Cg (gate) and Cd
(drain) to ground, and the crystal between gate and drain. The crystal is the
Butterworth-Van Dyke model: motional arm R1-L1-C1 in parallel with C0.

The circuit seen by the motional arm, including C0, is an impedance Zc(jw).
The loop starts when Re Zc < -R1. With Go = Rf^-1 = 0 Vittoz (1988) gives

    Re Zc = -gm Cg Cd / [ (gm C0)^2 + w^2 Cs^2 ],   Cs = Cg Cd + C0 (Cg + Cd)

The negative resistance is not monotone in gm. It peaks at gm = w Cs / C0
with

    |Re Zc|max = Cg Cd / (2 w C0 Cs)

so a crystal whose R1 exceeds that value can never start, however strong
the amplifier. Setting Re Zc = -R1 gives a quadratic for the critical gm,

    R1 C0^2 gm^2 - Cg Cd gm + R1 w^2 Cs^2 = 0,

whose small root is the usual gm_crit (~ R1 w^2 Cs^2 / (Cg Cd)).

Growth rate. Near series resonance Zm(s) = R1 + s L1 + 1/(s C1) has
dZm/ds ~= 2 L1, so the loop pole sits at

    sigma ~= -(R1 + Re Zc) / (2 L1)

and the exact pole comes from the 4-state linear model (vg, vd, i_m, v_C1).
Startup time from noise amplitude a0 to final amplitude a1 is
ln(a1/a0)/sigma.

Amplitude. The amplifier current i = Isat tanh(gm v / Isat) is replaced by
its describing function gm_eff(A) = I1(A)/A; the oscillation settles where
gm_eff(A) makes the pole real part zero.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Crystal:
    fs: float      # series resonance [Hz]
    R1: float      # motional resistance [ohm]
    C1: float      # motional capacitance [F]
    C0: float      # shunt capacitance [F]

    @property
    def L1(self):
        return 1.0 / ((2 * np.pi * self.fs) ** 2 * self.C1)

    @property
    def Q(self):
        return 2 * np.pi * self.fs * self.L1 / self.R1


@dataclass(frozen=True)
class Amp:
    gm: float            # small-signal transconductance [A/V]
    Go: float = 0.0      # output conductance [S]
    Rf: float = np.inf   # gate-drain bias resistor [ohm]
    Isat: float = np.inf  # tanh current limit [A] (transient / amplitude only)


@dataclass(frozen=True)
class Loads:
    Cg: float
    Cd: float


def load_cap(L: Loads):
    return L.Cg * L.Cd / (L.Cg + L.Cd)


def zc(xt: Crystal, amp: Amp, L: Loads, w):
    """Impedance across the crystal terminals with the motional arm removed.
    Nodal analysis: inject +I at the gate node, -I at the drain node."""
    s = 1j * w
    Gf = 0.0 if np.isinf(amp.Rf) else 1.0 / amp.Rf
    y0 = s * xt.C0 + Gf
    Y = np.array([[s * L.Cg + y0, -y0],
                  [amp.gm - y0, s * L.Cd + amp.Go + y0]], dtype=complex)
    v = np.linalg.solve(Y, np.array([1.0, -1.0], dtype=complex))
    return v[0] - v[1]


def vittoz_re_zc(xt: Crystal, gm, L: Loads, w):
    Cs = L.Cg * L.Cd + xt.C0 * (L.Cg + L.Cd)
    return -gm * L.Cg * L.Cd / ((gm * xt.C0) ** 2 + (w * Cs) ** 2)


def rneg_max(xt: Crystal, L: Loads, w):
    """Peak negative resistance over all gm, and the gm where it occurs."""
    Cs = L.Cg * L.Cd + xt.C0 * (L.Cg + L.Cd)
    return L.Cg * L.Cd / (2 * w * xt.C0 * Cs), w * Cs / xt.C0


def gm_crit(xt: Crystal, L: Loads, w):
    """Both roots of Re Zc = -R1 (Go = 1/Rf = 0). None if R1 > Rneg_max."""
    Cs = L.Cg * L.Cd + xt.C0 * (L.Cg + L.Cd)
    a, b, c = xt.R1 * xt.C0 ** 2, -L.Cg * L.Cd, xt.R1 * (w * Cs) ** 2
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    r = np.sqrt(disc)
    # small root written to avoid cancellation
    return 2 * c / (-b + r), (-b + r) / (2 * a)


def pulled_frequency(xt: Crystal, L: Loads):
    """Parallel-resonant frequency with load CL: fs (1 + C1 / (2 (C0 + CL)))."""
    return xt.fs * (1 + xt.C1 / (2 * (xt.C0 + load_cap(L))))


def state_matrix(xt: Crystal, amp: Amp, L: Loads, gm=None):
    """Linear model x = [vg, vd, i_m, vC1]; i_m flows gate -> drain."""
    gm = amp.gm if gm is None else gm
    Gf = 0.0 if np.isinf(amp.Rf) else 1.0 / amp.Rf
    Cm = np.array([[L.Cg + xt.C0, -xt.C0], [-xt.C0, L.Cd + xt.C0]])
    Ci = np.linalg.inv(Cm)
    # node currents (into node) as a linear function of x
    J = np.array([[-Gf, Gf, -1.0, 0.0],
                  [Gf - gm, -Gf - amp.Go, 1.0, 0.0]])
    A = np.zeros((4, 4))
    A[0:2] = Ci @ J
    A[2] = np.array([1.0, -1.0, -xt.R1, -1.0]) / xt.L1
    A[3] = np.array([0.0, 0.0, 1.0, 0.0]) / xt.C1
    return A


def oscillation_pole(xt: Crystal, amp: Amp, L: Loads, gm=None):
    """The pole near the crystal resonance (largest imaginary part)."""
    ev = np.linalg.eigvals(state_matrix(xt, amp, L, gm))
    return ev[np.argmax(ev.imag)]


def frequency_estimate(xt: Crystal, amp: Amp, L: Loads):
    """Solve w L1 - 1/(w C1) + Im Zc(w) = 0. Unlike pulled_frequency this
    keeps the gm dependence of Im Zc: the amplifier itself pulls the crystal."""
    f = lambda fr: (2 * np.pi * fr * xt.L1 - 1 / (2 * np.pi * fr * xt.C1)
                    + zc(xt, amp, L, 2 * np.pi * fr).imag)
    return brentq(f, xt.fs, xt.fs * (1 + 0.5 * xt.C1 / xt.C0), xtol=1e-6)


def sigma_estimate(xt: Crystal, amp: Amp, L: Loads):
    w = 2 * np.pi * frequency_estimate(xt, amp, L)
    return -(xt.R1 + zc(xt, amp, L, w).real) / (2 * xt.L1)


def gm_crit_exact(xt: Crystal, amp: Amp, L: Loads, gm_hi=None):
    """Lowest gm where the pole crosses into the right half plane
    (includes Go and Rf)."""
    f = lambda g: oscillation_pole(xt, amp, L, g).real
    lo, hi = 1e-9, gm_hi if gm_hi else amp.gm
    if f(hi) <= 0:
        raise ValueError("loop does not start at the upper gm bound")
    return brentq(f, lo, hi, xtol=1e-15, rtol=1e-12)


def tanh_gm_eff(gm, Isat, A, n=4096):
    """Describing function of Isat*tanh(gm v / Isat) for v = A cos(th)."""
    th = (np.arange(n) + 0.5) * 2 * np.pi / n
    i = Isat * np.tanh(gm * A * np.cos(th) / Isat)
    return 2.0 * np.mean(i * np.cos(th)) / A


def predicted_amplitude(xt: Crystal, amp: Amp, L: Loads):
    """Gate amplitude where gm_eff(A) puts the pole on the jw axis."""
    g0 = gm_crit_exact(xt, amp, L)
    hi = amp.Isat / amp.gm * 1e3
    return brentq(lambda a: tanh_gm_eff(amp.gm, amp.Isat, a) - g0, 1e-9, hi)


def simulate(xt: Crystal, amp: Amp, L: Loads, cycles, steps_per_cycle=96,
             x0=None):
    """Fixed-step RK4 of the nonlinear circuit. Returns t, vg, i_m."""
    A_lin = state_matrix(xt, replace(amp, gm=0.0), L)
    Cm = np.array([[L.Cg + xt.C0, -xt.C0], [-xt.C0, L.Cd + xt.C0]])
    b = np.zeros(4)
    b[0:2] = np.linalg.inv(Cm) @ np.array([0.0, -1.0])  # amp sinks from drain

    def f(x):
        return A_lin @ x + b * amp.Isat * np.tanh(amp.gm * x[0] / amp.Isat)

    dt = 1.0 / (xt.fs * steps_per_cycle)
    n = int(cycles * steps_per_cycle)
    x = np.array([0.0, 0.0, 0.0, 1e-4]) if x0 is None else np.asarray(x0, float)
    vg = np.empty(n + 1)
    im = np.empty(n + 1)
    vg[0], im[0] = x[0], x[2]
    for k in range(n):
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        vg[k + 1], im[k + 1] = x[0], x[2]
    return np.arange(n + 1) * dt, vg, im


def cycle_peaks(t, v, fs, steps_per_cycle):
    """Peak |v| in each nominal cycle."""
    m = len(v) // steps_per_cycle
    blk = np.abs(v[:m * steps_per_cycle]).reshape(m, steps_per_cycle)
    tc = t[:m * steps_per_cycle].reshape(m, steps_per_cycle)[:, 0]
    return tc, blk.max(axis=1)


def report(name, xt: Crystal, amp: Amp, L: Loads, a0=1e-6, a1=None):
    w = 2 * np.pi * frequency_estimate(xt, amp, L)
    rz = zc(xt, amp, L, w).real
    rmax, gpk = rneg_max(xt, L, w)
    roots = gm_crit(xt, L, w)
    p = oscillation_pole(xt, amp, L)
    print(f"--- {name}")
    print(f"  crystal fs={xt.fs/1e6:.6f} MHz R1={xt.R1:.0f} ohm C1={xt.C1*1e15:.1f} fF "
          f"C0={xt.C0*1e12:.1f} pF L1={xt.L1*1e3:.3f} mH Q={xt.Q:.0f}")
    print(f"  loads Cg={L.Cg*1e12:.0f} pF Cd={L.Cd*1e12:.0f} pF CL={load_cap(L)*1e12:.1f} pF, "
          f"gm={amp.gm*1e3:.2f} mA/V")
    print(f"  Re Zc = {rz:8.1f} ohm   margin |Re Zc|/R1 = {-rz/xt.R1:5.2f}")
    print(f"  Rneg max = {rmax:.1f} ohm at gm = {gpk*1e3:.1f} mA/V")
    if roots is None:
        print("  gm_crit: none, R1 exceeds Rneg max -> cannot start at any gm")
    else:
        print(f"  gm_crit = {roots[0]*1e3:.4f} mA/V (upper root {roots[1]*1e3:.1f} mA/V)")
    ppm = lambda fr: (fr / xt.fs - 1) * 1e6
    print(f"  pole: sigma = {p.real:.4e} 1/s (estimate {sigma_estimate(xt, amp, L):.4e})")
    print(f"  pulling: pole {ppm(p.imag / (2 * np.pi)):+.2f} ppm, Im Zc estimate "
          f"{ppm(frequency_estimate(xt, amp, L)):+.2f} ppm, "
          f"gm-free C1/2(C0+CL) {ppm(pulled_frequency(xt, L)):+.2f} ppm")
    if p.real > 0 and a1 is not None:
        ts = np.log(a1 / a0) / p.real
        print(f"  startup {a0*1e6:.0f} uV -> {a1:.2f} V: {ts*1e3:.3f} ms "
              f"({ts*xt.fs:.0f} cycles)")
    return p


def main():
    # 20 MHz AT-cut fundamental, typical datasheet values, CL = 12 pF
    xt20 = Crystal(fs=20e6, R1=30.0, C1=15e-15, C0=4e-12)
    L20 = Loads(Cg=22e-12, Cd=22e-12)
    amp = Amp(gm=5e-3, Go=50e-6, Rf=1e6)
    report("20 MHz AT-cut, MCU-style Pierce", xt20, amp, L20, a1=1.0)

    print("\n  gm sweep (Go = 0, Rf open):  gm [mA/V]   Re Zc [ohm]")
    w = 2 * np.pi * pulled_frequency(xt20, L20)
    for g in [0.5e-3, 1e-3, 2e-3, 5e-3, 20e-3, 100e-3, 1.0]:
        print(f"      {g*1e3:9.1f}   {vittoz_re_zc(xt20, g, L20, w):9.1f}")

    # same circuit, worst-case aged crystal and larger loads: no gm helps
    xt_bad = Crystal(fs=20e6, R1=150.0, C1=15e-15, C0=7e-12)
    L_big = Loads(Cg=33e-12, Cd=33e-12)
    print()
    report("Aged 20 MHz crystal (R1=150, C0=7 pF) with 33 pF loads", xt_bad,
           Amp(gm=50e-3), L_big)

    # 4 MHz ceramic resonator: low Q, simulated end to end
    cer = Crystal(fs=4e6, R1=10.0, C1=5e-12, C0=35e-12)
    Lc = Loads(Cg=30e-12, Cd=30e-12)
    ampc = Amp(gm=0.5e-3, Go=20e-6, Rf=1e6, Isat=80e-6)
    print()
    p = report("4 MHz ceramic resonator, transient check", cer, ampc, Lc)
    spc = 96
    t, vg, _ = simulate(cer, ampc, Lc, cycles=3000, steps_per_cycle=spc)
    tc, pk = cycle_peaks(t, vg, cer.fs, spc)
    lin = (pk > 3 * pk[5]) & (pk < 0.02 * ampc.Isat / ampc.gm)
    slope = np.polyfit(tc[lin], np.log(pk[lin]), 1)[0]
    a_pred = predicted_amplitude(cer, ampc, Lc)
    a_sim = pk[-100:].mean()
    print(f"  simulated growth {slope:.4e} 1/s vs pole {p.real:.4e} "
          f"({(slope/p.real-1)*100:+.2f} %)")
    print(f"  steady gate amplitude {a_sim*1e3:.1f} mV vs describing function "
          f"{a_pred*1e3:.1f} mV ({(a_sim/a_pred-1)*100:+.2f} %)")


if __name__ == "__main__":
    main()
