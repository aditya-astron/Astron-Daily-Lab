# Astron Built this AP
# Project 097 | Electronics and Circuit Analysis | Harness reflections and termination: Bergeron, FDTD and Laplace-domain line solvers
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""
Study of a 100 ohm differential data harness between two spacecraft boxes:

  A. Solver cross-checks (Bergeron vs closed-form lattice, Bergeron vs
     Laplace with a reactive receiver, FDTD vs Laplace on a lossy line).
  B. Termination options on a 3 m harness with 2 ns edges: none, series,
     parallel and AC (R-C) termination. Single-edge overshoot, ringback,
     settling and static power, then the 20 Mbit/s PRBS7 eye.
  C. When does an unterminated line need termination? Overshoot versus
     one-way delay over rise time, against the Td < tr/2 and tr/6 rules.
  D. Long harness with conductor skin effect (24 AWG pair): rise time,
     DC attenuation and eye height at 20 Mbit/s versus length.

Odd-mode model: the differential pair is one 100 ohm line, the driver is a
Thevenin source of 20 ohm differential output resistance, the receiver is
12 kohm in parallel with 5 pF. Voltages are per volt of open-circuit drive;
NRZ data swings between -1 and +1.
"""
import numpy as np

from tline import (C0, ErfEdge, Line, Load, bergeron, edge_metrics,
                   fdtd, laplace_response, lattice_resistive,
                   twisted_pair_skin)

Z0 = 100.0
VEL = 0.70 * C0          # PTFE-insulated twisted pair
RS = 20.0
R_RX, C_RX = 12e3, 5e-12
TR = 2e-9
TBIT = 50e-9             # 20 Mbit/s


def prbs7(n):
    """x^7 + x^6 + 1 maximal-length sequence."""
    reg = 0x7F
    out = []
    for _ in range(n):
        b = ((reg >> 6) ^ (reg >> 5)) & 1
        out.append(reg & 1)
        reg = ((reg << 1) | b) & 0x7F
    return np.array(out)


def eye(t, v, bits, tbit, t_first, skip=8, nphase=100):
    """Vertical eye opening at the best sampling phase. t_first is the time
    the first edge reaches 50 % at the source; samples are taken at
    t_first + k tbit + phase for k >= skip."""
    best = (-np.inf, 0.0)
    k = np.arange(skip, len(bits))
    for ph in np.linspace(0, tbit, nphase, endpoint=False):
        y = np.interp(t_first + k * tbit + ph, t, v)
        ones, zeros = y[bits[k] == 1], y[bits[k] == 0]
        h = ones.min() - zeros.max()
        if h > best[0]:
            best = (h, ph)
    return best


def termination_cases(cac):
    yield "none", 0.0, Load(R_RX, [(0.0, C_RX)])
    yield "series 80", Z0 - RS, Load(R_RX, [(0.0, C_RX)])
    rp = 1 / (1 / Z0 - 1 / R_RX)      # parallel value that makes 100 ohm total
    yield "parallel 101", 0.0, Load(1 / (1 / rp + 1 / R_RX), [(0.0, C_RX)])
    for c in cac:
        yield f"AC 100+{c * 1e12:g}p", 0.0, Load(R_RX, [(Z0, c), (0.0, C_RX)])


def static_power(rs_tot, load):
    """DC power in the receiver-end resistors at either logic level for a
    +-1 V open-circuit driver; series R-C branches carry no DC current."""
    rl = 1 / load.g
    v = rl / (rs_tot + rl)
    return v * v / rl


def part_a():
    print("A. Solver cross-checks (2 ns edge, Z0 = 100, Rs = 20)")
    td = 3.0 / VEL
    vs = ErfEdge.step(TR)
    for rl in (np.inf, 150.0, 47.0):
        t, _, v2 = bergeron(Z0, td, RS, Load(rl), vs, 20 * td, m=100)
        ref = lattice_resistive(Z0, td, RS, rl, vs, t)
        print(f"   Bergeron vs lattice, RL = {rl:>5}: max |dV| = {abs(v2 - ref).max():.1e}")
    ld = Load(R_RX, [(0.0, C_RX)])
    line = Line(Z0, VEL, 3.0)
    prev = None
    for m in (50, 100, 200, 400):
        t, _, v2 = bergeron(Z0, td, RS, ld, vs, 20 * td, m=m)
        tl, _, l2 = laplace_response(line, RS, ld, vs, 20 * td, td / m)
        n = min(len(v2), len(l2))
        e = abs(v2[:n] - l2[:n]).max()
        order = "" if prev is None else f"   order {np.log2(prev / e):.2f}"
        print(f"   Bergeron vs Laplace, 5 pF rx, M = {m:3d}: {e:.2e}{order}")
        prev = e
    lossy = Line(Z0, VEL, 3.0, r_dc=0.6, g=1e-4)
    tl, _, l2 = laplace_response(lossy, RS, Load(150.0, [(0.0, C_RX)]), vs, 10 * td, 0.01e-9)
    prev = None
    for nz in (100, 200, 400, 800):
        t, _, f2 = fdtd(lossy, RS, 150.0, C_RX, vs, 10 * td, nz=nz)
        e = abs(f2 - np.interp(t, tl, l2)).max()
        order = "" if prev is None else f"   order {np.log2(prev / e):.2f}"
        print(f"   FDTD vs Laplace, lossy RLGC, nz = {nz:3d}: {e:.2e}{order}")
        prev = e
    print()


def part_b():
    length = 3.0
    td = length / VEL
    print(f"B. Termination options, {length:g} m harness (Td = {td * 1e9:.2f} ns), "
          f"tr = {TR * 1e9:g} ns")
    print("   single 0 -> 1 V edge (open-circuit), receiver voltage")
    print("   case             V_dc     overshoot  ringback  settle_5%[ns]  "
          "P_static[mW]")
    vs = ErfEdge.step(TR)
    ts = vs.t0s[0]
    for name, rser, ld in termination_cases([22e-12, 100e-12, 470e-12]):
        t, _, v2 = bergeron(Z0, td, RS + rser, ld, vs, 40 * td, m=100)
        vf = (1 / ld.g) / (RS + rser + 1 / ld.g)   # DC divider
        mt = edge_metrics(t, v2, vf)
        p = static_power(RS + rser, ld)
        print(f"   {name:15s}  {vf:7.4f}  {100 * max(mt['overshoot'], 0.0):7.1f} %  "
              f"{mt['ringback']:7.3f}   {(mt['settle'] - ts) * 1e9:9.1f}      "
              f"{1e3 * p:8.3f}")
    print()

    bits = prbs7(127)
    src = ErfEdge.bits(bits, TBIT, TR)
    t_first = src.t0s[0]
    print(f"   PRBS7 at {1e-6 / TBIT:g} Mbit/s, +-1 V drive: vertical eye at best phase")
    print("   case             eye [V]   ideal [V]  eye/ideal   RC/Td    RC/Tbit")
    rows = []
    for name, rser, ld in termination_cases([22e-12, 100e-12, 470e-12, 2.2e-9, 10e-9]):
        t, _, v2 = bergeron(Z0, td, RS + rser, ld, src, t_first + 127 * TBIT, m=60)
        h, ph = eye(t, v2, bits, TBIT, t_first + td)
        rl_dc = 1 / ld.g
        ideal = 2 * rl_dc / (RS + rser + rl_dc)
        rc = ld.branches[0][0] * ld.branches[0][1]
        extra = f"{rc / td:7.2f}  {rc / TBIT:7.2f}" if rc else ""
        print(f"   {name:15s}  {h:7.3f}   {ideal:7.3f}    {h / ideal:6.3f}    {extra}")
        rows.append((name, h))
    print()
    return rows


def part_c():
    print("C. Unterminated line (Rs = 20, 12k || 5 pF): overshoot vs Td/tr, tr = 2 ns")
    print("   Td/tr   length[m]   overshoot   ringback")
    vs = ErfEdge.step(TR)
    ratios = np.array([0.05, 0.1, 1 / 6, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    rows = []
    for r in ratios:
        td = r * TR
        t, _, v2 = bergeron(Z0, td, RS, Load(R_RX, [(0.0, C_RX)]), vs,
                            vs.t0s[0] + 60 * td + 40 * TR, m=max(40, int(200 * r)))
        mt = edge_metrics(t, v2, v2[-1])
        rows.append((r, mt["overshoot"]))
        print(f"   {r:5.3f}   {td * VEL:7.3f}    {100 * mt['overshoot']:7.2f} %   "
              f"{mt['ringback']:7.3f}")
    # Td/tr at which overshoot first reaches 5 %, 10 %, 20 % (bisection)
    def ov(r):
        td = r * TR
        t, _, v2 = bergeron(Z0, td, RS, Load(R_RX, [(0.0, C_RX)]), vs,
                            vs.t0s[0] + 60 * td + 40 * TR, m=max(60, int(300 * r)))
        return edge_metrics(t, v2, v2[-1])["overshoot"]
    for target in (0.05, 0.10, 0.20):
        lo, hi = 0.01, 3.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if ov(mid) < target else (lo, mid)
        print(f"   overshoot reaches {100 * target:4.0f} % at Td/tr = {hi:.3f}  "
              f"({hi * TR * VEL * 100:.1f} cm at 2 ns, "
              f"{hi * 10e-9 * VEL:.2f} m at 10 ns)")
    print()


def part_d():
    r_wire = 0.2555e-3            # 24 AWG
    r_dc, k = twisted_pair_skin(r_wire)
    f = 10e6
    r_ac = np.real(np.sqrt(r_dc ** 2 + k ** 2 * 2j * np.pi * f))
    print(f"D. 24 AWG pair: loop R_dc = {r_dc * 1e3:.1f} mohm/m, "
          f"R(10 MHz) = {r_ac:.3f} ohm/m; parallel 100 ohm, Rs = 20, tr = 2 ns")
    print("   length[m]  Td[ns]  V_end   V_dc_hand  rise10-90[ns]  erfc_hand[ns]  "
          "t50-Td[ns]  eye20M[V]  eye/ideal")
    bits = prbs7(127)
    rows = []
    for length in (1.0, 3.0, 10.0, 30.0, 60.0, 100.0, 150.0):
        line = Line(Z0, VEL, length, r_dc=r_dc, k_skin=k)
        ld = Load(Z0)
        vs = ErfEdge.step(TR)
        t_end = vs.t0s[0] + 3 * line.td + 2e-6
        t, _, v2 = laplace_response(line, RS, ld, vs, t_end, 0.1e-9)
        vf_hand = Z0 / (RS + Z0 + r_dc * length)
        mt = edge_metrics(t, v2, vf_hand)
        src = ErfEdge.bits(bits, TBIT, TR)
        tb, _, vb = laplace_response(line, RS, ld, src,
                                     src.t0s[0] + 127 * TBIT + 2 * line.td, 0.1e-9)
        h, _ = eye(tb, vb, bits, TBIT, src.t0s[0] + line.td)
        ideal = 2 * Z0 / (RS + Z0)
        # pure skin effect on a matched line: step = erfc(a / (2 sqrt t)),
        # a = K l / (2 Z0); 10-90 % at erfc^-1 = 1.1631 and 0.0889, combined
        # root-sum-square with the 2 ns driver edge
        a = k * length / (2 * Z0)
        t_skin = a * a / 4 * (1 / 0.08885599 ** 2 - 1 / 1.16308715 ** 2)
        hand = np.hypot(t_skin, TR)
        rows.append((length, mt["rise"], h / ideal))
        print(f"   {length:7.0f}   {line.td * 1e9:6.1f}   {v2[-1]:.4f}  {vf_hand:.4f}"
              f"      {mt['rise'] * 1e9:8.2f}      {hand * 1e9:8.2f}"
              f"      {(mt['t50'] - vs.t0s[0] - line.td) * 1e9:7.2f}"
              f"     {h:6.3f}    {h / ideal:6.3f}")
    # longest length with eye >= 50 % of ideal, by bisection on length
    def eye_frac(length):
        line = Line(Z0, VEL, length, r_dc=r_dc, k_skin=k)
        src = ErfEdge.bits(bits, TBIT, TR)
        tb, _, vb = laplace_response(line, RS, Load(Z0), src,
                                     src.t0s[0] + 127 * TBIT + 2 * line.td, 0.1e-9)
        return eye(tb, vb, bits, TBIT, src.t0s[0] + line.td)[0] / (2 * Z0 / (RS + Z0))
    lo, hi = 10.0, 400.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if eye_frac(mid) >= 0.5 else (lo, mid)
    print(f"   eye falls to 50 % of ideal at {lo:.1f} m for 20 Mbit/s")
    print()


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
