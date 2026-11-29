# Astron Built this AP
# Project 069 | PID and control systems | Launch vehicle TVC pitch autopilot: drift-minimum vs load relief
# Author: Aditya (aditya-astron)
# Date: 2026-11-29 IST
"""
Pitch autopilot for a 250 t launcher at max-q (q = 35 kPa, V = 450 m/s, CP 8 m
ahead of the CG). Hold the short-term attitude dynamics at wn = 1.6 rad/s,
zeta = 0.7 and trade how the same stiffness is split between attitude and
angle-of-attack feedback: attitude hold, drift-minimum, or load relief.
"""
from dataclasses import replace

import numpy as np

import autopilot as ap

D2R = ap.D2R
v = ap.Vehicle()
srv = ap.Servo()
S, KD = ap.stiffness_design(v)
c, r = ap.drift_ratio(v)
gdm = ap.drift_min_gains(v)


def header(t):
    print(f"\n{t}")


header("Vehicle at max-q")
print(f"  N_alpha = q S CNa = {v.n_alpha/1e6:.4f} MN/rad")
print(f"  mu_a = {v.mu_a:.5f} 1/s^2  (open-loop divergence {np.sqrt(v.mu_a):.4f} 1/s, "
      f"doubling {np.log(2)/np.sqrt(v.mu_a):.2f} s)")
print(f"  mu_c = {v.mu_c:.4f} 1/s^2, a_x = {v.a_x:.2f}, L_a = {v.L_a:.3f}, a_c = {v.a_c:.2f} m/s^2")
print(f"  trim gimbal per alpha c = mu_a/mu_c = {c:.4f}")
print(f"  short-term design wn 1.6, zeta 0.7: S = Kp + Ka = {S:.4f}, Kd = {KD:.4f} s")
print(f"  drift-minimum: r = (L_a + a_c c)/a_x = {r:.4f} -> Kp = {gdm.kp:.4f}, Ka = {gdm.ka:.4f}")

header("Short-term loop margins at drift-minimum gains (servo 30 rad/s, 0.7)")
s0 = replace(srv, delay=0.0)
kr = ap.routh_short_term(v, s0, gdm)
ke = ap.gain_margins_eig(v, s0, gdm)
mf = ap.margins_freq(v, s0, gdm)
print(f"  no delay   Routh  k in [{kr[0]:.6f}, {kr[1]:.4f}]")
print(f"             eig    k in [{ke[0]:.6f}, {ke[1]:.4f}]")
print(f"             Bode   k in [{mf['k_lo']:.6f}, {mf['k_hi']:.4f}], "
      f"PM {mf['pm']/D2R:.2f} deg at {mf['wc']:.4f} rad/s")
print(f"  lower GM closed form mu_a/(mu_c S) = {v.mu_a/(v.mu_c*S):.6f}")
s8 = replace(srv, pade=8)
ke = ap.gain_margins_eig(v, s8, gdm)
mf = ap.margins_freq(v, srv, gdm)
print(f"  40 ms delay eig (Pade 8) k in [{ke[0]:.6f}, {ke[1]:.4f}]")
print(f"             Bode (exact) k in [{mf['k_lo']:.6f}, {mf['k_hi']:.4f}]  "
      f"= {20*np.log10(mf['k_lo']):.1f} / +{20*np.log10(mf['k_hi']):.1f} dB")
print(f"             PM {mf['pm']/D2R:.2f} deg at {mf['wc']:.4f} rad/s, delay margin {mf['delay_margin']*1e3:.1f} ms")
sdm = replace(srv, delay=srv.delay + mf["delay_margin"], pade=10)
A, _ = ap.closed_loop(v, sdm, gdm, drift=False)
ev = np.linalg.eigvals(A)
i = np.argmax(ev.real)
print(f"  check: delay {sdm.delay*1e3:.1f} ms puts a pole at {ev[i].real:+.1e} {abs(ev[i].imag):+.4f}j "
      f"(wc {mf['wc']:.4f})")

header("Gain family at fixed short-term stiffness: closed-loop poles (full model, 40 ms delay as Pade 8)")
print("  Kp/S    Kp      Ka      attitude pair             drift pole exact  quasi-static")
fams = [1.0, 0.85, gdm.kp / S, 0.5, 0.25, 0.0]
for f in fams:
    g = ap.family(v, f * S)
    A, _ = ap.closed_loop(v, s8, g, drift=True)
    ev = np.linalg.eigvals(A)
    real = ev[np.abs(ev.imag) < 1e-9]
    drift = real[np.argmin(np.abs(real))]
    pair = ev[(ev.imag > 0.3) & (ev.imag < 3)][0]
    print(f"  {f:5.3f}  {g.kp:6.4f}  {g.ka:6.4f}  {pair.real:+.4f} {pair.imag:+.4f}j       "
          f"{drift.real:+.5f}        {ap.drift_pole_quasistatic(v, g):+.5f}")

header("Step wind 10 m/s, no limits, no delay: RK4 vs matrix exponential at t = 20 s")
s_nd = replace(srv, delay=0.0)
for name, g in [("attitude hold", ap.family(v, S)), ("drift-minimum", gdm), ("load-minimum", ap.family(v, 0.0))]:
    sim = ap.simulate(v, s_nd, g, lambda t: 10.0 * np.ones_like(np.asarray(t, float)), t_end=20.0, limits=False)
    xe = ap.step_wind_exact(v, s_nd, g, 10.0, [20.0])[0]
    err = max(abs(sim["zdot"][-1] - xe[0]), abs(sim["theta"][-1] - xe[1]) / D2R, abs(sim["delta"][-1] - xe[3]) / D2R)
    a = sim["alpha"][-1]
    zdd = v.a_x * sim["theta"][-1] + v.L_a * a + v.a_c * sim["delta"][-1]
    print(f"  {name:14s} alpha {a/D2R:+.4f} deg  delta/alpha {sim['delta'][-1]/a if abs(a) > 1e-9 else float('nan'):.4f}  "
          f"zddot {zdd:+.4f} m/s^2  zdot {sim['zdot'][-1]:+.3f} m/s  max err {err:.1e}")
print("  (max err: m/s on zdot, deg on theta and delta)")

header("Shear 0-20 m/s over 4 s + 9 m/s 1-cosine gust, 40 ms delay, 6 deg / 20 deg/s servo limits")
print("  Kp/S   peak q.alpha  peak delta  peak rate  peak theta   zdot(25s)  z(25s)")
print("         kPa deg        deg         deg/s      deg          m/s        m")
rows = []
for f in [1.0, 0.85, 0.7, gdm.kp / S, 0.55, 0.4, 0.25, 0.1, 0.0]:
    g = ap.family(v, f * S)
    sim = ap.simulate(v, srv, g, ap.wind_profile, t_end=25.0)
    qa = np.max(np.abs(sim["alpha"])) / D2R * v.qbar / 1e3
    rate = np.max(np.abs(np.diff(sim["delta"]) / np.diff(sim["t"]))) / D2R
    row = (f, qa, np.max(np.abs(sim["delta"])) / D2R, rate, np.max(np.abs(sim["theta"])) / D2R,
           sim["zdot"][-1], sim["z"][-1])
    rows.append(row)
    tag = "  <- drift-min" if abs(f - gdm.kp / S) < 1e-12 else ""
    print("  {:5.3f}  {:8.2f}      {:6.3f}      {:6.3f}     {:+7.3f}     {:+7.3f}   {:+7.1f}".format(*row) + tag)
qa_att = rows[0][1]
qa_dm = [x for x in rows if abs(x[0] - gdm.kp / S) < 1e-12][0][1]
print(f"  free-stream alpha at 29 m/s total: {np.arctan(29/450)/D2R:.3f} deg -> "
      f"{np.arctan(29/450)/D2R*v.qbar/1e3:.1f} kPa deg")
print(f"  drift-minimum cuts peak q.alpha by {100*(1-qa_dm/qa_att):.1f} % vs attitude hold")


header("Most load relief inside a 50 m drift budget at 25 s")
def z_end(f):
    return ap.simulate(v, srv, ap.family(v, f * S), ap.wind_profile, t_end=25.0)["z"][-1]
lo, hi = 0.0, gdm.kp / S          # z(lo) < -50, z(hi) > -50
for _ in range(30):
    m = 0.5 * (lo + hi)
    if z_end(m) < -50.0:
        lo = m
    else:
        hi = m
g = ap.family(v, hi * S)
sim = ap.simulate(v, srv, g, ap.wind_profile, t_end=25.0)
qa = np.max(np.abs(sim["alpha"])) / D2R * v.qbar / 1e3
print(f"  Kp/S = {hi:.4f} (Kp {g.kp:.4f}, Ka {g.ka:.4f}): peak q.alpha {qa:.2f} kPa deg "
      f"({100*(1-qa/qa_att):.1f} % below attitude hold), z(25 s) {sim['z'][-1]:+.1f} m, "
      f"peak delta {np.max(np.abs(sim['delta']))/D2R:.3f} deg")
