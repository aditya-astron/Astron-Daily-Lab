# Astron Built this AP
# Project 076 | Navigation / Orbital mechanics | Mars approach B-plane targeting for an entry corridor
# Author: Aditya (aditya-astron)
# Date: 2026-12-02 IST
"""
Mars arrival at v_inf = 3.0 km/s, asymptote RA 140 deg, dec -20 deg (Mars
equator). Entry interface 125 km, inertial flight-path angle -15.5 deg
(MSL-class), orbit inclination 40 deg, corridor +-0.25 deg.

1. Closed-form entry geometry and the corridor width in the B-plane.
2. Conic aim flown through J2 and the solar tide; Newton re-targeting.
3. How the conic-aim miss depends on where the Sun is.
4. Corridor width vs arrival speed.
5. Delivery dispersion: linear map vs Monte Carlo (conic and full force).
"""
import numpy as np
from scipy.stats import norm

import bplane as bp
import targeting as tg

V_INF = 3.0
RA, DEC = np.radians(140.0), np.radians(-20.0)
H_EI = 125.0
GAMMA = np.radians(-15.5)
INC = np.radians(40.0)
CORRIDOR = np.radians(0.25)
R_START = 5.0e5
SUN_LON0 = np.radians(40.0)


def main():
    vinf = bp.vinf_vector(V_INF, RA, DEC)
    r_ei = bp.R_EQ + H_EI
    d = np.degrees

    print("1. Entry geometry, two-body closed forms")
    print("---------------------------------------")
    v_ei = bp.entry_speed(V_INF, r_ei)
    b = bp.b_for_entry_angle(V_INF, r_ei, GAMMA)
    b_graze = bp.b_for_entry_angle(V_INF, r_ei, 0.0)
    dbdg = 1 / bp.dgamma_db(V_INF, r_ei, GAMMA)
    a = bp.MU / V_INF ** 2
    e = np.sqrt(1 + (b / a) ** 2)
    tof = bp.time_from_periapsis(R_START, e, a) - bp.time_from_periapsis(r_ei, e, a)
    print(f"v_EI = sqrt(v_inf^2 + 2 mu / r_EI)        = {v_ei:.4f} km/s")
    print(f"|B|  = r_EI v_EI cos(gamma) / v_inf       = {b:.2f} km")
    print(f"grazing |B| (gamma = 0)                   = {b_graze:.2f} km")
    print(f"vacuum periapsis altitude                 = {bp.periapsis_radius(V_INF, b) - bp.R_EQ:.1f} km")
    print(f"d|B|/dgamma = -r_EI v_EI sin(gamma)/v_inf = {abs(dbdg) * np.pi / 180:.2f} km/deg")
    print(f"+-{d(CORRIDOR):.2f} deg corridor  ->  +-{abs(dbdg) * CORRIDOR:.2f} km along B")
    print(f"time of flight {R_START:.0f} km -> EI       = {tof / 86400:.4f} d")
    th = bp.theta_for_inclination(vinf, INC)
    print(f"cos i = cos(theta) cos(dec): theta = {d(th):.3f} deg for i = {d(INC):.0f} deg")

    print("\n2. Conic aim through the real force field, then Newton re-targeting")
    print("-------------------------------------------------------------------")
    aim0 = tg.conic_aim(vinf, r_ei, GAMMA, INC)
    print(f"conic aim  B.T = {aim0[0]:.3f} km  B.R = {aim0[1]:.3f} km")
    print(" force model          gamma_EI(conic aim)  inc_EI    dB.T [km]  dB.R [km]  "
          "Newton |err| per iteration")
    models = [("two-body", False, None), ("J2", True, None),
              ("Sun tide", False, SUN_LON0), ("J2 + Sun tide", True, SUN_LON0)]
    for name, j2, sun in models:
        ap = tg.Approach(vinf, R_START, r_ei, j2, sun)
        en = ap.fly(*aim0)
        aim, hist = ap.solve(aim0, GAMMA, INC)
        h = " ".join(f"{x:.0e}" for x in hist)
        print(f" {name:15s} {d(en['gamma']):16.4f} {d(en['inc']):12.4f} "
              f"{aim[0] - aim0[0]:10.3f} {aim[1] - aim0[1]:10.3f}  {h}")
    ap = tg.Approach(vinf, R_START, r_ei, True, SUN_LON0)
    aim_full, _ = ap.solve(aim0, GAMMA, INC)
    en = ap.fly(*aim_full)
    print(f"targeted: gamma {d(en['gamma']):.6f} deg, inc {d(en['inc']):.6f} deg, "
          f"v {en['v']:.4f} km/s, lat {d(en['lat']):.3f} deg, tof {en['tof'] / 86400:.4f} d")

    print("\n3. Conic-aim miss vs Sun direction (J2 + Sun tide)")
    print("--------------------------------------------------")
    print(" Sun lon [deg]  angle S-Sun [deg]  gamma miss [deg]  re-aim |dB| [km]")
    for lon in np.radians(np.arange(0, 180, 22.5)):
        ap = tg.Approach(vinf, R_START, r_ei, True, lon)
        en = ap.fly(*aim0)
        aim, _ = ap.solve(aim0, GAMMA, INC)
        ang = np.degrees(np.arccos(bp.unit(vinf) @ bp.unit(bp.sun_position(0, lon))))
        print(f" {np.degrees(lon):12.1f} {ang:16.1f} {d(en['gamma'] - GAMMA):17.4f} "
              f"{np.linalg.norm(aim - aim0):15.2f}")

    print("\n4. Corridor width vs arrival speed (gamma = -15.5 deg)")
    print("-----------------------------------------------------")
    print(" v_inf [km/s]  v_EI [km/s]   |B| [km]  km per deg  +-0.25 deg [km]")
    for vi in (2.5, 3.0, 3.5, 4.0, 5.0, 6.0):
        k = abs(1 / bp.dgamma_db(vi, r_ei, GAMMA)) * np.pi / 180
        print(f" {vi:11.1f} {bp.entry_speed(vi, r_ei):12.4f} "
              f"{bp.b_for_entry_angle(vi, r_ei, GAMMA):10.1f} {k:11.2f} {k * 0.25:15.2f}")

    print("\n5. Delivery dispersion -> entry angle")
    print("------------------------------------")
    # Navigation delivery ellipse in the B-plane: 4 x 1.5 km (1-sigma), major
    # axis 30 deg from T toward R
    phi = np.radians(30.0)
    rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    P = rot @ np.diag([4.0 ** 2, 1.5 ** 2]) @ rot.T
    ap = tg.Approach(vinf, R_START, r_ei, True, SUN_LON0)
    J = ap.jacobian(aim_full)
    sig_lin = np.sqrt(J[0] @ P @ J[0])
    b_hat = aim0 / np.linalg.norm(aim0)
    g_conic = bp.dgamma_db(V_INF, r_ei, GAMMA) * b_hat
    print(f"full-force d gamma / d(B.T, B.R) = {d(J[0][0]) * 1e3:.4f}, {d(J[0][1]) * 1e3:.4f} mdeg/km")
    print(f"conic      d gamma / d(B.T, B.R) = {d(g_conic[0]) * 1e3:.4f}, {d(g_conic[1]) * 1e3:.4f} mdeg/km")
    print(f"linear sigma_gamma = {d(sig_lin):.4f} deg  (3-sigma {3 * d(sig_lin):.4f})")

    rng = np.random.default_rng(76)
    L = np.linalg.cholesky(P)
    dB = rng.standard_normal((200_000, 2)) @ L.T
    g_mc = bp.entry_angle_for_b(V_INF, r_ei, np.linalg.norm(aim0 + dB, axis=1))
    print(f"conic MC (200k):   mean {d(g_mc.mean()):.4f}, sigma {d(g_mc.std()):.4f} deg, "
          f"P(outside +-0.25) = {np.mean(np.abs(g_mc - GAMMA) > CORRIDOR):.4f} "
          f"(Gaussian {2 * norm.sf(CORRIDOR / sig_lin):.4f})")
    n_full = 400
    g_full = np.array([ap.fly(*(aim_full + x))["gamma"] for x in dB[:n_full]])
    print(f"full-force MC ({n_full}): mean {d(g_full.mean()):.4f}, sigma {d(g_full.std()):.4f} deg")
    s_req = CORRIDOR / 3 / abs(bp.dgamma_db(V_INF, r_ei, GAMMA))
    print(f"3-sigma inside +-0.25 deg needs sigma along B_hat <= {s_req:.2f} km; "
          f"this ellipse gives {np.sqrt(b_hat @ P @ b_hat):.2f} km")


if __name__ == "__main__":
    main()
