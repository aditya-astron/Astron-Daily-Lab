# Astron Built this AP
# Project 099 | Attitude control | Magnetic momentum unloading of reaction wheels in LEO
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""
Magnetic momentum unloading study.

  A. Orbit-averaged unloading matrix: closed form vs quadrature, inclination
  B. Floquet decay rates vs gain: averaging limit, high-gain limit, optimum
  C. Periodic steady state under a constant torque vs the averaged prediction
  D. 600 km SSO design: tilted rotating dipole, gravity gradient + solar
     torque, dipole saturation
"""
import numpy as np
from scipy.optimize import minimize_scalar

import unloading as U

np.set_printoptions(precision=5, suppress=True)


def section_a():
    print("A. Orbit-averaged unloading matrix Abar/Bs^2 (aligned dipole)")
    err = max(np.abs(U.avg_matrix_closed(np.radians(d), np.radians(o))
                     - U.avg_matrix_quad(np.radians(d), np.radians(o))).max()
              for d in (0, 28.5, 51.6, 97.8) for o in (0, 40, 230))
    print(f"   closed form vs 4096-point quadrature, 12 cases: max diff {err:.1e}")
    print("   polar orbit, node on x:", np.diag(U.avg_matrix_closed(np.pi / 2)),
          " (hand: 11/8, 5/2, 9/8)")
    print("   inc [deg]   eigenvalues of Abar/Bs^2      <|B|^2>/Bs^2   slowest axis . w")
    for d in (0.0, 28.5, 51.6, 75.0, 90.0, 97.8):
        i = np.radians(d)
        lam, V = np.linalg.eigh(U.avg_matrix_closed(i))
        w = U.orbit_axes(i, 0.0)[2]
        print(f"   {d:6.1f}    {lam[0]:8.5f} {lam[1]:8.5f} {lam[2]:8.5f}"
              f"      {1 + 1.5 * np.sin(i) ** 2:8.5f}       {abs(V[:, 0] @ w):.4f}")
    print("   equatorial: the orbit normal (along B) is never unloaded, eigenvalue 0\n")


def section_b(inc):
    print(f"B. Floquet decay rates per radian, i = {np.degrees(inc):.2f} deg")
    lam = np.linalg.eigvalsh(U.avg_matrix_closed(inc))
    G = U.high_gain_coefficient(inc)
    print(f"   averaging limit  eps * lambda_min = {lam[0]:.5f} eps")
    print(f"   high-gain limit  G / eps,  G = {G:.5f}"
          f"  (polar closed form 171/64 = {171 / 64:.6f}, computed"
          f" {U.high_gain_coefficient(np.pi / 2):.6f})")
    print("       eps     slowest    eps*lmin    G/eps     slow pair")
    for eps in (0.01, 0.03, 0.1, 0.3, 0.6, 0.9, 1.0, 2.0, 5.0, 20.0, 50.0):
        mu = np.linalg.eigvals(U.monodromy(eps, inc))
        mu = mu[np.argsort(-np.abs(mu))]
        r = -np.log(np.abs(mu[0])) / (2 * np.pi)
        kind = "complex" if abs(mu[0].imag) > 1e-12 * abs(mu[0]) else "real"
        print(f"   {eps:7.2f}   {r:8.5f}   {eps * lam[0]:8.5f}   {G / eps:8.5f}     {kind}")
    res = minimize_scalar(lambda e: -U.floquet_rates(e, inc)[0], bounds=(0.3, 3.0),
                          method="bounded", options={"xatol": 1e-4})
    eps_opt, r_opt = res.x, -res.fun
    print(f"   fastest slowest-mode decay: eps* = {eps_opt:.3f}, rate {r_opt:.4f}/rad"
          f" = e-fold in {1 / r_opt / (2 * np.pi):.3f} orbit")
    r_hi = U.floquet_rates(1.1 * eps_opt, inc)[0]
    print(f"   the peak is the point where the slow complex pair splits; 10 % more"
          f" gain drops the rate to {r_hi:.4f}/rad ({r_hi / r_opt:.2f}x)\n")
    return eps_opt


def section_c(inc):
    print("C. Periodic steady state, constant inertial torque tau (scaled), i ="
          f" {np.degrees(inc):.2f} deg")
    tau = np.array([1.0, -0.5, 0.8])
    Ab = U.avg_matrix_closed(inc)
    print("       eps   |mean err| / |avg pred|   ripple pk/|mean|   max|h|/|avg pred|")
    for eps in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        u, h = U.periodic_steady_state(eps, inc, tau)
        mean = U.orbit_mean(u, h)
        pred = np.linalg.solve(eps * Ab, tau)
        ripple = np.max(np.linalg.norm(h - mean[:, None], axis=0))
        hmax = np.max(np.linalg.norm(h, axis=0))
        print(f"   {eps:7.2f}        {np.linalg.norm(mean - pred) / np.linalg.norm(pred):.2e}"
              f"            {ripple / np.linalg.norm(mean):.4f}"
              f"            {hmax / np.linalg.norm(pred):.4f}")
    print("   (mean error from averaging is O(eps); ripple tau/n is independent of eps)\n")


def section_d(eps_opt):
    alt, inc = 600e3, np.radians(97.79)
    J = [[12.0, 0.4, -0.3], [0.4, 15.0, 0.2], [-0.3, 0.2, 9.0]]
    tau_s = [3e-6, -2e-6, 1e-6]
    m_max = 5.0
    sc0 = U.Spacecraft(alt, inc, 0.0, J, tau_s, k=0.0, m_max=m_max)
    n, Bs = sc0.n, sc0.Bs
    T = 2 * np.pi / n
    print(f"D. 600 km SSO design: n = {n:.6e} rad/s, period {T / 60:.2f} min,"
          f" Bs = {Bs * 1e9:.0f} nT, m_max = {m_max} A m^2")

    # Mean disturbance over an orbit (gravity gradient averages to
    # (3n^2/2)(p x Jp + q x Jq) for an inertially fixed body)
    p, q = sc0.p, sc0.q
    Jm = np.asarray(J)
    tau_gg_mean = 1.5 * n ** 2 * (np.cross(p, Jm @ p) + np.cross(q, Jm @ q))
    tg = np.linspace(0, T, 20001)
    num = np.trapezoid(np.array([sc0.tau_gg(t) for t in tg]), tg, axis=0) / T
    tau_mean = tau_gg_mean + np.asarray(tau_s)
    print(f"   mean GG torque {tau_gg_mean * 1e6} uN m (quadrature diff"
          f" {np.abs(num - tau_gg_mean).max():.1e}), peak"
          f" {max(np.linalg.norm(sc0.tau_gg(t)) for t in tg) * 1e6:.1f} uN m")
    print(f"   secular torque {tau_mean * 1e6} uN m ->"
          f" uncontrolled build-up {np.linalg.norm(tau_mean) * 86400:.4f} N m s/day")

    t, h, _ = sc0.simulate(np.zeros(3), 86400.0, control=False)
    print(f"   simulated without control, 1 day: |h| = {np.linalg.norm(h[:, -1]):.4f} N m s")

    Ab = U.avg_matrix_closed(inc)
    h0 = np.array([0.6, -0.4, 0.3])
    h0 *= 0.08 / np.linalg.norm(h0)
    print("\n   gain sweep, h0 = 0.08 N m s; steady state = mean |h| over day 2")
    print("   avg: Abar^-1 tau_mean / k   floq: exact periodic mean, aligned dipole"
          "   sim: tilted dipole rotating with Earth")
    print("      eps     k [1/(T^2 s)]     avg      floq      sim     max|h| d2"
          "  max|m| d1  max|m| d2  1 % dump  Floquet est [orbits]")
    for eps in (0.2, 0.4, 0.8, eps_opt, 2.0, 5.0):
        k = eps * n / Bs ** 2
        sc = U.Spacecraft(alt, inc, 0.0, J, tau_s, k=k, m_max=m_max)
        t, h, m = sc.simulate(h0, 2 * 86400.0, n_out=8001)
        hn = np.linalg.norm(h, axis=0)
        day2 = t >= 86400.0
        sim = np.linalg.norm(np.trapezoid(h[:, day2], t[day2], axis=1) / 86400.0)
        avg = np.linalg.norm(np.linalg.solve(k * Bs ** 2 * Ab, tau_mean))
        uu, hp = U.periodic_steady_state(
            eps, inc, lambda u: (sc.tau_gg(u / n) + sc.tau_solar) / n)
        floq = np.linalg.norm(U.orbit_mean(uu, hp))
        # pure dump with disturbances off: same tilted field and saturation
        free = U.Spacecraft(alt, inc, 0.0, np.zeros((3, 3)), np.zeros(3), k=k, m_max=m_max)
        tf, hf, _ = free.simulate(h0, 86400.0, n_out=8001)
        t_dump = tf[np.nonzero(np.linalg.norm(hf, axis=0) < 0.01 * 0.08)[0][0]] / T
        print(f"   {eps:7.3f}   {k:12.4e}   {avg:.5f}  {floq:.5f}  {sim:.5f}   {hn[day2].max():.5f}"
              f"    {np.abs(m[~day2]).max():6.3f}     {np.abs(m[day2]).max():6.3f}     {t_dump:5.2f}"
              f"      {np.log(100) / (2 * np.pi * U.floquet_rates(eps, inc)[0]):5.2f}")
    print("   (1 % dump: disturbances off, from h0 down to 0.0008 N m s; Floquet"
          " estimate ln(100)/(2 pi rate) assumes a pure exponential tail)")
    print(f"   steady dipole is set by the torque, |m| >= |tau|/|B| ="
          f" {np.linalg.norm(tau_mean) / (2 * Bs):.3f} A m^2 at the poles, whatever the gain")


if __name__ == "__main__":
    inc_sso = np.radians(97.79)
    section_a()
    eps_opt = section_b(inc_sso)
    section_c(inc_sso)
    section_d(eps_opt)
