# Astron Built this AP
# Project 134 | Numerical methods | Radau IIA stiff integrator for chemical kinetics and spacecraft thermal networks
# Author: Aditya (aditya-astron)
# Date: 2026-12-29 IST
#
# Runs every check and trade in the README and prints the numbers.

import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from radau import A, B, C, MU_REAL, solve, radau_step
from problems import (rober_f, rober_jac, ROBER_Y0, ROBER_REF_1E11,
                      pr_problem, ThermalNetwork)


def stability_function(z):
    # R(z) = 1 + z b^T (I - z A)^-1 1
    return 1 + z * B @ np.linalg.solve(np.eye(3) - z * A, np.ones(3))


def pade_23(z):
    return (1 + 2 * z / 5 + z * z / 20) / (1 - 3 * z / 5 + 3 * z * z / 20 - z ** 3 / 60)


def pr_fixed_error(lam, n_steps, T=1.0):
    f, j = pr_problem(lam)
    y, h = np.array([0.0]), T / n_steps
    for k in range(n_steps):
        y = radau_step(f, j(0, y), k * h, y, h, newton_tol=1e-15)
    return abs(y[0] - np.sin(T))


def dopri5_real_limit():
    # DOPRI5's 5th-order stability polynomial (6 effective stages).
    R = lambda x: (1 + x + x**2 / 2 + x**3 / 6 + x**4 / 24 + x**5 / 120
                   + x**6 / 600)
    return brentq(lambda x: abs(R(x)) - 1, -4.0, -2.0)


def section_tableau():
    print("== Tableau and stability ==")
    simp_c = max(np.max(np.abs(A @ C ** (k - 1) - C ** k / k)) for k in (1, 2, 3))
    simp_b = max(abs(B @ C ** (k - 1) - 1 / k) for k in range(1, 6))
    print(f"C(3) residual {simp_c:.1e}, B(5) residual {simp_b:.1e}")
    zs = np.array([0.3, -0.7, 2 + 1j, -5 - 3j])
    print(f"R(z) vs (2,3) Pade, max diff {max(abs(stability_function(z) - pade_23(z)) for z in zs):.1e}")
    for z in (0.2, 0.1, 0.05):
        k = (np.exp(z) - stability_function(z)) / z ** 6
        print(f"  (e^z - R(z)) / z^6 at z={z}: {k:.4e}  (x7200 = {7200*k:.4f})")
    ys = np.logspace(-3, 5, 4000)
    print(f"max |R(iy)| over 1e-3..1e5: {max(abs(stability_function(1j * y)) for y in ys):.12f}")
    print(f"|R(-1e8)| = {abs(stability_function(-1e8)):.2e} (L-stable)")
    poles = np.sort_complex(np.roots([-1 / 60, 3 / 20, -3 / 5, 1]))
    print("poles of R:", np.round(poles, 6), " real eig of A^-1:", round(MU_REAL, 6))


def section_order():
    print("\n== Fixed-step order, Prothero-Robinson y' = lam (y - sin t) + cos t ==")
    Ns = [5, 10, 20, 40, 80]
    for lam in (-1.0, -1e3, -1e6):
        e = np.array([pr_fixed_error(lam, n) for n in Ns])
        p = np.log2(e[:-1] / e[1:])
        print(f"lam={lam:8.0e}  err " + " ".join(f"{x:.2e}" for x in e)
              + "  order " + " ".join(f"{x:.2f}" for x in p))
    # Stiff limit: error ~ K h^3 / |lam|, i.e. local h^(q+1) damped by 1/(h lam).
    k3 = [pr_fixed_error(lam, 20) * abs(lam) * 20 ** 3 for lam in (-1e5, -1e6, -1e7)]
    print("err * |lam| / h^3 at N=20 for lam = -1e5, -1e6, -1e7: "
          + " ".join(f"{x:.4f}" for x in k3))


def section_robertson():
    print("\n== Robertson kinetics to t = 1e11 vs IVPtestset reference ==")
    print(" rtol    rel err y1  rel err y2  rel err y3  |sum-1|   steps rej  nfev   nlu | scipy steps nfev  nlu  err y1")
    for tol in (1e-4, 1e-6, 1e-8, 1e-10):
        atol = tol * 1e-6
        _, ys, st = solve(rober_f, rober_jac, (0, 1e11), ROBER_Y0, rtol=tol, atol=atol)
        y = ys[-1]
        e = np.abs(y - ROBER_REF_1E11) / ROBER_REF_1E11
        s = solve_ivp(rober_f, (0, 1e11), ROBER_Y0, method="Radau", jac=rober_jac,
                      rtol=tol, atol=atol)
        es = abs(s.y[0, -1] - ROBER_REF_1E11[0]) / ROBER_REF_1E11[0]
        print(f"{tol:.0e}  {e[0]:.2e}   {e[1]:.2e}   {e[2]:.2e}   {abs(y.sum()-1):.1e}  "
              f"{st.steps:5d} {st.rejected:3d} {st.nfev:6d} {st.nlu:5d} | "
              f"{s.t.size-1:5d} {s.nfev:6d} {s.nlu:5d} {es:.2e}")
    t0 = time.time()
    r = solve_ivp(rober_f, (0, 40), ROBER_Y0, method="RK45", rtol=1e-6, atol=1e-12)
    _, _, st = solve(rober_f, rober_jac, (0, 40), ROBER_Y0, rtol=1e-6, atol=1e-12)
    print(f"to t = 40 only: RK45 {r.t.size-1} steps / {r.nfev} f-evals "
          f"({time.time()-t0:.1f} s) vs Radau IIA {st.steps} steps / {st.nfev}")


def section_thermal():
    print("\n== Five-node spacecraft thermal network, one day from 273.15 K ==")
    net = ThermalNetwork()
    T0 = np.full(5, 273.15)
    tf = 86400.0
    lam = np.sort(np.linalg.eigvals(net.jac(0, T0)).real)
    print("Jacobian eigenvalues at start (1/s):", " ".join(f"{x:.4g}" for x in lam))
    print(f"stiffness ratio {lam[0]/lam[-1]:.3g}, fast time constants "
          f"{-1/lam[0]:.3f} / {-1/lam[1]:.3f} s, slowest {-1/lam[-1]/3600:.2f} h")
    te = np.linspace(0, tf, 97)[1:]
    ref = solve_ivp(net.f, (0, tf), T0, method="Radau", jac=net.jac,
                    rtol=1e-12, atol=1e-10, t_eval=te)
    xlim = dopri5_real_limit()
    print(f"DOPRI5 real-axis stability limit h|lam| = {-xlim:.4f}")
    print(" rtol   Radau IIA: max err K  steps  rej  nfev   time |  RK45: max err K   steps  mean h|lam_max|  time")
    for tol in (1e-4, 1e-6, 1e-8):
        atol = tol * 1e-2
        t0 = time.time()
        _, ys, st = solve(net.f, net.jac, (0, tf), T0, rtol=tol, atol=atol, t_eval=te)
        tr = time.time() - t0
        t0 = time.time()
        r = solve_ivp(net.f, (0, tf), T0, method="RK45", rtol=tol, atol=atol, t_eval=te)
        te45 = time.time() - t0
        nsteps = (r.nfev - 2) // 6
        print(f"{tol:.0e}  {np.max(np.abs(ys[1:] - ref.y.T)):.2e}  {st.steps:6d} {st.rejected:4d} "
              f"{st.nfev:6d} {tr:5.2f}s |  {np.max(np.abs(r.y.T - ref.y.T)):.2e}  "
              f"{nsteps:7d}   {tf / nsteps * -lam[0]:.3f}       {te45:5.1f}s")

    # Arithmetic-node reduction removes the stiffness for an explicit solver.
    T03 = T0[[0, 1, 4]]
    r3 = solve_ivp(net.f_reduced, (0, tf), T03, method="RK45", rtol=1e-8, atol=1e-10,
                   t_eval=te)
    full = ref.y[[0, 1, 4]].T
    err3 = np.max(np.abs(r3.y.T - full), axis=0)
    bead_lag = np.max(np.abs(ref.y[2] - ref.y[1]))
    print(f"reduced 3-node model (bead, heater as arithmetic nodes), RK45 rtol 1e-8: "
          f"{(r3.nfev-2)//6} steps, max err radiator/ebox/battery "
          + " / ".join(f"{x*1e3:.2f}" for x in err3) + " mK")
    print(f"bead minus box, worst over the day: {bead_lag*1e3:.3f} mK")
    last = slice(-16, None)       # final orbit (16 samples of 900 s)
    for i, name in enumerate(net.names):
        print(f"  final orbit {name:9s} {ref.y[i, last].min():7.2f} .. {ref.y[i, last].max():7.2f} K")
    P = net.heater_power(ref.y[4, last])[0]
    print(f"  heater power over final orbit {P.min():.2f} .. {P.max():.2f} W, mean {P.mean():.2f} W")


if __name__ == "__main__":
    section_tableau()
    section_order()
    section_robertson()
    section_thermal()
