# Astron Built this AP
# Project 141 | Attitude control | Kane damper nutation decay of a spinning spacecraft
# Author: Aditya (aditya-astron)
# Date: 2027-01-01 IST
#
# Run: python3 study.py   (about 20 s)

import numpy as np

import nutation as N

D = np.degrees
R = np.radians


def probe():
    A, C, n = 380.0, 450.0, 2.0 * np.pi      # 60 rpm spin-stabilised probe
    j = 0.5
    J = np.array([A, A, C])
    print("== 1. Axisymmetric probe: A = 380, C = 450 kg m^2, 60 rpm, j = 0.5 kg m^2")
    cs, rs = N.energy_sink_opt(A, C, j, n)
    c, p = N.exact_opt(A, C, j, n)
    pe = N.nutation_eig(J, j, c, n)
    print(f"energy sink : c* = {cs:.4f} N m s, rate {rs:.6e} 1/s, tau {-1/rs:.1f} s")
    print(f"exact root  : c* = {c:.4f} N m s, rate {p.real:.6e} 1/s, tau {-1/p.real:.1f} s")
    print(f"6x6 eig     : {pe.real:.6e} {pe.imag:+.6f}i  (quadratic {p.imag:+.6f}i,"
          f" rigid mu/A = {(C - A) * n / A:.6f})")
    print("\n  c/c*     Re p exact     energy sink    Im p      tau [s]")
    for k in [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]:
        pk = N.axisym_roots(A, C, j, k * c, n)[0]
        ek = N.energy_sink_rate(A, C, j, k * c, n)
        print(f"  {k:6.2f}  {pk.real: .6e}  {ek: .6e}  {pk.imag:.5f}  {-1 / pk.real:9.0f}")
    print(f"  locked-sphere limit Im p -> mu/(A+j) = {(C - A) * n / (A + j):.5f}")

    x0 = N.initial_state(J, j, n, R(1.0))
    t, X = N.simulate(J, j, c, x0, 3000.0)
    th = N.cone_angle(X, J, j)
    H = np.linalg.norm(J[:, None] * X[:3] + j * X[3:], axis=0)
    T = np.array([N.energy(X[:, k], J, j) for k in range(X.shape[1])])
    fit = N.fit_rate(t, th, 200.0, 3000.0)
    print(f"\nnonlinear DOP853 from 1 deg: theta(3000 s) = {D(th[-1]):.4f} deg,"
          f" fitted rate {fit:.6e} (eig {p.real:.6e}, rel {fit / p.real - 1:+.1e})")
    print(f"|H| drift {np.ptp(H) / H[0]:.1e}, max dT/step {np.diff(T).max():.2e} J"
          f" (monotone), dissipated {T[0] - T[-1]:.4f} J")

    print("\n== 2. Energy-sink accuracy vs damper size (c at each exact optimum)")
    print("   j/A       exact rate     sink rate     rel err   err/(j/A)")
    for r in [1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1]:
        jj = r * A
        _, pk = N.exact_opt(A, C, jj, n)
        _, ek = N.energy_sink_opt(A, C, jj, n)
        e = ek / pk.real - 1
        print(f"  {r:7.0e}  {pk.real: .6e}  {ek: .6e}  {e:+.2e}  {e / r:+.3f}")

    print("\n== 3. Sizing: damp a 2 deg tip-off to 0.05 deg within 1 h")
    need = np.log(2.0 / 0.05) / 3600.0
    j_es = 2 * A**2 * need / (n * (C - A))
    lo, hi = 0.1 * j_es, 10 * j_es
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if -N.exact_opt(A, C, mid, n)[1].real > need:
            hi = mid
        else:
            lo = mid
    print(f"required rate {need:.4e} 1/s: j = {j_es:.4f} (energy sink) vs {hi:.4f} kg m^2 (exact)")
    print("  C/A    j needed [kg m^2]   tau at j = 0.5 [s]")
    for q in [1.02, 1.05, 1.10, 1.184, 1.30, 1.50]:
        Cq = q * A
        jq = 2 * A**2 * need / (n * (Cq - A))
        _, pq = N.exact_opt(A, Cq, 0.5, n)
        print(f"  {q:5.3f}   {jq:9.4f}          {-1 / pq.real:9.0f}")


def triaxial():
    print("\n== 4. Triaxial major-axis spinner J = (360, 400, 450), 60 rpm, j = 0.5")
    J = np.array([360.0, 400.0, 450.0])
    j, n = 0.5, 2 * np.pi
    c = j * n * J[2] / np.sqrt(J[0] * J[1])
    p = N.nutation_eig(J, j, c, n)
    x0 = N.initial_state(J, j, n, R(1.0))
    t, X = N.simulate(J, j, c, x0, 3000.0, n_out=12001)
    th = N.cone_angle(X, J, j)
    fit = N.fit_rate(t, th, 200.0, 3000.0)
    Aeq = np.sqrt(J[0] * J[1])
    es = N.energy_sink_opt(Aeq, J[2], j, n)[1]
    print(f"6x6 eig {p.real:.6e} {p.imag:+.5f}i, nonlinear fit {fit:.6e} (rel {fit / p.real - 1:+.1e}),"
          f" axisym sink with A = sqrt(A B): {es:.6e}")


def flat_spin():
    print("\n== 5. Minor-axis spinner (Explorer 1): J = (12, 10, 8), spin 3 rad/s about z, j = 0.2")
    J = np.array([12.0, 10.0, 8.0])
    j, n = 0.2, 3.0
    c = j * n * J[2] / np.sqrt(J[0] * J[1])
    pz = N.nutation_eig(J, j, c, n, axis=2)
    x0 = N.initial_state(J, j, n, R(1.0))
    t, X = N.simulate(J, j, c, x0, 6000.0, n_out=6001)
    H = J[:, None] * X[:3] + j * X[3:]
    Hn = np.linalg.norm(H, axis=0)
    T = np.array([N.energy(X[:, k], J, j) for k in range(X.shape[1])])
    thz = N.cone_angle(X, J, j, axis=2)
    thx = N.cone_angle(X, J, j, axis=0)
    gfit = N.fit_rate(t, thz, 50.0, 300.0)
    nx = Hn[0] / (J[0] + j)
    px = N.nutation_eig(J, j, c, nx, axis=0)
    dfit = N.fit_rate(t, thx, 1500.0, 2800.0)
    k90 = np.argmax(thx < R(45.0))
    print(f"growth about z: eig {pz.real:.5e} 1/s, fit 50-300 s {gfit:.5e} (rel {gfit / pz.real - 1:+.1e})")
    print(f"axis crosses 45 deg at t = {t[k90]:.0f} s; final decay about x at {nx:.4f} rad/s:"
          f" eig {px.real:.5e}, fit {dfit:.5e} (rel {dfit / px.real - 1:+.1e})")
    print(f"T: {T[0]:.6f} -> {T[-1]:.9f} J, minimum H^2/(2 (A + j)) = {Hn[0]**2 / (2 * (J[0] + j)):.9f} J,"
          f" |H| drift {np.ptp(Hn) / Hn[0]:.1e}")
    print(f"final w = {X[:3, -1].round(6)}, |W - w| = {np.linalg.norm(X[3:, -1] - X[:3, -1]):.1e}")
    print("   t [s]   angle to z   angle to x   T [J]")
    for k in range(0, 3001, 250):
        print(f"  {t[k]:6.0f}   {D(thz[k]):8.3f}     {D(thx[k]):8.4f}   {T[k]:.5f}")


if __name__ == "__main__":
    probe()
    triaxial()
    flat_spin()
