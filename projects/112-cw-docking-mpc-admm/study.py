# Astron Built this AP
# Project 112 | PID and control systems | Constrained MPC for a V-bar docking approach
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
"""
Final approach of a 500 kg chaser to a port on the +V-bar face of a target
in a 400 km circular orbit, from 250 m with a lateral offset and drift.

Requirements at the port (y = 0):
  - stay inside a 10 deg square approach pyramid (apex 2 m behind the port)
  - closing speed under the gate 0.02 + 0.002 y m/s, so <= 20 mm/s at contact
  - 2 N per axis (u_max = 4 mm/s^2)

Compares saturated LQR and MPC built on the same Q, R and DARE terminal
cost, then sweeps the horizon and runs the MPC against full nonlinear
relative motion with navigation and thruster errors.

    python3 study.py
"""
import time

import numpy as np

from mpc import (MU_EARTH, DockingMPC, cone_violation, gate_violation,
                 lqr_saturated, relative_nonlinear_rhs, rk4_step)

A_T = 6378.137e3 + 400e3
N_MEAN = np.sqrt(MU_EARTH / A_T**3)
DT = 10.0
U_MAX = 2.0 / 500.0
Q = np.diag([1, 1, 1, 100, 100, 100]) * 1e-2
R = np.eye(3) * 1e4
X0 = np.array([20.0, 250.0, -15.0, 0.05, -0.30, 0.02])
Y_REF = -1.0
T_MAX = 4000.0


def simulate(ctrl, plant="linear", mpc=None, nav=None, act=None, rng=None):
    """Run to contact (y <= 0) or T_MAX. Returns trajectory, inputs, info."""
    x = X0.copy()
    X, U = [x], []
    f = relative_nonlinear_rhs(A_T) if plant == "nonlinear" else None
    t = 0.0
    while t < T_MAX:
        xm = x if nav is None else x + nav * rng.standard_normal(6)
        u_cmd = ctrl(xm)
        u = u_cmd if act is None else act @ u_cmd
        if plant == "linear":
            x_new = mpc.Ad @ x + mpc.Bd @ u
        else:
            x_new = rk4_step(f, t, x, u, DT)
        U.append(u_cmd)
        t += DT
        if x_new[1] <= 0:
            # interpolate to the port face for contact conditions
            s = x[1] / (x[1] - x_new[1])
            X.append(x + s * (x_new - x))
            t -= (1 - s) * DT
            break
        x = x_new
        X.append(x)
    X, U = np.array(X), np.array(U)
    return X, U, t


def summary(X, U, t):
    c = X[-1]
    return dict(
        t=t, dv=np.sum(np.abs(U)) * DT,
        v_contact=-c[4], lat=np.hypot(c[0], c[2]),
        cone=cone_violation(X), gate=gate_violation(X),
        contact=X[-1][1] <= 1e-9)


class Logged:
    def __init__(self, mpc, **kw):
        self.mpc, self.kw = mpc, kw
        self.iters, self.slack, self.polished, self.kkt, self.passes = [], [], [], [], []

    def __call__(self, x):
        u = self.mpc.control(x, **self.kw)
        qp = self.mpc.qp
        self.iters.append(qp.iters)
        self.slack.append(np.max(self.mpc.last_slack))
        self.polished.append(qp.polished)
        if qp.polished:
            self.kkt.append(max(qp.kkt[0], qp.kkt[1]))
            self.passes.append(qp.polish_passes)
        return u


def fmt(name, s):
    return (f"{name:<22s} {s['t']:7.0f} {s['dv']:7.3f} {1e3 * s['v_contact']:9.1f} "
            f"{1e3 * s['lat']:8.1f} {s['cone']:8.3f} {1e3 * s['gate']:9.2f}")


HDR = (f"{'':<22s} {'t [s]':>7s} {'dv m/s':>7s} {'vc mm/s':>9s} {'lat mm':>8s} "
       f"{'cone m':>8s} {'gate mm/s':>9s}")


def main():
    print(f"Target a = {A_T / 1e3:.1f} km, n = {N_MEAN:.6e} rad/s, "
          f"period {2 * np.pi / N_MEAN / 60:.2f} min, dt = {DT:.0f} s")
    print(f"x0 = {X0.tolist()}  (m, m/s; x radial, y V-bar, z normal)\n")
    print("cone / gate columns: worst excursion outside the constraint, "
          "<= 0 means satisfied\n")

    print("1. Same weights, linear CW plant")
    print(HDR)
    m40 = DockingMPC(N_MEAN, DT, 40, Q, R, U_MAX, y_ref=Y_REF)
    print(f"   LQR gain from DARE, closed-loop |eig| max "
          f"{np.max(np.abs(np.linalg.eigvals(m40.Ad - m40.Bd @ m40.K_lqr))):.5f}")
    X, U, t = simulate(lqr_saturated(m40.K_lqr, U_MAX, m40.r), mpc=m40)
    print(fmt("LQR, saturated", summary(X, U, t)))
    lg = Logged(m40, eps_abs=1e-4, eps_rel=1e-4)
    t0 = time.time()
    X, U, t = simulate(lg, mpc=m40)
    wall = time.time() - t0
    s40 = summary(X, U, t)
    print(fmt("MPC N=40 (400 s)", s40))
    sat = np.mean(np.abs(U) > 0.999 * U_MAX)
    print(f"   MPC: {len(U)} QPs, ADMM iters mean {np.mean(lg.iters):.0f} / max "
          f"{np.max(lg.iters)}, polished {np.mean(lg.polished) * 100:.0f} % "
          f"(<= {max(lg.passes)} active-set passes), worst KKT residual "
          f"{max(lg.kkt):.1e}, max slack {max(lg.slack):.1e} m, "
          f"{wall / len(U) * 1e3:.0f} ms/step, inputs saturated {sat * 100:.0f} % of samples")

    # cold vs warm start and ADMM alone vs polished on the initial QP
    m40.qp.x[:] = 0; m40.qp.z[:] = 0; m40.qp.y[:] = 0
    m40.solve(X0, eps_abs=1e-4, eps_rel=1e-4, warm=False, polish=False)
    it_cold = m40.qp.iters
    z_admm = m40.last_z
    m40.solve(X0, eps_abs=1e-4, eps_rel=1e-4, warm=True, polish=True)
    z_pol = m40.last_z
    q, l, u = m40.qp_data(X0 - m40.r)
    J = lambda z: 0.5 * z @ m40.Pqp @ z + q @ z
    viol = lambda z: np.max(np.maximum(l - m40.Aqp @ z, m40.Aqp @ z - u))
    print(f"   initial QP ({m40.Pqp.shape[0]} vars, {m40.Aqp.shape[0]} rows): cold "
          f"{it_cold} iters to 1e-4; ADMM iterate violates rows by {viol(z_admm):.1e} "
          f"with cost {(J(z_admm) - J(z_pol)) / abs(J(z_pol)):+.1e} rel. to the "
          f"polished optimum (violation {max(viol(z_pol), 0):.1e})")

    print("\n2. Horizon length (linear plant)")
    print(HDR + f" {'slack m':>9s} {'iters':>6s}")
    for N in (8, 15, 25, 40):
        mp = DockingMPC(N_MEAN, DT, N, Q, R, U_MAX, y_ref=Y_REF)
        lg = Logged(mp, eps_abs=1e-4, eps_rel=1e-4)
        X, U, t = simulate(lg, mpc=mp)
        s = summary(X, U, t)
        print(fmt(f"MPC N={N} ({N * DT:.0f} s)", s)
              + f" {max(lg.slack):9.1e} {np.mean(lg.iters):6.0f}")

    print("\n3. Nonlinear relative motion, nav noise 0.05 m / 0.5 mm/s (1 sigma),")
    print("   thrust scale error 3 %, 1 deg misalignment, 8 runs per controller")
    rng = np.random.default_rng(112)
    nav = np.array([0.05, 0.05, 0.05, 5e-4, 5e-4, 5e-4])
    rows = {}
    for label, tighten in (("MPC N=20", 0.0), ("MPC N=20, tightened", 1.0)):
        # tightened: aim the cone 1 deg inside and the gate 2 mm/s lower
        mp = DockingMPC(N_MEAN, DT, 20, Q, R, U_MAX, y_ref=Y_REF,
                        theta_deg=10.0 - tighten, v0=0.02 - 0.002 * tighten)
        res = []
        for k in range(8):
            ax = rng.standard_normal(3); ax /= np.linalg.norm(ax)
            ang = np.radians(1.0)
            Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            Rm = np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx
            act = (1 + 0.03 * rng.standard_normal()) * Rm
            mp.qp.x[:] = 0; mp.qp.z[:] = 0; mp.qp.y[:] = 0
            lg = Logged(mp, eps_abs=1e-4, eps_rel=1e-4)
            X, U, t = simulate(lg, plant="nonlinear", mpc=mp, nav=nav, act=act,
                               rng=np.random.default_rng(1000 + k))
            s = summary(X, U, t)
            s["slack"] = max(lg.slack)
            res.append(s)
        rows[label] = res
    print(f"{'':<22s} {'cone m':>14s} {'gate mm/s':>14s} {'vc mm/s':>14s} "
          f"{'lat mm':>12s} {'dv m/s':>12s} {'contact':>7s}")
    for label, res in rows.items():
        g = lambda k: np.array([r[k] for r in res])
        print(f"{label:<22s} {g('cone').min():6.3f}..{g('cone').max():6.3f} "
              f"{1e3 * g('gate').min():6.2f}..{1e3 * g('gate').max():6.2f} "
              f"{1e3 * g('v_contact').min():6.1f}..{1e3 * g('v_contact').max():6.1f} "
              f"{1e3 * g('lat').min():5.1f}..{1e3 * g('lat').max():5.1f} "
              f"{g('dv').min():5.3f}..{g('dv').max():5.3f} {int(g('contact').sum()):>5d}/8")


if __name__ == "__main__":
    main()
