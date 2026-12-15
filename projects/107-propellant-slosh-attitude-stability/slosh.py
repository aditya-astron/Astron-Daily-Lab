# Astron Built this AP
# Project 107 | Attitude control | Propellant slosh vs attitude control: pendulum model, stability map, damping and notch design
# Author: Aditya (aditya-astron)
# Date: 2026-12-15 IST
"""
Planar (pitch-plane) model of a thrusting upper stage with one sloshing
propellant mode, plus the attitude loop that has to live with it.

Tank model (upright cylinder radius R, liquid depth h, linear potential flow,
first antisymmetric mode family; Abramson NASA SP-106, Dodge SwRI 2000):

    xi_n      n-th zero of J1'(x)                (1.8412, 5.3314, 8.5363, ...)
    w_n^2   = (g xi_n / R) tanh(xi_n h / R)       slosh frequency under accel g
    m_n / m = 2 tanh(xi_n h/R) / (xi_n (xi_n^2 - 1) h/R)
    L_n     = R / (xi_n tanh(xi_n h/R))           pendulum length, g/L_n = w_n^2

Vehicle: rigid body (mass M, inertia I about its own CG, includes the dry
stage and the non-sloshing liquid) plus a point mass m on a massless rod of
length L hinged at a body point b ahead of the rigid CG. The engine is
gimballed at a body point le behind the rigid CG; thrust F points along
e(theta + delta), so steering creates both a pitching moment and a lateral
force that reaches the slosh mass directly (actuator and sensor are not
collocated, which is what lets the loop pump energy into the liquid).
c is a viscous hinge damper that stands in for baffle/wall damping.

Generalised coordinates q = (X, Y, theta, phi): rigid CG position, pitch,
pendulum angle relative to the body (phi = 0 hangs straight aft).

    p = r + b e(theta) - L e(theta + phi),   e(a) = (cos a, sin a)

Equations of motion are assembled as M(q) qdd + h(q, qd) = Q with
M = diag(M, M, I, 0) + m Jp^T Jp and h = m Jp^T a_v, where Jp = dp/dq and
a_v = -b thd^2 e(theta) + L (thd + phd)^2 e(theta + phi) is the velocity-
product part of the pendulum acceleration. The thrust enters through the
gimbal Jacobian: Q = Jg^T F e(theta + delta), Q_theta = -le F sin(delta). This is Lagrange's equation for a
rigid body plus a particle; test_slosh.py checks it against a symbolic
Lagrangian.
"""
import numpy as np
from scipy.special import jnp_zeros
from scipy.integrate import solve_ivp

G0 = 9.80665


# ---------------------------------------------------------------- tank model
def slosh_modes(R, h, nmodes=3):
    """Return xi, slosh mass fraction m_n/m, pendulum length L_n (per unit
    of effective gravity the frequency is sqrt(g/L_n))."""
    xi = jnp_zeros(1, nmodes)
    t = np.tanh(xi * h / R)
    frac = 2.0 * t / (xi * (xi**2 - 1.0) * h / R)
    L = R / (xi * t)
    return xi, frac, L


# ----------------------------------------------------------- vehicle params
class Vehicle:
    """Rigid body + one slosh pendulum.

    Built from the slosh-mass station xm measured from the total vehicle CG
    (positive toward the nose, i.e. the thrust direction). The hinge sits L
    ahead of the mass because the effective gravity of the burn points aft.
    """

    def __init__(self, M, I, m, L, xm, xe, F, c=0.0):
        self.M, self.I, self.m, self.L, self.F, self.c = M, I, m, L, F, c
        self.xm, self.xe = xm, xe          # slosh mass and gimbal stations
        # rigid CG placed so the total CG is at the origin with phi = 0
        self.xr = -m * xm / M
        self.b = xm + L - self.xr          # hinge ahead of rigid CG
        self.le = self.xr - xe             # gimbal behind rigid CG
        self.a = F / (M + m)               # steady axial acceleration
        self.Itot = I + M * self.xr**2 + m * xm**2

    @property
    def w_slosh(self):
        return np.sqrt(self.a / self.L)

    def damper_for_zeta(self, zeta):
        """Hinge damper giving modal damping ratio zeta on a fixed tank."""
        return 2.0 * zeta * self.m * self.L**2 * self.w_slosh


# --------------------------------------------------------- nonlinear model
def eom(veh, q, qd, delta):
    """Return qdd for state (q, qd) and gimbal angle delta."""
    M, I, m, L, b, F, c = veh.M, veh.I, veh.m, veh.L, veh.b, veh.F, veh.c
    th, ph = q[2], q[3]
    thd, phd = qd[2], qd[3]
    ps = th + ph
    n_th = np.array([-np.sin(th), np.cos(th)])
    n_ps = np.array([-np.sin(ps), np.cos(ps)])
    e_th = np.array([np.cos(th), np.sin(th)])
    e_ps = np.array([np.cos(ps), np.sin(ps)])
    Jp = np.column_stack(([1.0, 0.0], [0.0, 1.0], b * n_th - L * n_ps, -L * n_ps))
    Mm = np.diag([M, M, I, 0.0]) + m * Jp.T @ Jp
    av = -b * thd**2 * e_th + L * (thd + phd) ** 2 * e_ps
    h = m * Jp.T @ av
    Q = np.array([F * np.cos(th + delta), F * np.sin(th + delta),
                  -veh.le * F * np.sin(delta), -c * phd])
    return np.linalg.solve(Mm, Q - h)


def invariants(veh, q, qd):
    """Kinetic energy, linear momentum, angular momentum about the origin."""
    M, I, m, L, b = veh.M, veh.I, veh.m, veh.L, veh.b
    th, ph = q[2], q[3]
    ps = th + ph
    r = q[:2]
    rd = qd[:2]
    p = r + b * np.array([np.cos(th), np.sin(th)]) - L * np.array([np.cos(ps), np.sin(ps)])
    pd = (rd + b * qd[2] * np.array([-np.sin(th), np.cos(th)])
          - L * (qd[2] + qd[3]) * np.array([-np.sin(ps), np.cos(ps)]))
    T = 0.5 * M * rd @ rd + 0.5 * I * qd[2] ** 2 + 0.5 * m * pd @ pd
    P = M * rd + m * pd
    cross = lambda a, v: a[0] * v[1] - a[1] * v[0]
    H = M * cross(r, rd) + I * qd[2] + m * cross(p, pd)
    return T, P, H


# ---------------------------------------------------------- linear model
def lateral_matrices(veh):
    """Mass, damping, stiffness and input matrices of the lateral motion
    (Y, theta, phi) linearised about the steady burn (Xdd = a).

        Mq qdd + Cq qd + Kq q = Bu delta

    The theta/phi stiffness comes from M_theta,X * a (the burn acceleration
    acting through the pendulum geometry); the F*theta term on Y is the
    follower thrust turning with the body. A gimbal angle gives lateral force
    F delta and moment -le F delta.
    """
    M, I, m, L, b, F, c, a = veh.M, veh.I, veh.m, veh.L, veh.b, veh.F, veh.c, veh.a
    d = b - L
    Mq = np.array([[M + m, m * d, -m * L],
                   [m * d, I + m * d**2, m * L * (L - b)],
                   [-m * L, m * L * (L - b), m * L**2]])
    Kq = np.array([[0.0, -F, 0.0],
                   [0.0, m * a * (L - b), m * a * L],
                   [0.0, m * a * L, m * a * L]])
    Cq = np.zeros((3, 3))
    Cq[2, 2] = c
    Bu = np.array([F, -veh.le * F, 0.0])
    return Mq, Cq, Kq, Bu


def plant_ss(veh):
    """State x = (theta, phi, thetad, phid). Y and its rate are cyclic (no
    force depends on them), so they are integrated as outputs and dropped
    here; keeping vY would only add a pole at exactly zero.
    Outputs theta and thetad (attitude and rate sensors)."""
    Mq, Cq, Kq, Bu = lateral_matrices(veh)
    Mi = np.linalg.inv(Mq)
    # full second-order state (Y, th, ph, Yd, thd, phd) then drop Y
    A6 = np.block([[np.zeros((3, 3)), np.eye(3)], [-Mi @ Kq, -Mi @ Cq]])
    B6 = np.concatenate([np.zeros(3), Mi @ Bu])
    keep = [1, 2, 4, 5]
    A = A6[np.ix_(keep, keep)]
    B = B6[keep]
    Cth = np.array([1, 0, 0, 0], float)
    Cthd = np.array([0, 0, 1, 0], float)
    return A, B, Cth, Cthd


# ------------------------------------------------------------- controller
class Controller:
    """PD attitude law delta_c = Kp theta + Kd thetad (a positive gimbal angle
    gives a nose-down moment -le F delta), passed through an
    optional notch and a first-order gimbal actuator lag 1/(tau s + 1).

    Gains from a rigid-body design about the total CG, moment arm
    lg = -xe: Kp = Itot wc^2/(F lg), Kd = 2 zc Itot wc/(F lg).
    Notch N(s) = (s^2 + 2 zz wn s + wn^2)/(s^2 + 2 zp wn s + wn^2).
    """

    def __init__(self, veh, wc, zc=0.7, tau=0.05, notch=None):
        g = veh.F * (-veh.xe)
        self.Kp = veh.Itot * wc**2 / g
        self.Kd = 2.0 * zc * veh.Itot * wc / g
        self.tau = tau
        self.notch = notch  # (wn, zz, zp) or None

    def ss(self):
        """Controller state-space from (theta, thetad) to gimbal angle."""
        # actuator lag: x_a' = (-x_a + v)/tau, u = x_a
        if self.notch is None:
            Ac = np.array([[-1.0 / self.tau]])
            Bc = np.array([[self.Kp / self.tau, self.Kd / self.tau]])
            Cc = np.array([[1.0]])
            return Ac, Bc, Cc
        wn, zz, zp = self.notch
        # notch in controllable form, input v0 = Kp th + Kd thd
        An = np.array([[0.0, 1.0], [-wn**2, -2 * zp * wn]])
        Bn = np.array([0.0, 1.0])
        Cn = np.array([0.0, 2 * (zz - zp) * wn])   # numerator minus denominator
        Dn = 1.0
        Kv = np.array([self.Kp, self.Kd])
        # states (xn1, xn2, xa); notch output v = Cn xn + Dn v0
        Ac = np.zeros((3, 3))
        Ac[:2, :2] = An
        Ac[2, :2] = Cn / self.tau
        Ac[2, 2] = -1.0 / self.tau
        Bc = np.zeros((3, 2))
        Bc[:2, :] = np.outer(Bn, Kv)
        Bc[2, :] = Dn * Kv / self.tau
        Cc = np.array([[0.0, 0.0, 1.0]])
        return Ac, Bc, Cc


def closed_loop(veh, ctl):
    A, B, Cth, Cthd = plant_ss(veh)
    Ac, Bc, Cc = ctl.ss()
    Cy = np.vstack([Cth, Cthd])
    n, k = A.shape[0], Ac.shape[0]
    Acl = np.zeros((n + k, n + k))
    Acl[:n, :n] = A
    Acl[:n, n:] = np.outer(B, Cc[0])
    Acl[n:, :n] = Bc @ Cy
    Acl[n:, n:] = Ac
    return Acl


def slosh_root(veh, ctl):
    """Closed-loop eigenvalue that belongs to the slosh mode: the one whose
    eigenvector has the largest share of phi relative to theta."""
    Acl = closed_loop(veh, ctl)
    lam, V = np.linalg.eig(Acl)
    best, score = None, -1.0
    for i in range(len(lam)):
        if lam[i].imag <= 1e-9:
            continue
        v = V[:, i]
        s = abs(v[1]) / (abs(v[0]) + abs(v[1]) + 1e-300)
        if s > score:
            best, score = lam[i], s
    return best, lam


def damping_ratio(lam):
    return -lam.real / abs(lam)


def required_zeta(veh_factory, ctl_factory, zmax=0.2):
    """Smallest liquid damping ratio giving an asymptotically stable loop
    (bisection on the max real part of all closed-loop poles)."""
    def margin(z):
        v = veh_factory(z)
        return np.max(np.linalg.eigvals(closed_loop(v, ctl_factory(v))).real)
    if margin(0.0) < 0:
        return 0.0
    if margin(zmax) >= 0:
        return np.inf
    lo, hi = 0.0, zmax
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if margin(mid) < 0:
            hi = mid
        else:
            lo = mid
    return hi


# ------------------------------------------------- nonlinear closed loop
def simulate(veh, ctl, phi0, t_end, max_step=0.01):
    """Nonlinear planar sim with the same controller (no notch)."""
    assert ctl.notch is None

    def rhs(t, x):
        q, qd, ua = x[:4], x[4:8], x[8]
        qdd = eom(veh, q, qd, ua)
        v = ctl.Kp * q[2] + ctl.Kd * qd[2]
        return np.concatenate([qd, qdd, [(v - ua) / ctl.tau]])

    x0 = np.zeros(9)
    x0[3] = phi0
    return solve_ivp(rhs, (0, t_end), x0, method="DOP853", rtol=1e-10,
                     atol=1e-12, max_step=max_step, dense_output=True)


def envelope_rate(t, y):
    """Least-squares slope of log|peaks| of an oscillatory signal."""
    i = np.where((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:]))[0] + 1
    j = np.where((y[1:-1] < y[:-2]) & (y[1:-1] < y[2:]))[0] + 1
    k = np.sort(np.concatenate([i, j]))
    return np.polyfit(t[k], np.log(np.abs(y[k])), 1)[0]
