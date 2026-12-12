# Astron Built this AP
# Project 099 | Attitude control | Magnetic momentum unloading of reaction wheels in LEO
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""
Reaction-wheel momentum unloading with magnetorquers and the cross-product law

    m = k (h x B),   tau = m x B = -k (|B|^2 I - B B^T) h = -k S(t) h

for an inertially pointed spacecraft, where h is the stored wheel momentum
(equal to the total momentum while attitude is held) expressed in the
inertial frame. The torque is always perpendicular to B, so at any instant
one direction cannot be unloaded; unloading only works because B turns as
the spacecraft goes round the orbit.

Field model: centred dipole B = Bs [3 (m.r) r - m], Bs = B0 (Re/r)^3, with
m the unit dipole axis (south-pointing, so B points north at the equator).
For the aligned dipole on a circular orbit of inclination i, argument of
latitude u, with orbit-plane unit vectors p (node) and q:

    B/Bs = -3 sin i sin u r + z

Averaging over u (<sin u r> = q/2, <sin^2 u r r^T> = (p p^T + 3 q q^T)/8):

    <B B^T>/Bs^2 = z z^T + (9/8) sin^2 i (p p^T + 3 q q^T)
                   - (3/2) sin i (q z^T + z q^T)
    <|B|^2>/Bs^2 = 1 + (3/2) sin^2 i

so the averaged closed loop is dh/dt = -k Abar h + tau_d with
Abar = <|B|^2> I - <B B^T>. In u as the independent variable the loop is
dh/du = -eps S(u)/Bs^2 h + tau_d/n with eps = k Bs^2 / n, the averaging
parameter. Floquet theory on the exact periodic system gives the true decay
rates and the periodic steady state under a constant disturbance.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

MU_E = 3.986004418e14      # m^3/s^2
R_E = 6371.2e3             # m, IGRF reference radius
B0 = 3.0e-5                # T, dipole equatorial field at R_E (approx. IGRF-13 g10)
W_E = 7.2921159e-5         # rad/s


def orbit_axes(inc, raan):
    """Node vector p, in-plane 90 deg ahead q, orbit normal w."""
    ci, si, cO, sO = np.cos(inc), np.sin(inc), np.cos(raan), np.sin(raan)
    p = np.array([cO, sO, 0.0])
    q = np.array([-ci * sO, ci * cO, si])
    return p, q, np.cross(p, q)


def dipole_field(rhat, mhat):
    """Field of a unit dipole axis mhat at unit position rhat, in units of Bs."""
    return 3.0 * np.dot(mhat, rhat) * rhat - mhat


def S_of(B):
    return np.dot(B, B) * np.eye(3) - np.outer(B, B)


def avg_matrix_closed(inc, raan=0.0):
    """Abar/Bs^2 for the aligned dipole, closed form."""
    p, q, _ = orbit_axes(inc, raan)
    z = np.array([0.0, 0.0, 1.0])
    s = np.sin(inc)
    M = (np.outer(z, z) + 9.0 / 8.0 * s * s * (np.outer(p, p) + 3.0 * np.outer(q, q))
         - 1.5 * s * (np.outer(q, z) + np.outer(z, q)))
    return (1.0 + 1.5 * s * s) * np.eye(3) - M


def field_aligned(u, inc, raan=0.0):
    p, q, _ = orbit_axes(inc, raan)
    r = np.cos(u) * p + np.sin(u) * q
    return dipole_field(r, np.array([0.0, 0.0, -1.0]))


def avg_matrix_quad(inc, raan=0.0, n=4096):
    """Same average by the trapezoid rule, exact for these trig polynomials."""
    u = 2 * np.pi * np.arange(n) / n
    return sum(S_of(field_aligned(x, inc, raan)) for x in u) / n


# ---------------------------------------------------------------- Floquet

def monodromy(eps, inc, raan=0.0, steps=None):
    """State transition of dh/du = -eps S(u) h over one orbit (u in rad).

    Product of matrix exponentials at Gauss-Legendre 2-point midpoints
    (4th-order Magnus truncation), which is exact as steps -> inf and
    converges at order 4."""
    if steps is None:
        steps = int(max(720, 120 * eps))
    h = 2 * np.pi / steps
    c = np.sqrt(3) / 6
    Phi = np.eye(3)
    for j in range(steps):
        u0 = j * h
        A1 = -eps * S_of(field_aligned(u0 + (0.5 - c) * h, inc, raan))
        A2 = -eps * S_of(field_aligned(u0 + (0.5 + c) * h, inc, raan))
        Om = 0.5 * h * (A1 + A2) + (np.sqrt(3) / 12) * h * h * (A2 @ A1 - A1 @ A2)
        Phi = expm(Om) @ Phi
    return Phi


def floquet_rates(eps, inc, raan=0.0, steps=None):
    """Decay rates per radian of orbit, slowest first: -ln|mu| / 2 pi."""
    mu = np.linalg.eigvals(monodromy(eps, inc, raan, steps))
    return np.sort(-np.log(np.maximum(np.abs(mu), 1e-300)) / (2 * np.pi))


def periodic_steady_state(eps, inc, tau, raan=0.0, n_out=721, rtol=1e-11):
    """Exact periodic solution of dh/du = -eps S(u) h + tau(u), with tau a
    constant 3-vector or a 2 pi-periodic callable, in the same scaled units.
    Returns the u grid and h(u) over one orbit."""
    tau_f = tau if callable(tau) else (lambda u, c=np.asarray(tau, float): c)

    def rhs(u, y):
        X = y[:9].reshape(3, 3)
        x = y[9:]
        A = -eps * S_of(field_aligned(u, inc, raan))
        return np.concatenate(((A @ X).ravel(), A @ x + tau_f(u)))
    y0 = np.concatenate((np.eye(3).ravel(), np.zeros(3)))
    sol = solve_ivp(rhs, (0, 2 * np.pi), y0, rtol=rtol, atol=1e-14, method="DOP853")
    Phi = sol.y[:9, -1].reshape(3, 3)
    forced = sol.y[9:, -1]
    h0 = np.linalg.solve(np.eye(3) - Phi, forced)
    u = np.linspace(0, 2 * np.pi, n_out)
    sol2 = solve_ivp(lambda uu, x: -eps * S_of(field_aligned(uu, inc, raan)) @ x + tau_f(uu),
                     (0, 2 * np.pi), h0, t_eval=u, rtol=rtol, atol=1e-14, method="DOP853")
    return u, sol2.y


def high_gain_coefficient(inc, raan=0.0, n=4096):
    """G = < |d bhat/du|^2 / |B/Bs|^2 >. For eps >> 1 the stored momentum
    is pinned along B and leaks out only as B turns: writing h = c bhat + d
    with d perpendicular to B, the fast part settles at d = -c bhat'/(eps|B|^2)
    and projecting dh/du onto bhat gives c' = -c |bhat'|^2 / (eps |B|^2).
    The slowest rate per radian therefore tends to G/eps. The derivative of
    bhat is taken analytically: bhat' = (B' - bhat (bhat.B'))/|B|."""
    p, q, _ = orbit_axes(inc, raan)
    mhat = np.array([0.0, 0.0, -1.0])
    acc = 0.0
    for u in 2 * np.pi * np.arange(n) / n:
        r = np.cos(u) * p + np.sin(u) * q
        dr = -np.sin(u) * p + np.cos(u) * q
        B = dipole_field(r, mhat)
        dB = 3.0 * (np.dot(mhat, dr) * r + np.dot(mhat, r) * dr)
        nb = np.linalg.norm(B)
        b = B / nb
        db = (dB - b * np.dot(b, dB)) / nb
        acc += np.dot(db, db) / (nb * nb)
    return acc / n


def orbit_mean(u, y):
    """Trapezoid mean over one closed period."""
    return np.trapezoid(y, u, axis=-1) / (u[-1] - u[0])


# ---------------------------------------------------------- full simulation

def tilted_dipole_axis(t, tilt_deg=9.4, lon0_deg=-72.6, gmst0=0.0):
    """Unit dipole axis (south-pointing) in ECI. The north geomagnetic pole
    sits at colatitude tilt, east longitude lon0; the axis turns with Earth."""
    th = np.radians(tilt_deg)
    lam = np.radians(lon0_deg) + gmst0 + W_E * t
    north = np.array([np.sin(th) * np.cos(lam), np.sin(th) * np.sin(lam), np.cos(th)])
    return -north


class Spacecraft:
    def __init__(self, alt, inc, raan, J, tau_solar, k, m_max):
        self.a = R_E + alt
        self.n = np.sqrt(MU_E / self.a ** 3)
        self.Bs = B0 * (R_E / self.a) ** 3
        self.p, self.q, _ = orbit_axes(inc, raan)
        self.J = np.asarray(J, float)
        self.tau_solar = np.asarray(tau_solar, float)
        self.k = k
        self.m_max = m_max

    def rhat(self, t):
        u = self.n * t
        return np.cos(u) * self.p + np.sin(u) * self.q

    def field(self, t, tilted=True):
        mhat = tilted_dipole_axis(t) if tilted else np.array([0.0, 0.0, -1.0])
        return self.Bs * dipole_field(self.rhat(t), mhat)

    def tau_gg(self, t):
        """Gravity-gradient torque on an inertially fixed body, body = ECI axes."""
        r = self.rhat(t)
        return 3 * self.n ** 2 * np.cross(r, self.J @ r)

    def dipole(self, h, B):
        """Cross-product law with per-axis saturation handled by scaling the
        whole vector, which keeps the torque direction (perpendicular to B)."""
        m = self.k * np.cross(h, B)
        peak = np.max(np.abs(m))
        if peak > self.m_max:
            m *= self.m_max / peak
        return m

    def rhs(self, t, h, tilted=True, control=True):
        B = self.field(t, tilted)
        tau = self.tau_gg(t) + self.tau_solar
        if control:
            tau = tau + np.cross(self.dipole(h, B), B)
        return tau

    def simulate(self, h0, t_end, n_out=4001, tilted=True, control=True):
        t = np.linspace(0, t_end, n_out)
        sol = solve_ivp(lambda tt, y: self.rhs(tt, y, tilted, control), (0, t_end), h0,
                        t_eval=t, rtol=1e-9, atol=1e-12, method="DOP853", max_step=20.0)
        m = np.array([self.dipole(sol.y[:, j], self.field(tt, tilted)) for j, tt in enumerate(t)])
        return t, sol.y, m
