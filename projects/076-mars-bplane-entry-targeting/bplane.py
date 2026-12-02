# Astron Built this AP
# Project 076 | Navigation / Orbital mechanics | Mars approach B-plane targeting for an entry corridor
# Author: Aditya (aditya-astron)
# Date: 2026-12-02 IST
"""
Hyperbolic approach geometry and the B-plane.

Frame: Mars-centred, Mars mean equator (z = spin axis). Units km, s.

The incoming asymptote direction S and a reference pole k define
    T = S x k / |S x k|   (lies in the equator)
    R = S x T
and the aim point B is where the incoming asymptote pierces the plane
normal to S. For a state (r, v) on the osculating hyperbola,
    h = r x v = v_inf B x S  ->  B_hat = S x h_hat,  |B| = h / v_inf
    S = e_hat / e + sqrt(e^2 - 1) / e * (h_hat x e_hat)
    |B| = (mu / v_inf^2) sqrt(e^2 - 1)
"""
import numpy as np

MU = 42828.37          # km^3/s^2, Mars GM
R_EQ = 3396.19         # km, equatorial radius
J2 = 1.96045e-3
MU_SUN = 1.32712440018e11
D_SUN = 2.2794e8       # km, mean Mars-Sun distance
N_MARS = 2 * np.pi / (686.98 * 86400.0)   # rad/s, heliocentric mean motion
OBLIQUITY = np.radians(25.19)

K_POLE = np.array([0.0, 0.0, 1.0])


def unit(x):
    return x / np.linalg.norm(x)


def bplane_frame(s_hat, k=K_POLE):
    s_hat = unit(s_hat)
    t_hat = unit(np.cross(s_hat, k))
    r_hat = np.cross(s_hat, t_hat)
    return s_hat, t_hat, r_hat


def vinf_vector(v_inf, ra, dec):
    """Approach velocity at infinity from right ascension / declination of S."""
    return v_inf * np.array([np.cos(dec) * np.cos(ra),
                             np.cos(dec) * np.sin(ra),
                             np.sin(dec)])


def conic_elements(r, v, mu=MU):
    rn = np.linalg.norm(r)
    h = np.cross(r, v)
    e_vec = np.cross(v, h) / mu - r / rn
    energy = v @ v / 2 - mu / rn
    return h, e_vec, energy


def state_to_bplane(r, v, mu=MU):
    """Osculating B-plane: returns dict with B.T, B.R, v_inf vector, S, T, R."""
    h, e_vec, energy = conic_elements(r, v, mu)
    if energy <= 0:
        raise ValueError("state is not hyperbolic")
    e = np.linalg.norm(e_vec)
    e_hat, h_hat = e_vec / e, unit(h)
    p_hat = np.cross(h_hat, e_hat)
    v_inf = np.sqrt(2 * energy)
    s_hat = e_hat / e + np.sqrt(e * e - 1) / e * p_hat
    s_hat, t_hat, r_hat = bplane_frame(s_hat)
    b_vec = np.linalg.norm(h) / v_inf * np.cross(s_hat, h_hat)
    s_out = -e_hat / e + np.sqrt(e * e - 1) / e * p_hat
    return {"BT": b_vec @ t_hat, "BR": b_vec @ r_hat, "B": b_vec,
            "vinf": v_inf * s_hat, "vinf_out": v_inf * s_out,
            "S": s_hat, "T": t_hat, "R": r_hat, "e": e}


def time_from_periapsis(r, e, a):
    """Magnitude of time from periapsis on a hyperbola, a = mu / v_inf^2 > 0."""
    F = np.arccosh((r / a + 1) / e)
    return np.sqrt(a ** 3 / MU) * (e * np.sinh(F) - F)


def bplane_to_state(vinf_vec, bt, br, r_start, mu=MU):
    """State on the incoming leg at radius r_start for aim point (B.T, B.R).

    Periapsis lies on the B side of the planet: e_hat = S/e + sqrt(1-1/e^2) B_hat.
    """
    v_inf = np.linalg.norm(vinf_vec)
    s_hat, t_hat, r_hat = bplane_frame(vinf_vec)
    b_vec = bt * t_hat + br * r_hat
    b = np.linalg.norm(b_vec)
    b_hat = b_vec / b
    h_hat = np.cross(b_hat, s_hat)
    h = b * v_inf
    e = np.sqrt(1 + (b * v_inf ** 2 / mu) ** 2)
    e_hat = s_hat / e + np.sqrt(1 - 1 / e ** 2) * b_hat
    p_hat = np.cross(h_hat, e_hat)
    p = h * h / mu
    nu = -np.arccos((p / r_start - 1) / e)
    r = r_start * (np.cos(nu) * e_hat + np.sin(nu) * p_hat)
    v = mu / h * (-np.sin(nu) * e_hat + (e + np.cos(nu)) * p_hat)
    return r, v


# ------------------------------------------------------- entry closed forms

def entry_speed(v_inf, r_ei, mu=MU):
    return np.sqrt(v_inf ** 2 + 2 * mu / r_ei)


def b_for_entry_angle(v_inf, r_ei, gamma, mu=MU):
    """|B| that puts the conic through radius r_ei at flight-path angle gamma.

    Angular momentum is h = |B| v_inf = r_ei v_ei cos(gamma), energy fixes v_ei.
    """
    return r_ei * entry_speed(v_inf, r_ei, mu) * np.cos(gamma) / v_inf


def entry_angle_for_b(v_inf, r_ei, b, mu=MU):
    """Inverse of the above; negative (descending). NaN if the conic misses r_ei."""
    c = b * v_inf / (r_ei * entry_speed(v_inf, r_ei, mu))
    return -np.arccos(np.where(np.abs(c) <= 1, c, np.nan))


def dgamma_db(v_inf, r_ei, gamma, mu=MU):
    """d gamma / d|B| = -v_inf / (r_ei v_ei sin gamma)  (rad/km)."""
    return -v_inf / (r_ei * entry_speed(v_inf, r_ei, mu) * np.sin(gamma))


def periapsis_radius(v_inf, b, mu=MU):
    a = mu / v_inf ** 2
    return -a + np.sqrt(a * a + b * b)


def theta_for_inclination(s_hat, inc, branch=+1):
    """B-plane clock angle theta (from T toward R) giving inclination inc.

    h is along B x S, so h_hat = sin(theta) T - cos(theta) R; with z.T = 0 and
    z.R = -cos(dec):
        cos i = cos(theta) cos(dec)
    Only reachable for |dec| <= i <= 180 - |dec|.
    """
    dec = np.arcsin(unit(s_hat)[2])
    c = np.cos(inc) / np.cos(dec)
    if abs(c) > 1:
        raise ValueError("inclination not reachable from this asymptote")
    return branch * np.arccos(c)


# ------------------------------------------------------------ force model

def sun_position(t, lon0):
    """Sun as seen from Mars in the Mars equatorial frame (circular, inclined)."""
    lam = lon0 + N_MARS * t
    return D_SUN * np.array([np.cos(lam),
                             np.sin(lam) * np.cos(OBLIQUITY),
                             np.sin(lam) * np.sin(OBLIQUITY)])


def accel(t, r, j2=True, sun_lon0=None):
    rn = np.linalg.norm(r)
    a = -MU * r / rn ** 3
    if j2:
        x, y, z = r
        k = 1.5 * J2 * MU * R_EQ ** 2 / rn ** 5
        zz = 5 * z * z / (rn * rn)
        a = a + k * np.array([x * (zz - 1), y * (zz - 1), z * (zz - 3)])
    if sun_lon0 is not None:
        rs = sun_position(t, sun_lon0)
        d = rs - r
        a = a + MU_SUN * (d / np.linalg.norm(d) ** 3 - rs / np.linalg.norm(rs) ** 3)
    return a
