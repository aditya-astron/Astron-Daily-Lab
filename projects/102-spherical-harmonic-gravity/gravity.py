# Astron Built this AP
# Project 102 | Orbital mechanics / Numerical methods | Spherical harmonic gravity: pole-safe normalized Cunningham recursion and omission error
# Author: Aditya (aditya-astron)
# Date: 2026-12-13 IST
"""
Geopotential acceleration from fully normalized spherical harmonic
coefficients, evaluated two ways.

    U(r, phi, lam) = GM/r * sum_n (R/r)^n sum_m Pbar_nm(sin phi)
                     * (Cbar_nm cos m lam + Sbar_nm sin m lam)

1. Spherical (classic). Column recursion for Pbar_nm (Holmes and
   Featherstone 2002, without the 1e-280 scaling, which only matters past
   degree ~1900):

       Pbar_mm = u * c_m * Pbar_{m-1,m-1},  c_1 = sqrt(3), c_m = sqrt((2m+1)/2m)
       Pbar_nm = a_nm t Pbar_{n-1,m} - b_nm Pbar_{n-2,m}
       a_nm = sqrt((2n-1)(2n+1) / ((n-m)(n+m)))
       b_nm = sqrt((2n+1)(n+m-1)(n-m-1) / ((2n-3)(n+m)(n-m)))

   with t = sin phi, u = cos phi. The gradient is taken in (r, phi, lam)
   and rotated to Cartesian. The east component carries 1/cos phi, so the
   method breaks down at the poles.

2. Cunningham (Montenbruck and Gill, sec. 3.2) on normalized harmonics.
   With V_nm = (R/r)^(n+1) P_nm cos m lam and W_nm the sine twin, both are
   polynomials in x, y, z / r^2 and obey recursions with no angles at all.
   Defining Vbar = N_nm V_nm (so Cbar Vbar = C V), the unnormalized
   recursions keep exactly the coefficients above:

       Vbar_mm = c_m (x' Vbar - y' Wbar)_{m-1,m-1}
       Wbar_mm = c_m (x' Wbar + y' Vbar)_{m-1,m-1}
       Vbar_nm = a_nm z' Vbar_{n-1,m} - b_nm rho^2 Vbar_{n-2,m}

   x' = x R / r^2 etc, rho = R/r, Vbar_00 = R/r. The Cartesian acceleration
   is a linear combination of Vbar, Wbar at degree n+1 and orders m-1, m,
   m+1 (Montenbruck and Gill eq. 3.33). The normalization ratios
   N_nm / N_{n+1,k} are formed in log space so nothing overflows at high
   degree. No division by cos phi appears: the result is exact at the pole.

Also provided: Kaula-rule synthetic fields and the closed-form omission
(truncation) error of the acceleration on a sphere of radius r.
"""
from math import lgamma, log

import numpy as np

GM_EARTH = 3.986004415e14     # m^3/s^2 (EGM2008)
R_EARTH = 6378136.3           # m (EGM2008 reference radius)

# Low-degree fully normalized coefficients, approximately EGM2008.
# (n, m): (Cbar, Sbar)
EGM2008_LOW = {
    (2, 0): (-4.841651437908e-4, 0.0),
    (2, 1): (-2.066155090741e-10, 1.384413891379e-9),
    (2, 2): (2.439383573283e-6, -1.400273703859e-6),
    (3, 0): (9.571612070934e-7, 0.0),
    (3, 1): (2.030462010478e-6, 2.482004158568e-7),
    (3, 2): (9.047878948095e-7, -6.190054751776e-7),
    (3, 3): (7.213217571215e-7, 1.414349261929e-6),
}


# ---------------------------------------------------------------------------
# Coefficient sets
# ---------------------------------------------------------------------------

def kaula_field(nmax, seed=1, kaula=1e-5, low=EGM2008_LOW):
    """Cbar, Sbar arrays (nmax+1 x nmax+1) with C00 = 1, degrees 2-3 from
    `low` and degrees >= 4 drawn N(0, (kaula/n^2)^2) per coefficient
    (Kaula's rule of thumb for the Earth). Degree 1 is zero (CoM origin)."""
    rng = np.random.default_rng(seed)
    C = np.zeros((nmax + 1, nmax + 1))
    S = np.zeros((nmax + 1, nmax + 1))
    C[0, 0] = 1.0
    for n in range(2, nmax + 1):
        for m in range(n + 1):
            if (n, m) in low:
                C[n, m], S[n, m] = low[(n, m)]
            elif n >= 4:
                sig = kaula / n**2
                C[n, m] = sig * rng.standard_normal()
                S[n, m] = sig * rng.standard_normal() if m > 0 else 0.0
    return C, S


def degree_power(C, S):
    """sum_m (Cbar^2 + Sbar^2) per degree: mean square of the degree-n
    surface harmonic over the unit sphere (normalized harmonics have unit
    mean square)."""
    return np.sum(C**2 + S**2, axis=1)


def omission_rms(C, S, r, nlo, gm=GM_EARTH, R=R_EARTH):
    """RMS over the sphere of radius r of |acceleration| from degrees
    n >= nlo. For U_n = GM/r (R/r)^n Y_n the radial part is
    -(n+1) GM/r^2 (R/r)^n Y_n and the horizontal part GM/r^2 (R/r)^n grad_s Y_n
    with mean |grad_s Y_n|^2 = n(n+1) mean Y_n^2. Degrees are orthogonal, so

        <|a|^2> = sum_n (GM/r^2)^2 (R/r)^(2n) (n+1)(2n+1) sum_m (C^2 + S^2)."""
    n = np.arange(C.shape[0])
    p = degree_power(C, S)
    terms = (gm / r**2) ** 2 * (R / r) ** (2 * n) * (n + 1) * (2 * n + 1) * p
    return float(np.sqrt(np.sum(terms[nlo:])))


def kaula_omission_rms(r, nlo, kaula=1e-5, ncut=20000, gm=GM_EARTH, R=R_EARTH):
    """Expected omission RMS for an ideal Kaula field (each degree carries
    (2n+1) (kaula/n^2)^2 of power), summed far past the convergence point."""
    n = np.arange(max(nlo, 2), ncut, dtype=float)
    lr = 2 * n * np.log(R / r)
    terms = (gm / r**2) ** 2 * np.exp(lr) * (n + 1) * (2 * n + 1) ** 2 * (kaula / n**2) ** 2
    return float(np.sqrt(np.sum(terms)))


# ---------------------------------------------------------------------------
# Recursion coefficients
# ---------------------------------------------------------------------------

def _a(n, m):
    return np.sqrt((2 * n - 1) * (2 * n + 1) / ((n - m) * (n + m)))


def _b(n, m):
    return np.sqrt((2 * n + 1) * (n + m - 1) * (n - m - 1)
                   / ((2 * n - 3) * (n + m) * (n - m)))


def _c(m):
    return np.sqrt(3.0) if m == 1 else np.sqrt((2 * m + 1) / (2 * m))


def _lnN(n, m):
    """log of the full normalization N_nm = sqrt((2-d_m0)(2n+1)(n-m)!/(n+m)!)."""
    return 0.5 * (log(1.0 if m == 0 else 2.0) + log(2 * n + 1)
                  + lgamma(n - m + 1) - lgamma(n + m + 1))


def _ratio(n, m, k):
    """N_nm / N_{n+1,k}."""
    from math import exp
    return exp(_lnN(n, m) - _lnN(n + 1, k))


# ---------------------------------------------------------------------------
# Normalized associated Legendre functions
# ---------------------------------------------------------------------------

def legendre_normalized(nmax, t, u=None):
    """Pbar[n, m, ...] for t = sin(phi); array shape (nmax+1, nmax+1) + t.shape.
    Geodesy convention: no Condon-Shortley phase, mean square 1 on the sphere.
    Pass u = cos(phi) when it is known accurately: sqrt(1 - t^2) loses all
    digits within ~1e-8 rad of a pole, where every m >= 1 term is set by u."""
    t = np.asarray(t, dtype=float)
    if u is None:
        u = np.sqrt(np.maximum(0.0, 1.0 - t * t))
    P = np.zeros((nmax + 1, nmax + 1) + t.shape)
    P[0, 0] = 1.0
    for m in range(nmax + 1):
        if m > 0:
            P[m, m] = _c(m) * u * P[m - 1, m - 1]
        if m + 1 <= nmax:
            P[m + 1, m] = _a(m + 1, m) * t * P[m, m]
        for n in range(m + 2, nmax + 1):
            P[n, m] = _a(n, m) * t * P[n - 1, m] - _b(n, m) * P[n - 2, m]
    return P


# ---------------------------------------------------------------------------
# Method 1: spherical gradient (singular at the poles)
# ---------------------------------------------------------------------------

def accel_spherical(pos, C, S, nmax=None, gm=GM_EARTH, R=R_EARTH):
    """Acceleration (body-fixed Cartesian, m/s^2) and potential via the
    gradient in spherical coordinates. pos has shape (..., 3)."""
    pos = np.asarray(pos, dtype=float)
    nmax = C.shape[0] - 1 if nmax is None else nmax
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    r = np.sqrt(x * x + y * y + z * z)
    rxy = np.sqrt(x * x + y * y)
    t, u = z / r, rxy / r
    lam = np.arctan2(y, x)
    # Pbar up to order nmax+1 is needed for the phi derivative.
    P = legendre_normalized(nmax + 1, t, u)
    with np.errstate(divide="ignore", invalid="ignore"):
        tanphi = t / u
    U = np.zeros_like(r)
    dUr = np.zeros_like(r)
    dUphi = np.zeros_like(r)
    dUlam = np.zeros_like(r)
    rho = R / r
    for m in range(nmax + 1):
        cm, sm = np.cos(m * lam), np.sin(m * lam)
        k = 0.5 if m == 0 else 1.0
        for n in range(max(m, 0), nmax + 1):
            cnm, snm = C[n, m], S[n, m]
            if cnm == 0.0 and snm == 0.0:
                continue
            rn = rho**n
            trig = cnm * cm + snm * sm
            dtrig = m * (-cnm * sm + snm * cm)
            dP = np.sqrt(k * (n - m) * (n + m + 1)) * P[n, m + 1] - m * tanphi * P[n, m]
            U += rn * P[n, m] * trig
            dUr += -(n + 1) * rn * P[n, m] * trig
            dUphi += rn * dP * trig
            dUlam += rn * P[n, m] * dtrig
    U *= gm / r
    g = gm / r**2
    ar, aphi = g * dUr, g * dUphi
    with np.errstate(divide="ignore", invalid="ignore"):
        alam = g * dUlam / u
    cl, sl = np.cos(lam), np.sin(lam)
    ax = (u * ar - t * aphi) * cl - sl * alam
    ay = (u * ar - t * aphi) * sl + cl * alam
    az = t * ar + u * aphi
    return np.stack([ax, ay, az], axis=-1), U


# ---------------------------------------------------------------------------
# Method 2: normalized Cunningham V/W recursion (pole-safe)
# ---------------------------------------------------------------------------

class _Columns:
    """Generates order-m columns Vbar[n], Wbar[n] for n = m .. nmax+1,
    walking the sectoral diagonal once."""

    def __init__(self, x, y, z, R, ntop):
        r2 = x * x + y * y + z * z
        self.xs, self.ys, self.zs = x * R / r2, y * R / r2, z * R / r2
        self.rho2 = R * R / r2
        self.ntop = ntop
        self.m = -1
        self.Vd = R / np.sqrt(r2)        # Vbar_00
        self.Wd = np.zeros_like(self.Vd)

    def next(self):
        m = self.m + 1
        if m > 0:
            Vd, Wd = self.Vd, self.Wd
            c = _c(m)
            self.Vd = c * (self.xs * Vd - self.ys * Wd)
            self.Wd = c * (self.xs * Wd + self.ys * Vd)
        self.m = m
        shape = (self.ntop + 1,) + self.Vd.shape
        V = np.zeros(shape)
        W = np.zeros(shape)
        if m <= self.ntop:
            V[m], W[m] = self.Vd, self.Wd
        if m + 1 <= self.ntop:
            a = _a(m + 1, m)
            V[m + 1] = a * self.zs * V[m]
            W[m + 1] = a * self.zs * W[m]
        for n in range(m + 2, self.ntop + 1):
            a, b = _a(n, m), _b(n, m)
            V[n] = a * self.zs * V[n - 1] - b * self.rho2 * V[n - 2]
            W[n] = a * self.zs * W[n - 1] - b * self.rho2 * W[n - 2]
        return V, W


def accel_cunningham(pos, C, S, nmax=None, gm=GM_EARTH, R=R_EARTH):
    """Acceleration (body-fixed Cartesian, m/s^2) and potential from the
    normalized Cunningham recursion. pos has shape (..., 3)."""
    pos = np.asarray(pos, dtype=float)
    nmax = C.shape[0] - 1 if nmax is None else nmax
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    cols = _Columns(x, y, z, R, nmax + 1)
    ax = np.zeros_like(x)
    ay = np.zeros_like(x)
    az = np.zeros_like(x)
    U = np.zeros_like(x)
    prev = None
    cur = cols.next()            # order 0
    nxt = cols.next()            # order 1
    for m in range(nmax + 1):
        Vm, Wm = cur
        Vp, Wp = nxt             # order m+1
        for n in range(m, nmax + 1):
            cnm, snm = C[n, m], S[n, m]
            if cnm == 0.0 and snm == 0.0:
                continue
            U += cnm * Vm[n] + snm * Wm[n]
            # z: (n-m+1) N_nm/N_{n+1,m} (-C V - S W)_{n+1,m}
            az += (n - m + 1) * _ratio(n, m, m) * (-cnm * Vm[n + 1] - snm * Wm[n + 1])
            f1 = _ratio(n, m, m + 1)
            if m == 0:
                ax += -cnm * f1 * Vp[n + 1]
                ay += -cnm * f1 * Wp[n + 1]
            else:
                Vq, Wq = prev    # order m-1
                f2 = (n - m + 2) * (n - m + 1) * _ratio(n, m, m - 1)
                ax += 0.5 * (f1 * (-cnm * Vp[n + 1] - snm * Wp[n + 1])
                             + f2 * (cnm * Vq[n + 1] + snm * Wq[n + 1]))
                ay += 0.5 * (f1 * (-cnm * Wp[n + 1] + snm * Vp[n + 1])
                             + f2 * (-cnm * Wq[n + 1] + snm * Vq[n + 1]))
        prev, cur = cur, nxt
        if m + 1 < nmax + 1:
            nxt = cols.next()
    g = gm / R**2
    return np.stack([g * ax, g * ay, g * az], axis=-1), gm / R * U


def accel_j2(pos, J2, gm=GM_EARTH, R=R_EARTH):
    """Closed-form point mass + J2 acceleration (J2 = -sqrt(5) Cbar20)."""
    pos = np.asarray(pos, dtype=float)
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    r = np.linalg.norm(pos, axis=-1)
    k = 1.5 * J2 * (R / r) ** 2
    s2 = (z / r) ** 2
    f = -gm / r**3
    return np.stack([f * x * (1 + k * (1 - 5 * s2)),
                     f * y * (1 + k * (1 - 5 * s2)),
                     f * z * (1 + k * (3 - 5 * s2))], axis=-1)


# ---------------------------------------------------------------------------
# Quadrature grid on a sphere
# ---------------------------------------------------------------------------

def gauss_sphere_grid(nlat, nlon, r):
    """Points and weights (summing to 1) for exact means over the sphere of
    band-limited functions: degree <= 2 nlat - 1 in latitude, < nlon in
    longitude."""
    t, w = np.polynomial.legendre.leggauss(nlat)
    lam = 2 * np.pi * np.arange(nlon) / nlon
    T, L = np.meshgrid(t, lam, indexing="ij")
    Wt = np.repeat(w[:, None] / 2.0 / nlon, nlon, axis=1)
    u = np.sqrt(1 - T * T)
    pos = np.stack([r * u * np.cos(L), r * u * np.sin(L), r * T], axis=-1)
    return pos.reshape(-1, 3), Wt.ravel()
