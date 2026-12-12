# Astron Built this AP
# Project 100 | Rocket propulsion | Combustion chamber acoustic modes, temperature stratification and injector baffles
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""
Acoustic eigenmodes of a cylindrical combustion chamber.

Linear acoustics at uniform mean pressure with no mean flow. Because rho c^2 =
gamma p is uniform, the Helmholtz equation with a variable sound speed is

    div(c^2 grad p) + w^2 p = 0,    dp/dn = 0 on walls, injector face and
                                    (short-nozzle approximation) the throat.

Everything here discretises that one operator with a cell-centred finite
volume scheme, which gives a symmetric pencil K p = w^2 M p with M = diag(V)
and handles r = 0 without special cases (the axis face has zero area).
Baffle blades are internal faces with zero conductance.

Analytic references:
  closed cylinder     f = c/(2 pi) sqrt((a_mn/R)^2 + (q pi/L)^2), J'_m(a_mn) = 0
  sector of 2 pi/N    a = zeros of J'_nu with nu = j N/2
  c^2 linear in z     Z = A J0(x) + B Y0(x), x = 2 w c(z)/b, b = d(c^2)/dz
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, splu, LinearOperator
from scipy.linalg import eigh_tridiagonal
from scipy.special import jvp, jv, yv
from scipy.optimize import brentq
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------- analytic

def jnp_zero(nu, k, xmax=60.0):
    """k-th positive zero of J'_nu(x) for real nu >= 0 (x = 0 excluded)."""
    x = np.linspace(1e-6, xmax, int(xmax * 400))
    f = jvp(nu, x)
    idx = np.nonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
    if len(idx) < k:
        raise ValueError("increase xmax")
    i = idx[k - 1]
    return brentq(lambda s: jvp(nu, s), x[i], x[i + 1], xtol=1e-15, rtol=1e-15)


def cylinder_freq(m, n, q, R, L, c):
    """Closed rigid cylinder mode (m tangential, n radial, q longitudinal)."""
    a = 0.0 if n == 0 else jnp_zero(m, n)
    return c / (2 * np.pi) * np.hypot(a / R, q * np.pi / L)


class Profile:
    """Sound speed that rises linearly in c^2 (i.e. in temperature) from c0
    at the injector face to c1 at z = Lc, then stays at c1."""

    def __init__(self, c0, c1, Lc):
        self.c0, self.c1, self.Lc = float(c0), float(c1), float(Lc)
        self.b = (c1**2 - c0**2) / Lc if Lc > 0 else 0.0

    def c2(self, z):
        z = np.asarray(z, float)
        if self.Lc <= 0:
            return np.full_like(z, self.c1**2)
        return np.where(z < self.Lc, self.c0**2 + self.b * z, self.c1**2)


def longitudinal_exact(prof, L, wlo, whi, n=400):
    """Roots w of the kT = 0 problem for a Profile, by exact Bessel/cosine
    matching at z = Lc. Region 1 satisfies dZ/dz = 0 at z = 0 by construction:
    Z1 = J0(x) Y1(x0) - Y0(x) J1(x0), dZ1/dz = (w/c)(Y1(x) J1(x0) - J1(x) Y1(x0)).
    Region 2: Z2 = A cos(k (L - z)), k = w/c1. Continuity of Z and c^2 Z'."""
    c0, c1, Lc, b = prof.c0, prof.c1, prof.Lc, prof.b

    def res(w):
        x0, x1 = 2 * w * c0 / b, 2 * w * c1 / b
        Z = jv(0, x1) * yv(1, x0) - yv(0, x1) * jv(1, x0)
        dZ = (w / c1) * (yv(1, x1) * jv(1, x0) - jv(1, x1) * yv(1, x0))
        k = w / c1
        return dZ * np.cos(k * (L - Lc)) - Z * k * np.sin(k * (L - Lc))

    w = np.linspace(wlo, whi, n)
    r = res(w)
    out = []
    for i in np.nonzero(np.sign(r[:-1]) * np.sign(r[1:]) < 0)[0]:
        out.append(brentq(res, w[i], w[i + 1], xtol=1e-12, rtol=1e-15))
    return np.array(out)


def axial_shooting(prof, L, kT, wlo, whi, n=200):
    """Roots of (c^2 Z')' + (w^2 - c^2 kT^2) Z = 0, Z'(0) = Z'(L) = 0, by
    integrating (Z, F = c^2 Z') across the profile kink and bisecting F(L)."""
    def FL(w):
        def rhs(z, y):
            c2 = prof.c2(z)
            return [y[1] / c2, -(w * w - c2 * kT * kT) * y[0]]
        y = [1.0, 0.0]
        knots = [0.0] + ([prof.Lc] if 0 < prof.Lc < L else []) + [L]
        for a, b in zip(knots[:-1], knots[1:]):
            y = solve_ivp(rhs, (a, b), y, method="DOP853",
                          rtol=1e-12, atol=1e-14).y[:, -1]
        return y[1]

    w = np.linspace(wlo, whi, n)
    r = np.array([FL(x) for x in w])
    return np.array([brentq(FL, w[i], w[i + 1], xtol=1e-10, rtol=1e-13)
                     for i in np.nonzero(np.sign(r[:-1]) * np.sign(r[1:]) < 0)[0]])


# ---------------------------------------------------------------- 1-D axial FV

def axial_fv(prof, L, kT, Nz, nev=6):
    """1-D finite volume for one transverse mode kT: returns w^2 eigenvalues
    and cell-centre shapes. M = dz I, so this is a symmetric tridiagonal."""
    dz = L / Nz
    zc = (np.arange(Nz) + 0.5) * dz
    zf = np.arange(1, Nz) * dz
    g = prof.c2(zf) / dz**2                  # interior face conductances / dz
    d = kT**2 * prof.c2(zc)
    d[:-1] += g
    d[1:] += g
    lam, vec = eigh_tridiagonal(d, -g, select="i", select_range=(0, nev - 1))
    return lam, vec, zc


# ---------------------------------------------------------------- 2-D (r, z), azimuthal order fixed

def assemble_rz(R, L, Nr, Nz, m2, c2z=None):
    """FV for p = P(r, z) e^{i m theta}; m2 is the azimuthal eigenvalue
    (m^2 for the continuous problem, (2 - 2 cos m dth)/dth^2 to mimic a
    discrete theta grid). c2z: callable c^2(z), default 1."""
    dr, dz = R / Nr, L / Nz
    rc = (np.arange(Nr) + 0.5) * dr
    zc = (np.arange(Nz) + 0.5) * dz
    c2f = (lambda z: np.ones_like(z)) if c2z is None else c2z
    idx = np.arange(Nr * Nz).reshape(Nr, Nz)
    V = np.outer(rc * dr, np.full(Nz, dz))
    rows, cols, vals = [], [], []
    diag = (m2 * V / rc[:, None]**2) * c2f(zc)[None, :]

    # radial faces
    rf = rc[:-1] + 0.5 * dr
    G = (rf * dz / dr)[:, None] * c2f(zc)[None, :]
    a, b = idx[:-1, :].ravel(), idx[1:, :].ravel()
    rows += [a, b]; cols += [b, a]; vals += [-G.ravel(), -G.ravel()]
    diag[:-1, :] += G; diag[1:, :] += G

    # axial faces
    zf = zc[:-1] + 0.5 * dz
    G = (rc * dr / dz)[:, None] * c2f(zf)[None, :]
    a, b = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    rows += [a, b]; cols += [b, a]; vals += [-G.ravel(), -G.ravel()]
    diag[:, :-1] += G; diag[:, 1:] += G

    n = Nr * Nz
    K = sp.coo_matrix((np.concatenate(vals + [diag.ravel()]),
                       (np.concatenate(rows + [idx.ravel()]),
                        np.concatenate(cols + [idx.ravel()]))), shape=(n, n)).tocsc()
    return K, sp.diags(V.ravel()).tocsc()


# ---------------------------------------------------------------- 3-D (r, theta, z) with baffles

class Grid3:
    def __init__(self, R, L, Nr, Nth, Nz):
        self.R, self.L, self.Nr, self.Nth, self.Nz = R, L, Nr, Nth, Nz
        self.dr, self.dth, self.dz = R / Nr, 2 * np.pi / Nth, L / Nz
        self.rc = (np.arange(Nr) + 0.5) * self.dr
        self.th = (np.arange(Nth) + 0.5) * self.dth
        self.zc = (np.arange(Nz) + 0.5) * self.dz
        self.idx = np.arange(Nr * Nth * Nz).reshape(Nr, Nth, Nz)
        self.V = (self.rc * self.dr * self.dth)[:, None, None] * np.ones((1, Nth, Nz)) * self.dz


def blade_mask(g, n_blades, Lb, r_blade=0.0):
    """Boolean (Nr, Nth, Nz) array of azimuthal faces covered by blades;
    face j sits at theta = j dth, between cells j-1 and j."""
    mask = np.zeros((g.Nr, g.Nth, g.Nz), bool)
    if n_blades:
        if g.Nth % n_blades:
            raise ValueError("Nth must be a multiple of n_blades")
        nb = int(round(Lb / g.dz))
        if abs(nb * g.dz - Lb) > 1e-9 * g.L:
            raise ValueError("Lb must be a multiple of dz")
        jf = np.arange(n_blades) * (g.Nth // n_blades)
        rsel = g.rc >= r_blade
        mask[np.ix_(rsel, jf, np.arange(nb))] = True
    return mask


def assemble_3d(g, c2z=None, n_blades=0, Lb=0.0, r_blade=0.0):
    """Cylinder with n_blades radial baffle blades from the injector face
    (z = 0) to z = Lb, spanning r_blade <= r <= R, at theta = 2 pi k/N.
    A blade blanks the azimuthal faces it covers. Nth must be a multiple
    of n_blades and Lb a multiple of dz for an exact geometry."""
    c2f = (lambda z: np.ones_like(z)) if c2z is None else c2z
    Nr, Nth, Nz, dr, dth, dz = g.Nr, g.Nth, g.Nz, g.dr, g.dth, g.dz
    rc, zc, idx = g.rc, g.zc, g.idx
    diag = np.zeros((Nr, Nth, Nz))
    rows, cols, vals = [], [], []

    def link(a, b, G):
        rows.extend([a.ravel(), b.ravel()])
        cols.extend([b.ravel(), a.ravel()])
        vals.extend([-G.ravel(), -G.ravel()])

    c2c = c2f(zc)[None, None, :]
    # radial
    rf = rc[:-1] + 0.5 * dr
    G = (rf * dth * dz / dr)[:, None, None] * np.ones((1, Nth, 1)) * c2c
    link(idx[:-1], idx[1:], G)
    diag[:-1] += G; diag[1:] += G
    # azimuthal, face j between cell j-1 and j (periodic); face 0 at theta = 0
    G = (dr * dz / (rc * dth))[:, None, None] * np.ones((1, Nth, 1)) * c2c
    G[blade_mask(g, n_blades, Lb, r_blade)] = 0.0
    link(np.roll(idx, 1, axis=1), idx, G)
    diag += G + np.roll(G, -1, axis=1)
    # axial
    zf = zc[:-1] + 0.5 * dz
    G = (rc * dr * dth / dz)[:, None, None] * np.ones((1, Nth, 1)) * c2f(zf)[None, None, :]
    link(idx[:, :, :-1], idx[:, :, 1:], G)
    diag[:, :, :-1] += G; diag[:, :, 1:] += G

    n = idx.size
    K = sp.coo_matrix((np.concatenate(vals + [diag.ravel()]),
                       (np.concatenate(rows + [idx.ravel()]),
                        np.concatenate(cols + [idx.ravel()]))), shape=(n, n)).tocsc()
    return K, sp.diags(g.V.ravel()).tocsc()


def lowest_modes(K, M, nev, scale=1.0):
    """Lowest nev eigenpairs of K x = lam M x (K is singular: the constant
    mode). Shift-invert just below zero; scale ~ typical eigenvalue."""
    sigma = -1e-3 * scale
    lu = splu((K - sigma * M).tocsc(), permc_spec="MMD_AT_PLUS_A",
              options=dict(SymmetricMode=True))
    op = LinearOperator(K.shape, matvec=lu.solve, dtype=float)
    lam, vec = eigsh(K, k=nev, M=M, sigma=sigma, which="LM", OPinv=op)
    o = np.argsort(lam)
    lam = np.clip(lam[o], 0, None)
    return lam, vec[:, o]


def azimuthal_content(g, p):
    """Energy fraction of a 3-D mode in each azimuthal order |m|."""
    P = p.reshape(g.Nr, g.Nth, g.Nz)
    F = np.fft.rfft(P, axis=1)
    w = (g.rc * g.dr)[:, None, None] * g.dz
    E = np.sum(np.abs(F)**2 * w, axis=(0, 2))
    if g.Nth % 2 == 0:
        E[1:-1] *= 2.0          # +-m pairs; the Nyquist bin is unpaired
    else:
        E[1:] *= 2.0
    return E / E.sum()


def face_ratio(g, p):
    """Peak |p| on the injector-face cell layer over peak |p| in the chamber."""
    P = np.abs(p.reshape(g.Nr, g.Nth, g.Nz))
    return P[:, :, 0].max() / P.max()


def transverse_velocity_by_layer(g, p, mask):
    """Mean-square transverse pressure gradient in each axial cell layer,
    i.e. |u_T|^2 up to the constant (rho w)^-2 at uniform c. Uses the same
    face pairs as the operator, so blade faces (no flow) are excluded."""
    P = p.reshape(g.Nr, g.Nth, g.Nz)
    dP = np.diff(P, axis=0) / g.dr
    rf = g.rc[:-1] + 0.5 * g.dr
    er = np.sum(dP**2 * (rf * g.dr * g.dth)[:, None, None], axis=(0, 1))
    dT = (P - np.roll(P, 1, axis=1)) / (g.rc * g.dth)[:, None, None]
    dT[mask] = 0.0
    et = np.sum(dT**2 * (g.dr * g.rc * g.dth)[:, None, None], axis=(0, 1))
    return (er + et) / (np.pi * g.R**2)


def mode_metrics(g, p, mask, Lb):
    """Dominant |m|, its energy fraction, potential-energy fraction in the
    baffled zone z < Lb, and rms transverse velocity at the injector face
    layer relative to its chamber average (1 for an unbaffled pure T mode)."""
    a = azimuthal_content(g, p)
    P2 = (p.reshape(g.Nr, g.Nth, g.Nz)**2 * g.V).sum(axis=(0, 1))
    zone = g.zc < Lb
    ut = transverse_velocity_by_layer(g, p, mask)
    face = np.sqrt(ut[0] / ut.mean()) if ut.mean() > 0 else 0.0
    return int(np.argmax(a)), a.max(), P2[zone].sum() / P2.sum(), face
