# Astron Built this AP
# Project 070 | RF link budgets / Antennas | LEO Ka-band phased-array downlink: directivity, tapers, grating lobes, scan loss
# Author: Aditya (aditya-astron)
# Date: 2026-11-29 IST
"""
Array-factor directivity for linear and planar phased arrays, computed two
independent ways:

  closed form   D = |sum w|^2 / sum_mn w_m w_n sinc(k r_mn) cos(k (r_m - r_n) . u0)
                (isotropic elements; follows from the sphere integral
                 int exp(j k r . u) dOmega = 4 pi sin(k r)/(k r))
  quadrature    D = 4 pi E(u0) |AF(u0)|^2 / int E |AF|^2 dOmega
                (Gauss-Legendre in cos(theta), trapezoid in phi, which is exact
                 for the band-limited phi dependence of AF)

The quadrature path also handles a cos^q element power pattern on the front
hemisphere, which the closed form cannot. All lengths are in wavelengths.

Taylor n-bar weights follow the sampled line-source form (Taylor 1955,
as in Hansen, Phased Array Antennas, ch. 3).
"""
import numpy as np
from numpy.polynomial.legendre import leggauss

TWO_PI = 2.0 * np.pi


def sinc_rad(x):
    """sin(x)/x with the removable point at 0."""
    return np.sinc(np.asarray(x) / np.pi)


# --------------------------------------------------------------------------
# Tapers
# --------------------------------------------------------------------------
def taylor_weights(n, sll_db, nbar):
    """Taylor n-bar amplitude taper for n elements, design sidelobe sll_db (<0).

    A = acosh(R)/pi with R the voltage main-to-sidelobe ratio. The first nbar-1
    zeros of the uniform pattern are moved to sigma*sqrt(A^2 + (i-1/2)^2), with
    sigma chosen so zero nbar is unchanged; the line-source Fourier coefficients
    F_m then give w(x) = 1 + 2 sum F_m cos(2 pi m x).
    """
    R = 10.0 ** (-sll_db / 20.0)
    A = np.arccosh(R) / np.pi
    sigma2 = nbar**2 / (A**2 + (nbar - 0.5) ** 2)
    m_all = np.arange(1, nbar)
    F = np.empty(nbar - 1)
    for k, m in enumerate(m_all):
        num = np.prod(1.0 - m**2 / (sigma2 * (A**2 + (m_all - 0.5) ** 2)))
        others = m_all[m_all != m]
        den = 2.0 * np.prod(1.0 - m**2 / others**2.0)
        F[k] = (-1) ** (m + 1) * num / den
    x = (np.arange(n) - (n - 1) / 2.0) / n
    return 1.0 + 2.0 * np.cos(TWO_PI * np.outer(x, m_all)) @ F


def taper_efficiency(w):
    """|sum w|^2 / (N sum |w|^2): directivity loss of the taper on a lambda/2 grid."""
    w = np.asarray(w, dtype=float)
    return np.sum(w) ** 2 / (w.size * np.sum(w**2))


# --------------------------------------------------------------------------
# Linear array along the array axis; u = sin(theta from broadside)
# --------------------------------------------------------------------------
def linear_af(w, d, u, u0=0.0):
    n = np.arange(len(w))
    phase = TWO_PI * d * np.outer(np.asarray(u) - u0, n)
    return np.exp(1j * phase) @ np.asarray(w, dtype=float)


def linear_directivity_closed(w, d, u0=0.0):
    w = np.asarray(w, dtype=float)
    n = np.arange(w.size)
    dm = TWO_PI * d * (n[:, None] - n[None, :])
    den = w @ (sinc_rad(dm) * np.cos(dm * u0)) @ w
    return np.sum(w) ** 2 / den


def linear_directivity_quad(w, d, u0=0.0, nodes=None):
    """Isotropic elements: D = 2 |AF(u0)|^2 / int_{-1}^{1} |AF(u)|^2 du."""
    w = np.asarray(w, dtype=float)
    if nodes is None:
        # integrand is a trig polynomial with bandwidth 2 pi d (N-1) per unit u
        nodes = int(2 * TWO_PI * d * w.size) + 200
    x, g = leggauss(nodes)
    integral = np.sum(g * np.abs(linear_af(w, d, x, u0)) ** 2)
    return 2.0 * np.sum(w) ** 2 / integral


def peak_sidelobe_db(w, d, u0=0.0, samples=200001):
    """Highest local maximum of |AF| outside the main lobe, dB below the peak."""
    u = np.linspace(-1.0, 1.0, samples)
    p = np.abs(linear_af(w, d, u, u0)) ** 2
    p /= np.sum(w) ** 2
    i0 = int(np.argmin(np.abs(u - u0)))
    # walk out to the first nulls either side of the beam
    lo = i0
    while lo > 0 and p[lo - 1] < p[lo]:
        lo -= 1
    hi = i0
    while hi < samples - 1 and p[hi + 1] < p[hi]:
        hi += 1
    side = np.concatenate([p[:lo], p[hi + 1:]])
    return 10.0 * np.log10(side.max())


def half_power_beamwidth_u(w, d, u0=0.0, samples=400001):
    """Main-lobe -3 dB width in u (sine space)."""
    span = 4.0 / (d * len(w))
    u = np.linspace(u0 - span, u0 + span, samples)
    p = np.abs(linear_af(w, d, u, u0)) ** 2 / np.sum(w) ** 2
    above = np.where(p >= 0.5)[0]
    return u[above[-1]] - u[above[0]]


# --------------------------------------------------------------------------
# Planar array in the x-y plane, boresight +z
# --------------------------------------------------------------------------
def grid_positions(nx, ny, dx, dy):
    x = (np.arange(nx) - (nx - 1) / 2.0) * dx
    y = (np.arange(ny) - (ny - 1) / 2.0) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel()])


def direction(theta, phi):
    st = np.sin(theta)
    return np.array([st * np.cos(phi), st * np.sin(phi), np.cos(theta)])


def planar_directivity_closed(pos, w, theta0, phi0):
    """Isotropic elements at arbitrary planar positions (wavelengths)."""
    w = np.asarray(w, dtype=float)
    u0 = direction(theta0, phi0)[:2]
    dx = pos[:, None, :] - pos[None, :, :]
    rho = np.hypot(dx[..., 0], dx[..., 1])
    proj = dx @ u0
    den = w @ (sinc_rad(TWO_PI * rho) * np.cos(TWO_PI * proj)) @ w
    return np.sum(w) ** 2 / den


class SeparableArray:
    """nx x ny rectangular grid with separable weights wx (x) wy.

    The array factor factorises, AF = AFx(sin t cos p) AFy(sin t sin p), which
    keeps a 2D sphere quadrature cheap enough to sweep scan angle.
    """

    def __init__(self, wx, wy, dx, dy, q=None):
        self.wx = np.asarray(wx, dtype=float)
        self.wy = np.asarray(wy, dtype=float)
        self.dx, self.dy = dx, dy
        self.q = q  # element power pattern cos^q on the front hemisphere; None = isotropic

    @property
    def n(self):
        return self.wx.size * self.wy.size

    def weights(self):
        return np.outer(self.wx, self.wy).ravel()

    def positions(self):
        return grid_positions(self.wx.size, self.wy.size, self.dx, self.dy)

    def element_power(self, cos_t):
        if self.q is None:
            return np.ones_like(cos_t)
        return np.where(cos_t > 0.0, np.clip(cos_t, 0.0, None) ** self.q, 0.0)

    def _af2(self, theta, phi, theta0, phi0):
        st, s0 = np.sin(theta), np.sin(theta0)
        ux = st * np.cos(phi) - s0 * np.cos(phi0)
        uy = st * np.sin(phi) - s0 * np.sin(phi0)
        ax = np.exp(1j * TWO_PI * self.dx * np.multiply.outer(ux, np.arange(self.wx.size))) @ self.wx
        ay = np.exp(1j * TWO_PI * self.dy * np.multiply.outer(uy, np.arange(self.wy.size))) @ self.wy
        return np.abs(ax * ay) ** 2

    def directivity(self, theta0, phi0, n_theta=None, n_phi=None):
        """4 pi E |AF|^2 at the scan direction over the sphere integral.

        With an element pattern the field is confined to the front hemisphere,
        so the cos(theta) nodes cover [0, 1] only.
        """
        span = max(self.dx * self.wx.size, self.dy * self.wy.size)
        if n_theta is None:
            n_theta = int(4 * TWO_PI * span) + 200
        if n_phi is None:
            n_phi = int(2 * TWO_PI * np.hypot(self.dx * self.wx.size, self.dy * self.wy.size)) + 64
        a, b = (0.0, 1.0) if self.q is not None else (-1.0, 1.0)
        x, g = leggauss(n_theta)
        c = 0.5 * (b - a) * x + 0.5 * (b + a)
        g = 0.5 * (b - a) * g
        theta = np.arccos(c)
        phi = TWO_PI * np.arange(n_phi) / n_phi
        T, P = np.meshgrid(theta, phi, indexing="ij")
        f = self.element_power(np.cos(T)) * self._af2(T, P, theta0, phi0)
        integral = (g @ f).sum() * (TWO_PI / n_phi)
        peak = self.element_power(np.cos(theta0)) * np.sum(self.wx) ** 2 * np.sum(self.wy) ** 2
        return 4.0 * np.pi * peak / integral


def element_directivity(q):
    """cos^q power pattern on a hemisphere: 4 pi / (2 pi / (q+1)) = 2 (q+1)."""
    return 2.0 * (q + 1.0)


# --------------------------------------------------------------------------
# LEO geometry and link
# --------------------------------------------------------------------------
R_EARTH_KM = 6378.137
BOLTZMANN_DBW = -228.5991  # 10 log10(1.380649e-23)


def nadir_angle(elev, h_km, re_km=R_EARTH_KM):
    """Off-nadir angle at the satellite seeing a ground site at elevation elev (rad)."""
    return np.arcsin(re_km / (re_km + h_km) * np.cos(elev))


def slant_range_km(elev, h_km, re_km=R_EARTH_KM):
    r = re_km + h_km
    return np.sqrt(r**2 - (re_km * np.cos(elev)) ** 2) - re_km * np.sin(elev)


def fspl_db(range_km, freq_hz):
    lam = 299792458.0 / freq_hz
    return 20.0 * np.log10(4.0 * np.pi * range_km * 1e3 / lam)
