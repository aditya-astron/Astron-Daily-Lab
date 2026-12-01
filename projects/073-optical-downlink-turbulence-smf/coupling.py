# Astron Built this AP
# Project 073 | Laser/optical communication | LEO optical downlink through turbulence: aperture averaging vs single-mode fiber coupling
# Author: Aditya (aditya-astron)
# Date: 2026-12-01 IST
"""
Single-mode fiber coupling of a turbulence-distorted plane wave.

Work in the pupil plane. A circular aperture of radius R collects the field
U = exp(i phi); the fiber mode imaged back into the pupil is a Gaussian
M = exp(-r^2/w^2). With beta = R/w,

    eta = |int_P U M dA|^2 / (int_P |U|^2 dA * int |M|^2 dA)

and with no turbulence eta0(beta) = 2 (1 - exp(-beta^2))^2 / beta^2,
maximal (0.8145) at beta = 1.1209.

Mean over Kolmogorov phase, structure function D(rho) = 6.88 (rho/r0)^(5/3):

    <eta> = (4 beta^2/pi) int_0^1 int_0^1 x1 x2 exp(-beta^2 (x1^2 + x2^2))
            Theta(x1, x2) dx1 dx2
    Theta = int_0^2pi exp(-3.44 (R/r0)^(5/3) (x1^2 + x2^2 - 2 x1 x2 cos t)^(5/6)) dt

This is exact for the 5/3 law (tilt included). Dikmelik and Davidson (2005)
replace D/2 by (rho/rho0)^2, rho0 = r0 / 3.44^(3/5), which turns Theta into
2 pi exp(-A_R (x1^2 + x2^2)) I0(2 A_R x1 x2), A_R = (R/rho0)^2.

Monte Carlo with exactly sampled Kolmogorov phase on the pixelated pupil
checks the exact mean and adds what no closed form gives here: the coupling
distribution, and the effect of a fast steering mirror removing tip/tilt.
"""
import numpy as np
from scipy import special, optimize

def eta_no_turbulence(beta):
    beta = np.asarray(beta, dtype=float)
    return 2 * (1 - np.exp(-beta ** 2)) ** 2 / beta ** 2


def optimal_beta():
    res = optimize.minimize_scalar(lambda b: -eta_no_turbulence(b),
                                   bounds=(0.5, 2.0), method="bounded",
                                   options={"xatol": 1e-10})
    return res.x, -res.fun


ETA0_BETA, ETA0_MAX = optimal_beta()

_GX, _GW = np.polynomial.legendre.leggauss(96)
_X = 0.5 * (_GX + 1)
_WX = 0.5 * _GW


def _theta_grid(n):
    # Periodic trapezoid: spectrally accurate except for the |.|^(5/3) cusp at
    # x1 = x2, t = 0, which converges as n^(-8/3); n = 512 is ~1e-6.
    t = 2 * np.pi * np.arange(n) / n
    return t, np.full(n, 2 * np.pi / n)


def mean_coupling_kolmogorov(D_over_r0, beta=None, n_theta=512):
    beta = ETA0_BETA if beta is None else beta
    c = 3.44 * (0.5 * D_over_r0) ** (5 / 3)
    t, wt = _theta_grid(n_theta)
    x1 = _X[:, None, None]
    x2 = _X[None, :, None]
    s2 = x1 ** 2 + x2 ** 2 - 2 * x1 * x2 * np.cos(t)[None, None, :]
    theta = np.sum(wt * np.exp(-c * np.maximum(s2, 0.0) ** (5 / 6)), axis=2)
    g = np.exp(-beta ** 2 * _X ** 2) * _X * _WX
    return 4 * beta ** 2 / np.pi * g @ theta @ g


def mean_coupling_quadratic(D_over_r0, beta=None, n_theta=None):
    """Dikmelik-Davidson quadratic approximation, closed-form angle integral.

    If n_theta is given the angle integral is done numerically instead, as a
    check on the Kolmogorov routine's quadrature.
    """
    beta = ETA0_BETA if beta is None else beta
    rho0_over_r0 = 3.44 ** (-0.6)
    AR = (0.5 * D_over_r0 / rho0_over_r0) ** 2
    x1 = _X[:, None]
    x2 = _X[None, :]
    if n_theta is None:
        # exp(-AR(x1^2+x2^2)) I0(2 AR x1 x2) = exp(-AR (x1-x2)^2) i0e(2 AR x1 x2)
        theta = 2 * np.pi * np.exp(-AR * (x1 - x2) ** 2) * special.i0e(2 * AR * x1 * x2)
    else:
        t, wt = _theta_grid(n_theta)
        s2 = x1[..., None] ** 2 + x2[..., None] ** 2 - 2 * x1[..., None] * x2[..., None] * np.cos(t)
        theta = np.sum(wt * np.exp(-AR * s2), axis=2)
    g = np.exp(-beta ** 2 * _X ** 2) * _X * _WX
    return 4 * beta ** 2 / np.pi * g @ theta @ g


def best_beta(D_over_r0, kind="kolmogorov"):
    f = mean_coupling_kolmogorov if kind == "kolmogorov" else mean_coupling_quadratic
    res = optimize.minimize_scalar(lambda b: -f(D_over_r0, b), bounds=(0.3, 3.0),
                                   method="bounded", options={"xatol": 1e-6})
    return res.x, -res.fun


# ------------------------------------------------- exact phase sampling

class PupilCoupler:
    """Coupling of sampled Kolmogorov phase on a pixelated aperture.

    Coupling ignores piston, and the piston-removed phase on any point set
    has an exact Gaussian covariance fixed by the structure function alone:

        C = -1/2 P Dm P,   P = I - 1 1^T / n,   Dm_ij = 6.88 (|r_i - r_j|/r0)^(5/3)

    (5/3 < 2 makes Dm conditionally negative definite, so C is PSD). That
    avoids the low-order bias of FFT screens, where tilt lives. Dm scales as
    (D/r0)^(5/3), so one eigendecomposition with D = r0 serves every D/r0:
    phi = (D/r0)^(5/6) * S z, S S^T = C(D = r0).
    """

    def __init__(self, n_across=64, beta=None):
        beta = ETA0_BETA if beta is None else beta
        self.dx = 1.0 / n_across          # aperture diameter = 1
        x = (np.arange(n_across) - n_across / 2 + 0.5) * self.dx
        X, Y = np.meshgrid(x, x, indexing="ij")
        r = np.hypot(X, Y)
        R = 0.5
        w = R / beta
        mask = r <= R
        self.x, self.y = X[mask], Y[mask]
        self.n = self.x.size
        self.mode = np.exp(-(r[mask] / w) ** 2)
        # Discrete aperture area with the continuous mode norm: eta with no
        # turbulence then carries only the pixelised-edge error.
        self.norm = self.n * self.dx ** 2 * (np.pi * w ** 2 / 2)
        G = np.column_stack([np.ones(self.n), self.x, self.y])
        self.G, self.G_pinv = G, np.linalg.pinv(G)

        sep = np.hypot(self.x[:, None] - self.x[None, :],
                       self.y[:, None] - self.y[None, :])
        Dm = 6.88 * sep ** (5 / 3)                     # r0 = D = 1
        C = -0.5 * Dm
        C -= C.mean(axis=0, keepdims=True)
        C -= C.mean(axis=1, keepdims=True)
        lam, V = np.linalg.eigh(C)
        self.min_eig_ratio = lam.min() / lam.max()
        lam = np.clip(lam, 0.0, None)
        self.S = V * np.sqrt(lam)

    def sample_phase(self, rng, D_over_r0, n):
        z = rng.standard_normal((self.n, n))
        return D_over_r0 ** (5 / 6) * (self.S @ z)          # (pixels, n)

    def eta(self, phi, remove_tilt=False):
        """phi: (pixels, n) phase samples -> n coupling efficiencies."""
        if remove_tilt:
            phi = phi - self.G @ (self.G_pinv @ phi)
        s = (self.mode @ np.exp(1j * phi)) * self.dx ** 2
        return np.abs(s) ** 2 / self.norm


def coupling_monte_carlo(pc, D_over_r0, n_samples, rng, batch=500):
    """Samples of eta with and without tip/tilt removal."""
    raw, tt = [], []
    left = n_samples
    while left > 0:
        m = min(batch, left)
        phi = pc.sample_phase(rng, D_over_r0, m)
        raw.append(pc.eta(phi))
        tt.append(pc.eta(phi, remove_tilt=True))
        left -= m
    return np.concatenate(raw), np.concatenate(tt)
