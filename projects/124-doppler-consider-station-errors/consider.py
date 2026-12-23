# Astron Built this AP
# Project 124 | Kalman filtering and sensor fusion | Schmidt consider filter for station-location errors in Doppler navigation
# Author: Aditya (aditya-astron)
# Date: 2026-12-23 IST
"""
Deep-space Doppler navigation with station-location and troposphere errors
carried as consider parameters.

Far-field Hamilton-Melbourne geometry (geocentric, spacecraft at right
ascension alpha and declination dec, station at spin radius r_s, height z
above the equator, east longitude lam, Earth angle omega t):

    rho     = r - r_s cos(dec) cos(h) - z sin(dec)        h = omega t + lam - alpha
    rhodot  = rdot + omega r_s cos(dec) sin(h)

Doppler sees dec only through r_s cos(dec), and alpha only through
lam - alpha. A spin-radius error is therefore indistinguishable from a
declination error,  d(dec) = -d(r_s) / (r_s tan dec), and a longitude error
from a right-ascension error, d(alpha) = -d(lam). Those parameters cannot be
estimated from a single spacecraft, so they are "considered": not updated,
but their uncertainty is carried in the covariance (Schmidt-Kalman).

Estimated state  x = [rdot, a, alpha, dec]
    rdot  geocentric range rate after the known trajectory is removed (m/s)
    a     unmodelled radial acceleration, first-order Gauss-Markov (m/s^2)
    alpha, dec  angular position corrections (rad)
Consider set     c = [d r_s (m), d lam (rad), zenith troposphere error (m)]

Three filters share one interface and differ only in the gain:
    naive      ignores c altogether (what you get by just leaving it out)
    schmidt    optimal gain given that c is not updated; carries P_xc
    augmented  full Kalman filter over [x, c]
For any gain sequence the true error covariance of [x_err, c] is propagated
exactly by `true_covariance`, which is how a filter's honesty is judged.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

OMEGA = 7.2921150e-5          # Earth rotation rate, rad/s
AU = 1.495978707e11           # m

NX, NC = 4, 3                 # estimated / consider dimensions


@dataclass
class Scenario:
    # Station roughly at DSS-14 (Goldstone 70 m): spin radius, z-height, east longitude
    r_s: float = 5203.997e3
    z: float = 3677.052e3
    lam: float = math.radians(243.1105)
    # Spacecraft direction and distance
    alpha: float = 0.0
    dec: float = math.radians(20.0)
    distance: float = 1.5 * AU
    # Tracking
    dt: float = 600.0              # sample spacing, s
    sigma_dop: float = 0.05e-3     # 60 s X-band Doppler noise, m/s
    el_mask: float = math.radians(10.0)
    days: float = 7.0
    # Unmodelled acceleration: stationary sigma and correlation time
    sigma_a: float = 1.0e-9        # m/s^2
    tau_a: float = 2.0 * 86400.0   # s
    # Prior on the estimated state
    sigma_rdot0: float = 1.0       # m/s
    sigma_ang0: float = 1.0e-5     # rad (about 2 arcsec)
    sigma_a0: float = None         # prior sigma of a; None -> stationary sigma_a
    # Consider parameter sigmas
    sigma_rs: float = 0.5          # m
    sigma_lam: float = 0.5 / 5203.997e3   # 0.5 m of arc at the spin radius
    sigma_trop: float = 0.04       # m zenith wet delay
    consider_on: tuple = (True, True, True)

    # ---- geometry -------------------------------------------------------
    def hour_angle(self, t):
        return OMEGA * t + self.lam - self.alpha

    def sin_el(self, t):
        """Elevation from the station's geocentric zenith (spherical Earth)."""
        rr = math.hypot(self.r_s, self.z)
        h = self.hour_angle(t)
        return (self.r_s * math.cos(self.dec) * np.cos(h) + self.z * math.sin(self.dec)) / rr

    def visible(self, t):
        return self.sin_el(t) > math.sin(self.el_mask)

    def sample_times(self):
        t = np.arange(0.0, self.days * 86400.0 + 1e-9, self.dt)
        return t[self.visible(t)]

    # ---- linear measurement model --------------------------------------
    def partials(self, t):
        """H (estimated) and Hc (consider) rows of the Doppler observable."""
        h = self.hour_angle(t)
        cd, sd = math.cos(self.dec), math.sin(self.dec)
        H = np.array([1.0, 0.0,
                      -OMEGA * self.r_s * cd * math.cos(h),     # d/d alpha
                      -OMEGA * self.r_s * sd * math.sin(h)])    # d/d dec
        # Troposphere: range gets zenith * m(el), m = 1/sin(el); Doppler gets its rate
        rr = math.hypot(self.r_s, self.z)
        s = (self.r_s * cd * math.cos(h) + self.z * sd) / rr
        sdot = -OMEGA * self.r_s * cd * math.sin(h) / rr
        Hc = np.array([OMEGA * cd * math.sin(h),                # d/d r_s
                       OMEGA * self.r_s * cd * math.cos(h),     # d/d lam
                       -sdot / s ** 2])                         # d/d zenith delay
        Hc = Hc * np.array(self.consider_on, dtype=float)
        return H, Hc

    def P0(self):
        sa0 = self.sigma_a if self.sigma_a0 is None else self.sigma_a0
        return np.diag([self.sigma_rdot0 ** 2, sa0 ** 2,
                        self.sigma_ang0 ** 2, self.sigma_ang0 ** 2])

    def Pcc(self):
        on = np.array(self.consider_on, dtype=float)
        return np.diag(on * np.array([self.sigma_rs, self.sigma_lam, self.sigma_trop]) ** 2)

    def transition(self, dt):
        return gm_transition(dt, self.sigma_a, self.tau_a)


def gm_transition(dt, sigma_a, tau):
    """Phi and Q over dt for [rdot, a, alpha, dec] with a first-order Gauss-Markov a.

    Continuous model: rdot' = a, a' = -a/tau + w, E[w w] = q delta, q = 2 sigma_a^2 / tau
    so the stationary variance of a is sigma_a^2. Q by Van Loan's matrix exponential.
    """
    beta = 1.0 / tau
    F = np.array([[0.0, 1.0], [0.0, -beta]])
    Gq = np.array([[0.0, 0.0], [0.0, 2.0 * sigma_a ** 2 / tau]])
    M = np.zeros((4, 4))
    M[:2, :2] = -F
    M[:2, 2:] = Gq
    M[2:, 2:] = F.T
    E = expm(M * dt)
    phi2 = E[2:, 2:].T
    Q2 = phi2 @ E[:2, 2:]
    Q2 = 0.5 * (Q2 + Q2.T)
    Phi = np.eye(NX)
    Phi[:2, :2] = phi2
    Q = np.zeros((NX, NX))
    Q[:2, :2] = Q2
    return Phi, Q


def gm_Q_closed_form(dt, sigma_a, tau):
    """Integrated Ornstein-Uhlenbeck increment covariance (for checking Van Loan)."""
    b = 1.0 / tau
    q = 2.0 * sigma_a ** 2 / tau
    e = math.exp(-b * dt)
    x = b * dt
    if x < 1e-2:   # the bracket cancels to O(x^3): use its series
        g = x ** 3 / 3 - x ** 4 / 4 + 7 * x ** 5 / 60 - x ** 6 / 24 + 31 * x ** 7 / 2520
    else:
        g = x - 2.0 * (1.0 - e) + (1.0 - e * e) / 2.0
    qvv = q / b ** 3 * g
    qva = q / (2.0 * b ** 2) * (1.0 - e) ** 2
    qaa = q / (2.0 * b) * (1.0 - e * e)
    return np.array([[qvv, qva], [qva, qaa]])


# ---------------------------------------------------------------------------
# Filters. Each run returns its gain history (deterministic: linear Gaussian
# problem, gains do not depend on the data) and its own reported covariance.
# ---------------------------------------------------------------------------

def _steps(sc):
    """Yield (dt since previous sample, H, Hc) for every tracking sample."""
    t_prev = 0.0
    for t in sc.sample_times():
        H, Hc = sc.partials(t)
        yield t - t_prev, H, Hc, t
        t_prev = t


def run_filter(sc, kind, record=None):
    """Covariance pass of one filter. Returns gains [(t, K, dt)] and final reported P.

    kind: 'naive', 'schmidt' or 'augmented'.  K has NX rows for naive/schmidt and
    NX + NC rows for augmented (the c part is the c update).
    For 'naive' P is NX x NX. For the other two it is the full (NX+NC) square
    covariance (Schmidt keeps Pcc fixed; augmented updates it).
    """
    R = sc.sigma_dop ** 2
    n = NX + NC
    if kind == "naive":
        P = sc.P0().copy()
    else:
        P = np.zeros((n, n))
        P[:NX, :NX] = sc.P0()
        P[NX:, NX:] = sc.Pcc()
    gains = []
    cache = {}
    for dt, H, Hc, t in _steps(sc):
        if dt not in cache:
            cache[dt] = sc.transition(dt)
        Phi, Q = cache[dt]
        if kind == "naive":
            P = Phi @ P @ Phi.T + Q
            S = H @ P @ H + R
            K = P @ H / S
            IKH = np.eye(NX) - np.outer(K, H)
            P = IKH @ P @ IKH.T + np.outer(K, K) * R      # Joseph form
        else:
            Phif = np.eye(n)
            Phif[:NX, :NX] = Phi
            Qf = np.zeros((n, n))
            Qf[:NX, :NX] = Q
            P = Phif @ P @ Phif.T + Qf
            Hf = np.concatenate([H, Hc])
            S = Hf @ P @ Hf + R
            K = P @ Hf / S
            if kind == "schmidt":
                K[NX:] = 0.0                               # consider: never updated
            elif kind != "augmented":
                raise ValueError(kind)
            IKH = np.eye(n) - np.outer(K, Hf)
            P = IKH @ P @ IKH.T + np.outer(K, K) * R      # Joseph: valid for any gain
            K = K if kind == "augmented" else K[:NX]
        P = 0.5 * (P + P.T)
        gains.append((t, K, dt))
        if record is not None:
            record.append((t, P.copy()))
    return gains, P


def true_covariance(sc, gains, record=None):
    """Exact error covariance of [x_hat - x, c] for an x-only gain sequence.

    e+ = (I - K H) e- + K Hc c + K v ,   e- = Phi e+ - w ,   c constant.
    """
    n = NX + NC
    R = sc.sigma_dop ** 2
    P = np.zeros((n, n))
    P[:NX, :NX] = sc.P0()
    P[NX:, NX:] = sc.Pcc()
    cache = {}
    for (t, K, dt) in gains:
        if dt not in cache:
            cache[dt] = sc.transition(dt)
        Phi, Q = cache[dt]
        Phif = np.eye(n)
        Phif[:NX, :NX] = Phi
        P = Phif @ P @ Phif.T
        P[:NX, :NX] += Q
        H, Hc = sc.partials(t)
        A = np.eye(n)
        A[:NX, :NX] -= np.outer(K, H)
        A[:NX, NX:] = np.outer(K, Hc)
        P = A @ P @ A.T
        P[:NX, :NX] += np.outer(K, K) * R
        P = 0.5 * (P + P.T)
        if record is not None:
            record.append((t, P.copy()))
    return P


def monte_carlo(sc, runs, seed=1):
    """Run the three filters on simulated data. Returns final errors per filter (runs x NX).

    The filters are run in measurement form (x_hat updated from residuals y - H x_hat)
    with their precomputed gains, vectorised over runs.
    """
    rng = np.random.default_rng(seed)
    gains = {k: run_filter(sc, k)[0] for k in ("naive", "schmidt", "augmented")}
    L0 = np.linalg.cholesky(sc.P0())
    x = rng.standard_normal((runs, NX)) @ L0.T                # truth deviation
    c = rng.standard_normal((runs, NC)) * np.sqrt(np.diag(sc.Pcc()))
    xh = {k: np.zeros((runs, NX)) for k in gains}
    ch = np.zeros((runs, NC))                                  # augmented c estimate
    cache = {}
    steps = list(_steps(sc))
    for i, (dt, H, Hc, t) in enumerate(steps):
        if dt not in cache:
            Phi, Q = sc.transition(dt)
            Lq = np.linalg.cholesky(Q[:2, :2] + 1e-300 * np.eye(2))
            cache[dt] = (Phi, Lq)
        Phi, Lq = cache[dt]
        w = rng.standard_normal((runs, 2)) @ Lq.T
        x = x @ Phi.T
        x[:, :2] += w
        y = x @ H + c @ Hc + sc.sigma_dop * rng.standard_normal(runs)
        for k in xh:
            K = gains[k][i][1]
            xh[k] = xh[k] @ Phi.T
            if k == "augmented":
                r = y - xh[k] @ H - ch @ Hc
                xh[k] += np.outer(r, K[:NX])
                ch += np.outer(r, K[NX:])
            else:
                r = y - xh[k] @ H
                xh[k] += np.outer(r, K)
    return {k: xh[k] - x for k in xh}


# ---------------------------------------------------------------------------
# Batch forms (no process noise), used as independent checks of the filters
# ---------------------------------------------------------------------------

def batch_matrices(sc):
    """Stacked partials mapped to the final epoch (Q = 0, so x_k = Phi(t_k, t_f) x_f)."""
    times = sc.sample_times()
    tf = times[-1]
    Hs, Hcs = [], []
    for t in times:
        H, Hc = sc.partials(t)
        Phi_back, _ = sc.transition(t - tf)        # exact inverse map, deterministic part
        Hs.append(H @ Phi_back)
        Hcs.append(Hc)
    return np.array(Hs), np.array(Hcs), tf


def batch_consider(sc, prior=True):
    """Weighted least squares on x with the classical consider covariance.

    Returns (P_noise, S, P_consider) with S = -P H^T W Hc the sensitivity of the
    estimate to c and P_consider = P + S Pcc S^T. prior=False drops the a-priori
    information (needs a full-rank H).
    """
    Hs, Hcs, tf = batch_matrices(sc)
    W = 1.0 / sc.sigma_dop ** 2
    info = W * Hs.T @ Hs
    if prior:
        Phi_f, _ = sc.transition(tf)                # P0 at t=0 mapped to tf
        P0f = Phi_f @ sc.P0() @ Phi_f.T
        info = info + np.linalg.inv(P0f)
    P = np.linalg.inv(info)
    S = P @ (W * Hs.T @ Hcs)
    return P, S, P + S @ sc.Pcc() @ S.T


def batch_augmented(sc):
    """Generalised least squares with the consider part folded into the noise.

    Equivalent to the x-block of the joint estimate of [x, c] with prior Pcc.
    """
    Hs, Hcs, tf = batch_matrices(sc)
    Rn = sc.sigma_dop ** 2 * np.eye(len(Hs)) + Hcs @ sc.Pcc() @ Hcs.T
    Phi_f, _ = sc.transition(tf)
    P0f = Phi_f @ sc.P0() @ Phi_f.T
    info = Hs.T @ np.linalg.solve(Rn, Hs) + np.linalg.inv(P0f)
    return np.linalg.inv(info)


# ---------------------------------------------------------------------------
# Nonlinear Hamilton-Melbourne fit (independent of every linearisation above)
# ---------------------------------------------------------------------------

def hm_doppler(t, rdot, alpha, dec, r_s, lam):
    return rdot + OMEGA * r_s * math.cos(dec) * np.sin(OMEGA * t + lam - alpha)


def hm_fit(t, y, r_s, lam, p0, iters=50):
    """Gauss-Newton on [rdot, alpha, dec] with the station fixed at (r_s, lam)."""
    p = np.array(p0, dtype=float)
    for _ in range(iters):
        rdot, alpha, dec = p
        h = OMEGA * t + lam - alpha
        r = y - hm_doppler(t, rdot, alpha, dec, r_s, lam)
        J = np.column_stack([np.ones_like(t),
                             -OMEGA * r_s * math.cos(dec) * np.cos(h),
                             -OMEGA * r_s * math.sin(dec) * np.sin(h)])
        dp = np.linalg.lstsq(J, r, rcond=None)[0]
        p += dp
        if np.max(np.abs(dp / np.array([1e-3, 1e-12, 1e-12]))) < 1e-6:
            break
    return p
