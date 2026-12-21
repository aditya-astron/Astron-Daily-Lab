# Astron Built this AP
# Project 119 | Navigation | LAMBDA integer ambiguity resolution for formation-flying GPS
# Author: Aditya (aditya-astron)
# Date: 2026-12-21 IST
"""
Double-difference (DD) GPS model for two spacecraft flying in formation.

Geometry: a Walker 30/6/1 stand-in for the ~31-satellite GPS constellation
(circular, 26 559.7 km, 55 deg) and a chief in a 500 km, 51.6 deg circular
orbit. With a 10 deg mask the chief sees 6-12 satellites, median 8. The
baseline is short (< few km), so both receivers see the same line-of-sight
unit vectors and differential ionosphere, troposphere and clock errors cancel
in the double differences.

DD observables for satellite j against reference r, baseline b (deputy
minus chief), per epoch k:

    P_f,j  = -(u_j - u_r) . b_k                 + e      (code, m)
    Phi_f,j = -(u_j - u_r) . b_k + lambda_f N_f,j + eps  (phase, m)

b_k is re-estimated every epoch (kinematic: the deputy moves); the DD
integers N are constant while lock is kept. Undifferenced noise sigma per
receiver gives DD covariance 2 sigma^2 (I + 1 1^T).

Tracking: the ambiguity vector covers the satellites in view at the start of
the window. Each contributes rows only while above the mask; satellites that
rise later are left out of the batch. The reference satellite is the one that
stays in view longest and must remain visible for the whole window.
"""
import numpy as np

MU = 3.986004418e14
C = 299_792_458.0
LAMBDA_L1 = C / 1575.42e6
LAMBDA_L2 = C / 1227.60e6
R_GPS = 26_559.7e3
R_EARTH = 6_378.137e3


def circular_orbit(r, inc, raan, u0, t):
    """Inertial position (len(t) x 3) on a circular orbit."""
    n = np.sqrt(MU / r ** 3)
    u = u0 + n * np.asarray(t)
    cu, su = np.cos(u), np.sin(u)
    cO, sO, ci, si = np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc)
    x = r * (cO * cu - sO * su * ci)
    y = r * (sO * cu + cO * su * ci)
    z = r * (su * si)
    return np.stack([x, y, z], axis=-1)


def gps_positions(t, T=30, P=6, F=1):
    """Walker T/P/F constellation, shape (T, len(t), 3)."""
    S = T // P
    sats = []
    for p in range(P):
        for k in range(S):
            sats.append(circular_orbit(R_GPS, np.radians(55.0), np.radians(360.0 / P * p),
                                       np.radians(360.0 / S * k + 360.0 * F / T * p), t))
    return np.array(sats)


def chief_position(t, alt=500e3, inc=51.6, raan=30.0, u0=10.0):
    return circular_orbit(R_EARTH + alt, np.radians(inc), np.radians(raan), np.radians(u0), t)


def elevations(t, **chief_kw):
    """Unit line-of-sight vectors (nsat, len(t), 3) and elevations above the
    chief's local horizontal (deg)."""
    rc = chief_position(t, **chief_kw)
    los = gps_positions(t)[...] - rc[None]
    u = los / np.linalg.norm(los, axis=-1, keepdims=True)
    up = rc / np.linalg.norm(rc, axis=-1, keepdims=True)
    el = np.degrees(np.arcsin(np.einsum('skx,kx->sk', u, up)))
    return u, el


def track(t, mask_deg=10.0, **chief_kw):
    """Satellites in view at t[0], reference first.

    Returns u (nsat, K, 3), vis (nsat, K) bool, elev (nsat, K). The window is
    cut where the reference sets."""
    u, el = elevations(t, **chief_kw)
    vis = el > mask_deg
    first = np.where(vis[:, 0])[0]
    # epochs of continuous visibility from t0
    run = np.array([np.argmin(np.append(vis[s], False)) for s in first])
    order = first[np.argsort(-run)]
    K = run.max()
    u, vis, el = u[order, :K], vis[order, :K], el[order, :K]
    # a satellite that set does not come back inside the window
    vis = np.cumprod(vis, axis=1).astype(bool)
    # keep at least 4 double differences per epoch
    ok = vis.sum(axis=0) >= 5
    K = np.argmin(np.append(ok, False))
    return u[:, :K], vis[:, :K], el[:, :K]


def dd_design(u_k):
    """G (m x 3) for one epoch: DD range = G b with G_j = -(u_j - u_r)."""
    return -(u_k[1:] - u_k[0])


def dd_cov(m, sigma):
    return 2.0 * sigma ** 2 * (np.eye(m) + np.ones((m, m)))


def epoch_blocks(u_k, sig_code, sig_phase, freqs=(LAMBDA_L1, LAMBDA_L2), vis_k=None):
    """Design for one epoch. Unknowns: b (3) then ambiguities (cycles), one
    block of M = nsat - 1 per frequency; rows exist only for visible
    satellites (m of them). Returns A_b, A_a, W."""
    M = u_k.shape[0] - 1
    idx = np.arange(M) if vis_k is None else np.where(vis_k[1:])[0]
    G = dd_design(u_k)[idx]
    m = len(idx)
    nf = len(freqs)
    A_b = np.vstack([G] * (2 * nf))
    A_a = np.zeros((2 * nf * m, nf * M))
    for f, lam in enumerate(freqs):
        A_a[(nf + f) * m + np.arange(m), f * M + idx] = lam
    Wc = np.linalg.inv(dd_cov(m, sig_code))
    Wp = np.linalg.inv(dd_cov(m, sig_phase))
    W = np.zeros((2 * nf * m, 2 * nf * m))
    for f in range(nf):
        W[f * m:(f + 1) * m, f * m:(f + 1) * m] = Wc
        W[(nf + f) * m:(nf + f + 1) * m, (nf + f) * m:(nf + f + 1) * m] = Wp
    return A_b, A_a, W


def float_normals(u, sig_code, sig_phase, freqs=(LAMBDA_L1, LAMBDA_L2), vis=None):
    """Reduced normal matrix of the ambiguities over all epochs, with the
    per-epoch baselines eliminated (Schur complement). u: (nsat, K, 3)."""
    N = None
    for k in range(u.shape[1]):
        A_b, A_a, W = epoch_blocks(u[:, k], sig_code, sig_phase, freqs,
                                   None if vis is None else vis[:, k])
        Nbb = A_b.T @ W @ A_b
        Nba = A_b.T @ W @ A_a
        Nk = A_a.T @ W @ A_a - Nba.T @ np.linalg.solve(Nbb, Nba)
        N = Nk if N is None else N + Nk
    return N


def simulate_and_solve(u, b_true, N_true, sig_code, sig_phase, rng,
                       freqs=(LAMBDA_L1, LAMBDA_L2), vis=None):
    """Generate noisy DD observations and solve the full float problem
    (baselines + ambiguities) by weighted least squares.
    Returns float ambiguities, float baselines (K x 3), and the epoch
    blocks for later fixed-baseline computation."""
    K = u.shape[1]
    Naa = 0.0
    naa = 0.0
    store = []
    for k in range(K):
        A_b, A_a, W = epoch_blocks(u[:, k], sig_code, sig_phase, freqs,
                                   None if vis is None else vis[:, k])
        m = A_b.shape[0] // (2 * len(freqs))
        nf = len(freqs)
        Lc = np.linalg.cholesky(dd_cov(m, sig_code))
        Lp = np.linalg.cholesky(dd_cov(m, sig_phase))
        noise = np.concatenate([Lc @ rng.standard_normal(m) for _ in range(nf)] +
                               [Lp @ rng.standard_normal(m) for _ in range(nf)])
        y = A_b @ b_true[k] + A_a @ N_true + noise
        Nbb = A_b.T @ W @ A_b
        Nba = A_b.T @ W @ A_a
        nb = A_b.T @ W @ y
        Naa = Naa + A_a.T @ W @ A_a - Nba.T @ np.linalg.solve(Nbb, Nba)
        naa = naa + A_a.T @ W @ y - Nba.T @ np.linalg.solve(Nbb, nb)
        store.append((A_b, A_a, W, y, Nbb))
    a_float = np.linalg.solve(Naa, naa)
    b_float = np.array([np.linalg.solve(Nbb, A_b.T @ W @ (y - A_a @ a_float))
                        for A_b, A_a, W, y, Nbb in store])
    return a_float, b_float, Naa, store


def fixed_baselines(blocks, a_fix):
    """Baselines with ambiguities held at integers: b = Nbb^-1 A_b^T W (y - A_a a)."""
    return np.array([np.linalg.solve(Nbb, A_b.T @ W @ (y - A_a @ a_fix))
                     for A_b, A_a, W, y, Nbb in blocks])
