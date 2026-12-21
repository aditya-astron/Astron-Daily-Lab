# Astron Built this AP
# Project 119 | Navigation | LAMBDA integer ambiguity resolution for formation-flying GPS
# Author: Aditya (aditya-astron)
# Date: 2026-12-21 IST
"""Checks for lambda_ils.py and gnss_model.py. Run: python3 -m pytest -q"""
import itertools
import math
import numpy as np
import pytest
from scipy.stats import norm
import gnss_model as g
import lambda_ils as lam


def random_cov(n, rng, scale=0.3, corr=0.95):
    """SPD matrix with strong correlations, like a short-window float solution."""
    A = rng.standard_normal((n, n))
    U, _ = np.linalg.qr(A)
    ev = scale ** 2 * np.geomspace(1.0, (1 - corr) ** 2, n)
    return U @ np.diag(ev[::-1] * 10) @ U.T


def brute_force_ils(ahat, Q, width):
    Qi = np.linalg.inv(Q)
    base = np.rint(ahat)
    best = []
    for d in itertools.product(range(-width, width + 1), repeat=len(ahat)):
        z = base + np.array(d)
        e = z - ahat
        best.append((e @ Qi @ e, tuple(z)))
    best.sort()
    return best[:2]


def test_ldl_reconstructs():
    rng = np.random.default_rng(1)
    Q = random_cov(7, rng)
    L, D = lam.ldl(Q)
    assert np.allclose(np.diag(L), 1.0)
    assert np.allclose(np.triu(L, 1), 0.0)
    assert np.allclose(L.T @ np.diag(D) @ L, Q, atol=1e-12)


def test_decorrelation_unimodular_and_consistent():
    rng = np.random.default_rng(2)
    for _ in range(10):
        Q = random_cov(8, rng)
        Z, L, D = lam.decorrelate(Q)
        assert np.array_equal(Z, np.rint(Z))
        assert abs(abs(np.linalg.det(Z)) - 1.0) < 1e-9
        assert np.allclose(np.linalg.inv(Z), np.rint(np.linalg.inv(Z)), atol=1e-9)
        Qz = Z.T @ Q @ Z
        assert np.allclose(L.T @ np.diag(D) @ L, Qz, rtol=1e-9, atol=1e-12)
        # ADOP (volume) invariant, conditional variances flattened
        assert lam.adop(Qz) == pytest.approx(lam.adop(Q), rel=1e-9)
        assert np.all(np.abs(np.tril(L, -1)) <= 0.5 + 1e-12)
        assert lam.success_bootstrap(D) >= lam.success_bootstrap(lam.ldl(Q)[1])


def test_search_matches_brute_force_best_two():
    rng = np.random.default_rng(3)
    for trial in range(12):
        n = 4
        Q = random_cov(n, rng, scale=0.6)
        ahat = rng.uniform(-3, 3, n)
        cand, sq, _ = lam.lambda_ils(ahat, Q, 2)
        ref = brute_force_ils(ahat, Q, width=4)
        assert tuple(cand[:, 0]) == ref[0][1]
        assert sq[0] == pytest.approx(ref[0][0], rel=1e-9, abs=1e-12)
        assert sq[1] == pytest.approx(ref[1][0], rel=1e-9, abs=1e-12)


def test_large_integers_recovered():
    rng = np.random.default_rng(4)
    Q = random_cov(10, rng, scale=0.05)
    a = rng.integers(-5_000_000, 5_000_000, 10).astype(float)
    ahat = a + np.linalg.cholesky(Q) @ rng.standard_normal(10) * 0.2
    cand, _, _ = lam.lambda_ils(ahat, Q, 2)
    assert np.array_equal(cand[:, 0], a)


def test_scalar_bounds_are_exact():
    # n = 1: ILS is rounding; the bootstrap rate and the ADOP bound both
    # reduce to 2 Phi(1 / 2 sigma) - 1.
    for s in (0.1, 0.3, 0.7):
        exact = 2 * norm.cdf(0.5 / s) - 1
        assert lam.success_bootstrap(np.array([s * s])) == pytest.approx(exact, rel=1e-12)
        assert lam.success_ils_upper(np.array([[s * s]])) == pytest.approx(exact, rel=1e-10)


def test_success_rates_monte_carlo():
    rng = np.random.default_rng(5)
    Q = random_cov(6, rng, scale=0.5)
    Z, L, D = lam.decorrelate(Q)
    C = np.linalg.cholesky(Z.T @ Q @ Z)
    n_mc = 20000
    ok_b = ok_i = 0
    for _ in range(n_mc):
        z = C @ rng.standard_normal(6)
        ok_b += not np.any(lam.bootstrap(z, L, D))
        ok_i += not np.any(lam.search(z, L, D, 1)[0][:, 0])
    pb = lam.success_bootstrap(D)
    sig = math.sqrt(pb * (1 - pb) / n_mc)
    assert abs(ok_b / n_mc - pb) < 4 * sig
    assert ok_i / n_mc >= pb - 4 * sig                 # bootstrap is a lower bound
    assert ok_i / n_mc <= lam.success_ils_upper(Q) + 4 * sig


def test_dd_covariance_from_differencing():
    sigma = 0.004
    n = 6
    Dm = np.hstack([-np.ones((n - 1, 1)), np.eye(n - 1)])     # DD vs satellite 0
    Csd = 2 * sigma ** 2 * np.eye(n)                           # between-receiver SD
    assert np.allclose(Dm @ Csd @ Dm.T, g.dd_cov(n - 1, sigma))


def test_reduced_normals_equal_full_inverse():
    t = np.arange(0, 60, 10.0)
    u, vis, _ = g.track(t)
    K = u.shape[1]
    M = u.shape[0] - 1
    freqs = (g.LAMBDA_L1,)
    blocks = [g.epoch_blocks(u[:, k], 0.5, 0.002, freqs, vis[:, k]) for k in range(K)]
    nb = 3 * K
    Nfull = np.zeros((nb + M, nb + M))
    for k, (A_b, A_a, W) in enumerate(blocks):
        A = np.zeros((A_b.shape[0], nb + M))
        A[:, 3 * k:3 * k + 3] = A_b
        A[:, nb:] = A_a
        Nfull += A.T @ W @ A
    Qa_full = np.linalg.inv(Nfull)[nb:, nb:]
    Qa_red = np.linalg.inv(g.float_normals(u, 0.5, 0.002, freqs, vis))
    assert np.allclose(Qa_full, Qa_red, rtol=1e-8, atol=1e-12)


def test_noise_free_solution_is_exact():
    rng = np.random.default_rng(6)
    t = np.arange(0, 40, 10.0)
    u, vis, _ = g.track(t)
    K, M = u.shape[1], u.shape[0] - 1
    b = rng.normal(0, 300, (K, 3))
    N = rng.integers(-10 ** 6, 10 ** 6, 2 * M).astype(float)
    a_f, b_f, _, blocks = g.simulate_and_solve(u, b, N, 1e-12, 1e-15, rng, vis=vis)
    assert np.allclose(a_f, N, atol=1e-6)
    assert np.allclose(b_f, b, atol=1e-6)
    assert np.allclose(g.fixed_baselines(blocks, N), b, atol=1e-6)


def test_geometry_sanity():
    # GPS period is half a sidereal day; chief sees a realistic satellite count
    n = math.sqrt(g.MU / g.R_GPS ** 3)
    assert 2 * math.pi / n / 3600 == pytest.approx(11.967, abs=0.01)
    r = g.gps_positions(np.array([0.0, 1000.0]))
    assert np.allclose(np.linalg.norm(r, axis=-1), g.R_GPS)
    u, vis, el = g.track(np.arange(0, 600, 10.0))
    assert 6 <= u.shape[0] <= 12
    assert np.all(el[vis] > 10.0)
    assert np.all(vis[0])
