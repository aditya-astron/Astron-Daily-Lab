# Astron Built this AP
# Project 129 | Navigation | Photon-limited X-ray pulsar TOA estimation
# Author: Aditya (aditya-astron)
# Date: 2026-12-27 IST
#
# Verification: profile algebra against quadrature and finite differences, the
# Fisher integral against its von Mises closed form, the event sampler against
# the profile CDF, the FFT likelihood against brute force, ML efficiency by
# Monte Carlo, the saddle-point lock probability against direct simulation,
# and the joint phase/frequency Fisher structure.

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import iv
from scipy.stats import kstest
from xnav import (Profile, fisher_rate, crlb_phase, crlb_range, fisher_binned,
                  loglike_grid, mle_phase, mle_phase_freq, mle_binned, wrap,
                  secondary_offsets, lock_probability, lock_probability_gauss,
                  C_LIGHT)

CRAB = Profile(1000.0, 2000.0, [(0.6, 0.0, 100.0), (0.4, 0.40, 60.0)], 29.6)


def test_derivatives_and_cumulative():
    phi = np.linspace(-0.3, 1.2, 37)
    h = 1e-6
    lam, d1, d2 = CRAB.derivs(phi)
    assert np.allclose(lam, CRAB.rate(phi), rtol=1e-14)
    fd1 = (CRAB.rate(phi + h) - CRAB.rate(phi - h)) / (2 * h)
    fd2 = (CRAB.rate(phi + h) - 2 * lam + CRAB.rate(phi - h)) / h**2
    assert np.allclose(d1, fd1, rtol=1e-6, atol=1e-3 * np.abs(d1).max() * 1e-3)
    assert np.allclose(d2, fd2, rtol=1e-3, atol=1e-6 * np.abs(d2).max())
    for x in (0.013, 0.37, 0.71, 1.0):
        ref = quad(CRAB.rate, 0.0, x, points=[0.0, 0.4], limit=400, epsabs=1e-10)[0]
        assert CRAB.cumulative(x) == pytest.approx(ref, rel=1e-11)
    assert CRAB.cumulative(1.0) == pytest.approx(CRAB.total_rate, rel=1e-13)


def test_fisher_closed_form():
    # one von Mises peak, no background: J = alpha (2 pi)^2 kappa I1/I0
    for k in (2.0, 20.0, 150.0):
        p = Profile(10.0, 0.0, [(1.0, 0.27, k)])
        ref = 10.0 * (2 * np.pi) ** 2 * k * iv(1, k) / iv(0, k)
        assert fisher_rate(p) == pytest.approx(ref, rel=1e-12)
    # the trapezoid rule is already converged on the default grid
    assert fisher_rate(CRAB, 1 << 14) == pytest.approx(fisher_rate(CRAB), rel=1e-12)
    # hand check of the range figure of merit c / (f sqrt(T J))
    J = fisher_rate(CRAB)
    assert crlb_range(CRAB, 100.0) == pytest.approx(C_LIGHT / (29.6 * np.sqrt(100 * J)))


def test_binned_fisher_limits():
    J = fisher_rate(CRAB)
    assert fisher_binned(CRAB, 1.0, 1) == pytest.approx(0.0, abs=1e-6)
    prev = 0.0
    for b in (8, 32, 128, 1024):
        f = fisher_binned(CRAB, 1.0, b, 0.3)
        assert prev < f < J          # binning loses information, finer loses less
        prev = f
    assert prev / J == pytest.approx(1.0, abs=5e-4)
    # the loss shrinks as 1/bins^2 (midpoint-rule error of the bin integrals)
    loss = [1 - fisher_binned(CRAB, 1.0, b, 0.3) / J for b in (256, 1024)]
    assert loss[0] / loss[1] == pytest.approx(16.0, rel=0.02)
    assert fisher_binned(CRAB, 7.0, 64, 0.1) == pytest.approx(7 * fisher_binned(CRAB, 1.0, 64, 0.1))


def test_sampler_matches_profile():
    rng = np.random.default_rng(1)
    t, phi = CRAB.sample(5.0, rng)
    n = len(phi)
    assert abs(n - 15000) < 4 * np.sqrt(15000)
    assert t.min() >= 0 and t.max() < 5.0
    p = kstest(phi, lambda x: CRAB.cumulative(x) / CRAB.total_rate).pvalue
    assert p > 1e-3
    # a phase offset and a frequency error shift the folded phase by d + nu t
    rng = np.random.default_rng(1)
    t2, phi2 = CRAB.sample(5.0, rng, delta=0.1, nu=0.02)
    assert np.allclose(t2, t)
    assert np.allclose(wrap(phi2 - phi - 0.1 - 0.02 * t), 0.0, atol=1e-12)


def test_grid_loglike_matches_brute_force():
    m = 512
    rng = np.random.default_rng(2)
    phi = (rng.integers(0, m, 300) + 0.5) / m      # on bin centres: exact
    grid, ll = loglike_grid(phi, CRAB, m)
    brute = np.array([np.sum(np.log(CRAB.rate(phi - d))) for d in grid])
    assert np.allclose(ll, brute, rtol=1e-12, atol=1e-9)


def test_mle_is_stationary_and_efficient():
    rng = np.random.default_rng(3)
    T = 1.0
    errs = []
    for k in range(600):
        d = rng.uniform(-0.5, 0.5)
        _, phi = CRAB.sample(T, rng, delta=d)
        dh = mle_phase(phi, CRAB)
        if k < 5:
            lam, d1, _ = CRAB.derivs(phi - dh)
            assert abs(np.sum(d1 / lam)) < 1e-6 * np.sum(np.abs(d1 / lam))
        errs.append(wrap(dh - d))
    errs = np.array(errs)
    ratio = np.sqrt(np.mean(errs**2)) / crlb_phase(CRAB, T)
    assert ratio == pytest.approx(1.0, abs=0.07)      # 2 sigma of the MC is ~0.06
    assert abs(np.mean(errs)) < 3 * crlb_phase(CRAB, T) / np.sqrt(600)


def test_binned_mle_matches_binned_fisher():
    rng = np.random.default_rng(4)
    T, b = 1.0, 16
    errs, pred = [], []
    for _ in range(600):
        d = rng.uniform(-0.5, 0.5)
        _, phi = CRAB.sample(T, rng, delta=d)
        errs.append(wrap(mle_binned(phi, CRAB, T, b) - d))
        pred.append(1.0 / fisher_binned(CRAB, T, b, (d * b) % 1.0))
    assert np.sqrt(np.mean(np.square(errs)) / np.mean(pred)) == pytest.approx(1.0, abs=0.08)


def test_secondary_offsets():
    d = secondary_offsets(CRAB)
    assert np.allclose(d, [-0.4, 0.4], atol=2e-3)   # main peak onto the interpulse


def test_saddle_point_lock_probability():
    rng = np.random.default_rng(5)
    d0 = 0.4
    for T, tol in ((0.01, 0.06), (0.03, 0.15)):
        x = np.empty(40000)
        for k in range(len(x)):
            _, phi = CRAB.sample(T, rng)
            x[k] = np.sum(np.log(CRAB.rate(phi) / CRAB.rate(phi - d0)))
        mc = np.mean(x < 0) + 0.5 * np.mean(x == 0)
        assert lock_probability(CRAB, T, d0) == pytest.approx(mc, rel=tol)
        # the Gaussian tail overstates it
        assert lock_probability_gauss(CRAB, T, d0) > 1.1 * mc


def test_unknown_frequency_fisher_structure():
    rng = np.random.default_rng(6)
    T, n = 1.0, 500
    J = fisher_rate(CRAB)
    res = {}
    for centred in (False, True):
        ed, en = [], []
        for _ in range(n):
            d, nu = rng.uniform(-0.5, 0.5), rng.normal(0, 0.01)
            t, phi = CRAB.sample(T, rng, delta=d, nu=nu)
            dh, nh = mle_phase_freq(t, phi, CRAB, T, centred=centred)
            ed.append(wrap(dh - d - (0.5 * T * nu if centred else 0.0)))
            en.append(nh - nu)
        res[centred] = (np.var(ed) * T * J, np.var(en) * T**3 * J / 12)
    tol = 2.5 * np.sqrt(2 / n)
    assert res[True][0] == pytest.approx(1.0, abs=tol)
    assert res[False][0] == pytest.approx(4.0, abs=4 * tol)
    assert res[True][1] == pytest.approx(1.0, abs=tol)
    assert res[False][1] == pytest.approx(1.0, abs=tol)
