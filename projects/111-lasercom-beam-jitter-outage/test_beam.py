# Astron Built this AP
# Project 111 | Laser communication | Truncated Gaussian transmit beam under pointing jitter
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
"""Verification of the far-field pattern, the pointing statistics and the
outage optimum.

    python3 -m pytest -q test_beam.py
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j1

from beam import (best_alpha_outage, curvature, gain, gain_onaxis,
                  gain_projection, ideal_alpha, ideal_gain, klein_degnan_opt,
                  mean_gain, outage_gain, outage_gain_mainlobe, theta_quantile)

X = np.array([0.0, 0.3, 1.0, 2.5, 4.0, 7.0, 11.0, 20.0, 35.0])


def test_hankel_matches_projection_slice():
    # two independent Fraunhofer integrals: J0 Hankel form vs erf
    # projection followed by a 1D cosine transform
    for a, gm, ps in [(1.12, 0.0, 0.0), (1.07, 0.2, 0.0), (0.5, 0.1, 1.5),
                      (2.8, 0.35, 4.0), (1.5, 0.2, -6.0), (4.0, 0.0, 2.0)]:
        g1 = gain(a, gm, X, ps)
        g2 = gain_projection(a, gm, X, ps)
        assert np.max(np.abs(g1 - g2)) < 1e-13 * g1[0]
        assert abs(g1[0] - gain_onaxis(a, gm, ps)) < 1e-14


def test_klein_degnan_optimum():
    # published: alpha = 1.12, g = 0.8145 for an unobscured aperture
    a, g = klein_degnan_opt(0.0)
    assert abs(a - 1.1209) < 1e-4 and abs(g - 0.81452) < 1e-5
    # their fit alpha = 1.12 - 1.30 gamma^2 + 2.12 gamma^4 (gamma <= 0.3, good to ~0.01)
    for gm in (0.1, 0.2, 0.3):
        a, _ = klein_degnan_opt(gm)
        assert abs(a - (1.12 - 1.30 * gm**2 + 2.12 * gm**4)) < 1e-2


def test_limits():
    # wide aperture: untruncated Gaussian pattern
    assert np.max(np.abs(gain(8.0, 0.0, X[:6]) / ideal_gain(8.0, X[:6]) - 1)) < 1e-12
    # vanishing waist ratio: uniform illumination, Airy pattern times 2 alpha^2
    a = 1e-4
    airy = np.where(X > 0, 2 * j1(X) / np.where(X > 0, X, 1), 1.0) ** 2
    assert np.max(np.abs(gain(a, 0.0, X) / (2 * a**2) - airy)) < 1e-7
    # defocus sign does not matter (conjugate field)
    assert np.max(np.abs(gain(1.3, 0.2, X, 3.0) - gain(1.3, 0.2, X, -3.0))) < 1e-15


def test_curvature():
    for a, gm, ps in [(1.07, 0.2, 0.0), (1.6, 0.0, 2.5), (2.2, 0.3, 4.0)]:
        h = 1e-3
        g = gain(a, gm, np.array([0.0, h, 2 * h]), ps)
        # g(0)(1 - c h^2) + O(h^4): Richardson on two step sizes
        c1 = (1 - g[1] / g[0]) / h**2
        c2 = (1 - g[2] / g[0]) / (2 * h) ** 2
        assert abs((4 * c1 - c2) / 3 - curvature(a, gm, ps)) < 1e-6


def test_pointing_quantile():
    s, p = 1.0, 1e-3
    assert abs(theta_quantile(s, 0.0, p) - np.sqrt(-2 * np.log(p))) < 1e-12
    rng = np.random.default_rng(1)
    n = 2_000_000
    th = np.hypot(0.7 + s * rng.standard_normal(n), s * rng.standard_normal(n))
    for pp in (0.1, 0.01, 1e-3):
        frac = np.mean(th > theta_quantile(s, 0.7, pp))
        assert abs(frac - pp) < 5 * np.sqrt(pp / n)


def test_beta_fade_law():
    # untruncated Gaussian, Rayleigh pointing: P(L < l) = l^(th_d^2 / 4 sigma^2)
    rng = np.random.default_rng(2)
    s, thd = 1.0, 2.5
    th = np.hypot(rng.standard_normal(1_000_000), rng.standard_normal(1_000_000))
    L = np.exp(-2 * th**2 / thd**2)
    for l in (0.5, 0.2, 0.05):
        pp = l ** (thd**2 / (4 * s**2))
        assert abs(np.mean(L < l) - pp) < 5 * np.sqrt(pp / 1e6)


def test_ideal_rule_is_large_jitter_limit():
    # once the beam is far narrower than the aperture the truncated optimum
    # is the untruncated one: alpha = Xp / sqrt(2), pointing loss 1/e
    xs, p = 3.0, 1e-3
    a, g = best_alpha_outage(0.0, xs, 0.0, p)
    xp = theta_quantile(xs, 0.0, p)
    assert abs(a / ideal_alpha(xp) - 1) < 1e-6
    assert abs(g / gain(a, 0.0, 0.0)[0] - np.exp(-1)) < 1e-7
    assert abs(ideal_alpha(xp) - xs * np.sqrt(np.log(1 / p))) < 1e-12


def test_outage_exact_vs_mainlobe_and_monte_carlo():
    # main-lobe case: the general routine reduces to g(th_p)
    g1 = outage_gain(1.3, 0.2, 0.5, 0.25, 1e-3)
    assert abs(g1 / outage_gain_mainlobe(1.3, 0.2, 0.5, 0.25, 1e-3) - 1) < 1e-10
    # KD beam with jitter past its first null: shortcut is wrong, the
    # interval-summing routine must agree with sampling
    a, gm, xs, p = 1.0745, 0.2, 1.216, 1e-3
    g_ex = outage_gain(a, gm, xs, 0.0, p)
    g_ml = outage_gain_mainlobe(a, gm, xs, 0.0, p)
    rng = np.random.default_rng(3)
    n = 4_000_000
    th = np.hypot(xs * rng.standard_normal(n), xs * rng.standard_normal(n))
    Xg = np.linspace(0, th.max() * 1.01, 8001)
    gs = CubicSpline(Xg, gain(a, gm, Xg))(th)
    assert abs(np.mean(gs < g_ex) - p) < 5 * np.sqrt(p / n)
    assert np.mean(gs < g_ml) > 3 * p


def test_mean_gain_quadrature():
    rng = np.random.default_rng(4)
    a, gm, ps, xs, xb = 1.4, 0.2, 1.0, 0.6, 0.3
    th = np.hypot(xb + xs * rng.standard_normal(1_000_000),
                  xs * rng.standard_normal(1_000_000))
    Xg = np.linspace(0, th.max() * 1.01, 4001)
    mc = CubicSpline(Xg, gain(a, gm, Xg, ps))(th)
    assert abs(mc.mean() - mean_gain(a, gm, xs, xb, ps)) < 5 * mc.std() / 1e3
