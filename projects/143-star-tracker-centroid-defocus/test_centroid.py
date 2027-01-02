# Astron Built this AP
# Project 143 | Navigation | Star tracker centroiding: pixel-phase bias, noise and optimal defocus
# Author: Aditya (aditya-astron)
# Date: 2027-01-02 IST
#
# Run: python3 -m pytest -q test_centroid.py

import math
import numpy as np
import pytest
from centroid import (pixel_fractions, pixel_fractions_dx, com_bias, com_bias_bruteforce,
                      com_noise_var, crlb_xy, simulate, com_estimate, gauss_fit,
                      correct_scurve, window_pixels)

PHASES = np.linspace(-0.5, 0.5, 41)


def test_fractions_sum_and_derivative():
    k = np.arange(-40, 41)
    for s in (0.3, 0.7, 2.0):
        assert pixel_fractions(0.23, s, k).sum() == pytest.approx(1.0, abs=1e-14)
        h = 1e-6
        fd = (pixel_fractions(0.23 + h, s, k) - pixel_fractions(0.23 - h, s, k)) / (2 * h)
        assert np.max(np.abs(fd - pixel_fractions_dx(0.23, s, k))) < 1e-8


@pytest.mark.parametrize("s", [0.25, 0.35, 0.5, 0.8, 1.2])
def test_infinite_window_series_matches_direct_sum(s):
    series = com_bias(PHASES, s)
    direct = com_bias_bruteforce(PHASES, s)
    assert np.max(np.abs(series - direct)) < 1e-13


def test_first_harmonic_by_hand():
    # s = 0.5: amplitude exp(-2 pi^2 / 4)/pi = exp(-4.9348)/3.14159 = 7.192e-3/3.14159 = 2.289e-3,
    # sign negative at x0 = 0.25 (m = 1 term is -sin).
    b = com_bias(np.array([0.25]), 0.5)[0]
    assert b == pytest.approx(-math.exp(-math.pi ** 2 / 2) / math.pi, rel=1e-6)
    assert b == pytest.approx(-2.289e-3, rel=1e-3)


@pytest.mark.parametrize("w", [3, 5, 7, None])
def test_bias_is_odd(w):
    b = com_bias(PHASES, 0.6, w)
    assert np.max(np.abs(b + b[::-1])) < 1e-15
    assert abs(com_bias(np.array([0.0]), 0.6, w)[0]) < 1e-16


def test_tiny_psf_collapses_to_pixel_centre():
    # All the light in pixel 0: the centroid reads 0, so the bias is -x0.
    x = np.array([-0.3, 0.1, 0.35])
    assert np.allclose(com_bias(x, 0.03, 3), -x, atol=1e-12)


def test_noiseless_variance_limit():
    # No background or read noise, window covering the PSF: the linearised
    # variance is the pixelated second moment over N, (s^2 + 1/12)/N at x0 = 0.
    s, N = 3.0, 1e4
    v = com_noise_var(0.0, 0.0, s, N, 0.0, 0.0, 61)
    assert v == pytest.approx((s * s + 1.0 / 12.0) / N, rel=1e-10)


def test_crlb_fine_sampling_limit():
    # Well-sampled shot-limited Gaussian: bound tends to s^2/N (pixels add
    # roughly 1/12 to s^2, as for the variance above).
    s, N = 4.0, 1e5
    c = crlb_xy(0.2, -0.1, s, N, 0.0, 0.0, w=61)
    assert c[0, 0] * N / (s * s) == pytest.approx(1.0, abs=0.01)
    assert abs(c[0, 1]) < 1e-3 * c[0, 0]


def test_com_noise_monte_carlo():
    rng = np.random.default_rng(1)
    s, N, B, sr, w = 0.8, 2e4, 30.0, 15.0, 5
    x0, y0 = 0.27, -0.12
    frames = simulate(x0, y0, s, N, B, sr, w, 40000, rng)
    xc, _ = com_estimate(frames, B, w)
    var_pred = com_noise_var(x0, y0, s, N, B, sr, w)
    mean_pred = x0 + com_bias(np.array([x0]), s, w)[0]
    assert xc.var() == pytest.approx(var_pred, rel=0.03)
    assert abs(xc.mean() - mean_pred) < 4 * math.sqrt(var_pred / len(xc))


def test_gauss_fit_reaches_crlb():
    rng = np.random.default_rng(2)
    s, N, B, sr, w = 0.7, 2e4, 30.0, 15.0, 9
    x0, y0 = -0.31, 0.18
    frames = simulate(x0, y0, s, N, B, sr, w, 6000, rng)
    x, y, Nh = gauss_fit(frames, s, B, sr)
    c = crlb_xy(x0, y0, s, N, B, sr, w)   # N known here, fit also estimates N
    # Pixelated Gaussian: N is nearly orthogonal to position, so the bound holds.
    assert x.var() == pytest.approx(c[0, 0], rel=0.06)
    assert y.var() == pytest.approx(c[1, 1], rel=0.06)
    assert abs(x.mean() - x0) < 4 * math.sqrt(c[0, 0] / len(x))
    assert Nh.mean() == pytest.approx(N, rel=2e-3)


@pytest.mark.parametrize("w", [3, 5])
def test_scurve_correction_exact_psf(w):
    x0 = np.linspace(-0.45, 0.45, 19)
    s = 0.6
    xc = x0 + com_bias(x0, s, w)
    assert np.max(np.abs(correct_scurve(xc, s, w) - x0)) < 1e-10


def test_window_rejects_even_width():
    with pytest.raises(ValueError):
        window_pixels(4)


def test_separable_variance_matches_2d_sum():
    from centroid import expected_image
    s, N, B, sr, w, x0, y0 = 0.55, 5e3, 20.0, 12.0, 5, 0.31, -0.22
    k = window_pixels(w)
    mu = expected_image(x0, y0, s, N, B, k)
    S = (mu - B).sum()
    xc = ((mu - B) * k[None, :]).sum() / S
    direct = (((k[None, :] - xc) ** 2) * (mu + sr * sr)).sum() / S ** 2
    assert com_noise_var(x0, y0, s, N, B, sr, w) == pytest.approx(direct, rel=1e-12)
