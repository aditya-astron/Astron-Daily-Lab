# Astron Built this AP
# Project 070 | RF link budgets / Antennas | LEO Ka-band phased-array downlink: directivity, tapers, grating lobes, scan loss
# Author: Aditya (aditya-astron)
# Date: 2026-11-29 IST
"""Checks against closed forms, scipy, and hand calculations. Run: python3 -m pytest -q"""
import numpy as np
from scipy.signal.windows import taylor

import phased_array as pa
import study

DEG = np.pi / 180.0
rng = np.random.default_rng(70)


def test_taylor_matches_scipy():
    for n in (8, 15, 32, 63):
        for sll, nbar in ((-25, 4), (-30, 5), (-40, 8)):
            ours = pa.taylor_weights(n, sll, nbar)
            ref = taylor(n, nbar=nbar, sll=-sll, norm=False)
            assert np.max(np.abs(ours - ref)) < 1e-12


def test_taylor_sidelobes_near_design():
    # a sampled Taylor taper on 32 elements holds its design level to a few tenths of a dB
    for sll in (-20, -25, -30, -35, -40):
        psl = pa.peak_sidelobe_db(pa.taylor_weights(32, sll, 5), 0.5)
        assert abs(psl - sll) < 0.3


def test_uniform_sidelobe():
    # large-N uniform line: first sidelobe -13.26 dB (sin x / x)
    assert abs(pa.peak_sidelobe_db(np.ones(256), 0.5) + 13.26) < 0.02


def test_uniform_half_wave_directivity_is_n():
    # all sinc(pi m) cross terms vanish at d = lambda/2, broadside
    for n in (2, 7, 32):
        assert abs(pa.linear_directivity_closed(np.ones(n), 0.5) - n) < 1e-10
        assert abs(pa.linear_directivity_quad(np.ones(n), 0.5) - n) < 1e-9


def test_taper_efficiency_equals_directivity_ratio():
    w = pa.taylor_weights(24, -30, 5)
    ratio = pa.linear_directivity_closed(w, 0.5) / pa.linear_directivity_closed(np.ones(24), 0.5)
    assert abs(ratio - pa.taper_efficiency(w)) < 1e-12


def test_two_element_closed_form():
    # D = 2 / (1 + sin(kd)/(kd) cos(kd u0)) for two equal isotropic elements
    for d, u0 in ((0.25, 0.0), (0.8, 0.3), (1.3, -0.7)):
        kd = 2 * np.pi * d
        expect = 2.0 / (1.0 + np.sin(kd) / kd * np.cos(kd * u0))
        assert abs(pa.linear_directivity_closed([1, 1], d, u0) - expect) < 1e-13


def test_linear_closed_vs_quadrature_random():
    for _ in range(20):
        n = int(rng.integers(3, 40))
        w = rng.uniform(0.2, 1.0, n)
        d = rng.uniform(0.2, 1.2)
        u0 = rng.uniform(-0.95, 0.95)
        a = pa.linear_directivity_closed(w, d, u0)
        b = pa.linear_directivity_quad(w, d, u0)
        assert abs(a - b) / a < 1e-11


def test_planar_closed_vs_quadrature():
    A = pa.SeparableArray(pa.taylor_weights(12, -25, 4), rng.uniform(0.3, 1, 9), 0.5, 0.62)
    for t, p in ((0.0, 0.0), (0.6, 0.3), (1.1, 2.0), (1.45, -0.8)):
        a = pa.planar_directivity_closed(A.positions(), A.weights(), t, p)
        b = A.directivity(t, p)
        assert abs(a - b) / a < 1e-10


def test_single_element_pattern():
    for q in (1.0, 1.2, 2.0):
        e = pa.SeparableArray([1.0], [1.0], 0.5, 0.5, q=q)
        assert abs(e.directivity(0.0, 0.0) - pa.element_directivity(q)) < 1e-6
        t = 0.7
        assert abs(e.directivity(t, 1.0) / e.directivity(0, 0) - np.cos(t) ** q) < 1e-9


def test_large_array_aperture_limit():
    # 32 x 32 at lambda/2: D0 -> 4 pi A / lambda^2 = pi N^2, scan loss -> cos(theta)
    A = pa.SeparableArray(np.ones(32), np.ones(32), 0.5, 0.5, q=1.2)
    d0 = A.directivity(0.0, 0.0)
    assert abs(d0 / (np.pi * 32**2) - 1) < 0.005
    loss = 10 * np.log10(A.directivity(65 * DEG, 0.0) / d0)
    assert abs(loss - 10 * np.log10(np.cos(65 * DEG))) < 0.1


def test_grating_lobe_bracket():
    # the directivity peak vs spacing sits between the beam-edge and beam-centre onset
    n, s = 32, np.sin(60 * DEG)
    ds = np.linspace(0.40, 0.70, 3001)
    D = [pa.linear_directivity_closed(np.ones(n), d, s) for d in ds]
    dpk = ds[int(np.argmax(D))]
    assert (1 - 1 / n) / (1 + s) <= dpk <= 1 / (1 + s)


def test_grating_lobe_position():
    # with d = 0.8, u0 = 0.5 the grating lobe sits at u0 - 1/d = -0.75 at full height
    w = np.ones(20)
    u = np.linspace(-1, 1, 400001)
    p = np.abs(pa.linear_af(w, 0.8, u, 0.5)) ** 2 / 400
    left = u < 0
    ug = u[left][np.argmax(p[left])]
    assert abs(ug + 0.75) < 1e-4 and p[left].max() > 0.999


def test_geometry_hand_values():
    # 550 km, 10 deg elevation: by hand r = 6928.137, slant = sqrt(r^2 - (R cos e)^2) - R sin e
    e = 10 * DEG
    rng_km = pa.slant_range_km(e, 550.0)
    assert abs(rng_km - 1815.7) < 0.1
    # law of cosines on the Earth-centre triangle must close
    eta = pa.nadir_angle(e, 550.0)
    r = pa.R_EARTH_KM + 550.0
    re2 = r**2 + rng_km**2 - 2 * r * rng_km * np.cos(eta)
    assert abs(np.sqrt(re2) - pa.R_EARTH_KM) < 1e-8
    assert abs(eta / DEG - 65.04) < 0.01
    assert abs(pa.slant_range_km(90 * DEG, 550.0) - 550.0) < 1e-9


def test_link_budget_hand_value():
    # 12 x 12 at 10 deg: EIRP 33.14 dBW, FSPL 185.93 dB, atm 8.64, pol 0.8 -> margin 3.31 dB
    m, eirp, eta, r = study.link_margin(12, 10 * DEG)
    assert abs(eirp - 33.14) < 0.01
    assert abs(pa.fspl_db(r, 26e9) - 185.93) < 0.01
    assert abs(m - 3.31) < 0.01
    assert study.link_margin(11, 10 * DEG)[0] < 3.0


if __name__ == "__main__":
    import sys
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
