# Astron Built this AP
# Project 137 | RF link budgets | X-band LEO downlink: DVB-S2 ACM vs fixed MODCOD pass volume
# Author: Aditya (aditya-astron)
# Date: 2026-12-31 IST
#
# Run: python3 -m pytest -q test_acm_link.py

import math

import numpy as np
import pytest

from acm_link import (MU_EARTH, R_EARTH, T0, Downlink, GroundStation,
                      IsofluxAntenna, PatchAntenna, central_angle_from_elevation,
                      efficient_frontier, fspl_db, geometry_from_central_angle,
                      modcod_table, slant_range_from_elevation,
                      spectral_efficiency)

R = R_EARTH + 600e3

# Spectral efficiencies published in EN 302 307-1 Table 13 (normal frames,
# no pilots), to compare against the K_bch-derived values.
PUBLISHED_ETA = {
    ("QPSK", "1/4"): 0.490243, ("QPSK", "1/3"): 0.656448, ("QPSK", "2/5"): 0.789412,
    ("QPSK", "1/2"): 0.988858, ("QPSK", "3/5"): 1.188304, ("QPSK", "2/3"): 1.322253,
    ("QPSK", "3/4"): 1.487473, ("QPSK", "4/5"): 1.587196, ("QPSK", "5/6"): 1.654663,
    ("QPSK", "8/9"): 1.766451, ("QPSK", "9/10"): 1.788612,
    ("8PSK", "3/5"): 1.779991, ("8PSK", "2/3"): 1.980636, ("8PSK", "3/4"): 2.228124,
    ("8PSK", "5/6"): 2.478562, ("8PSK", "8/9"): 2.646012, ("8PSK", "9/10"): 2.679207,
    ("16APSK", "2/3"): 2.637201, ("16APSK", "3/4"): 2.966728, ("16APSK", "4/5"): 3.165623,
    ("16APSK", "5/6"): 3.300184, ("16APSK", "8/9"): 3.523143, ("16APSK", "9/10"): 3.567342,
    ("32APSK", "3/4"): 3.703295, ("32APSK", "4/5"): 3.951571, ("32APSK", "5/6"): 4.119540,
    ("32APSK", "8/9"): 4.397854, ("32APSK", "9/10"): 4.453027,
}


@pytest.fixture(scope="module")
def patch_link():
    return Downlink(antenna=PatchAntenna())


@pytest.fixture(scope="module")
def iso_link():
    return Downlink(antenna=IsofluxAntenna(R, math.radians(5.0)))


def test_spectral_efficiency_matches_standard():
    for (mod, rate), eta in PUBLISHED_ETA.items():
        assert spectral_efficiency(mod, rate) == pytest.approx(eta, abs=1e-6)


def test_thresholds_sit_above_shannon():
    for name, eta, thr in modcod_table():
        gap = thr - 10 * math.log10(2 ** eta - 1)
        assert 1.0 < gap < 4.0, name


def test_frontier_is_monotone_and_complete():
    table = modcod_table()
    fr = efficient_frontier(table)
    assert all(b[1] > a[1] and b[2] >= a[2] for a, b in zip(fr, fr[1:]))
    for row in table:
        if row not in fr:
            # dominated: some frontier entry is no more demanding and better
            assert any(f[2] <= row[2] and f[1] >= row[1] for f in fr), row[0]


def test_slant_range_three_ways():
    rng = np.random.default_rng(1)
    for el in np.radians(rng.uniform(0.5, 90, 50)):
        d1 = slant_range_from_elevation(el, R)
        g = central_angle_from_elevation(el, R)
        d2, el2, nadir = geometry_from_central_angle(g, R)
        # vector check: station on +x, satellite at central angle g
        sat = R * np.array([math.cos(g), math.sin(g)])
        los = sat - np.array([R_EARTH, 0.0])
        d3 = np.linalg.norm(los)
        el3 = math.asin(los[0] / d3)
        nadir3 = math.acos(np.dot(-sat, -los) / (R * d3))
        assert d1 == pytest.approx(d2, rel=1e-12)
        assert d1 == pytest.approx(d3, rel=1e-12)
        assert el2 == pytest.approx(el, abs=1e-12)
        assert el3 == pytest.approx(el, abs=1e-12)
        assert nadir == pytest.approx(nadir3, abs=1e-9)


def test_overhead_pass_duration_by_hand(patch_link):
    # 5 deg mask at 600 km: central angle 19.42 deg, period 5801 s
    g = math.acos(R_EARTH * math.cos(math.radians(5)) / R) - math.radians(5)
    period = 2 * math.pi * math.sqrt(R ** 3 / MU_EARTH)
    assert math.degrees(g) == pytest.approx(19.42, abs=0.01)
    assert period == pytest.approx(5801, abs=1)
    T = 2 * patch_link.pass_half_angle(0.0) / patch_link.n
    assert T == pytest.approx(g / math.pi * period, rel=1e-12)
    # offset pass: at the edge of the arc the central angle is the mask angle
    beta = math.radians(8.0)
    a = patch_link.pass_half_angle(beta)
    assert math.acos(math.cos(beta) * math.cos(a)) == pytest.approx(patch_link.g_mask)


def test_zenith_link_budget_by_hand(patch_link):
    lam = 299_792_458.0 / 8.2e9
    g_rx = 10 * math.log10(0.6 * (math.pi * 3.7 / lam) ** 2)
    assert g_rx == pytest.approx(47.83, abs=0.01)
    assert fspl_db(600e3, 8.2e9) == pytest.approx(166.29, abs=0.01)
    L = 10 ** (0.06 / 10)
    t_sky = 275 * (1 - 1 / L) + 2.725 / L
    lf = 10 ** 0.02
    t_sys = (t_sky + 10) / lf + 290 * (1 - 1 / lf) + 50
    eirp = 10 * math.log10(2) - 1.0 + 10 * math.log10(5) - 1.0
    esn0 = (eirp - 166.288 - 0.06 - 0.5 + g_rx - 10 * math.log10(t_sys)
            + 228.599 - 80.0)
    assert esn0 == pytest.approx(patch_link.esn0_at_elevation(math.pi / 2), abs=0.01)
    assert esn0 == pytest.approx(18.62, abs=0.01)


def test_tsys_equals_friis_cascade():
    gs = GroundStation()
    for el in np.radians([5, 20, 90]):
        lf = gs.lf
        t_ant = gs.t_sky(el) + gs.t_spill
        # referred to the feed input: attenuator then LNA
        t_in = t_ant + T0 * (lf - 1) + lf * gs.t_lna
        assert gs.t_sys(el) == pytest.approx(t_in / lf, rel=1e-12)


def test_antenna_directivity_normalised():
    p = PatchAntenna(q=1.5, loss_db=0.0)
    t = (np.arange(20000) + 0.5) * (math.pi / 2 / 20000)
    g = np.array([10 ** (p.gain_db(x) / 10) for x in t])
    assert 0.5 * np.sum(g * np.sin(t)) * (math.pi / 2 / 20000) == pytest.approx(1.0, abs=1e-7)
    iso = IsofluxAntenna(R, math.radians(5.0))
    assert iso.directivity_integral() == pytest.approx(1.0, abs=1e-7)


def test_isoflux_gives_equal_flux(iso_link):
    # EIRP - 20 log d constant across the coverage
    vals = []
    for el in np.radians([5.5, 10, 30, 60, 90]):
        d, _, nadir = geometry_from_central_angle(central_angle_from_elevation(el, R), R)
        vals.append(iso_link.antenna.gain_db(nadir) - 20 * math.log10(d))
    assert np.ptp(vals) < 1e-9


@pytest.mark.parametrize("beta_deg", [0.0, 6.0, 14.0])
@pytest.mark.parametrize("x_db", [-0.5, 4.0, 9.9, 15.0])
def test_time_above_vs_dense_sampling(patch_link, iso_link, beta_deg, x_db):
    beta = math.radians(beta_deg)
    for link in (patch_link, iso_link):
        t_half = link.pass_half_angle(beta) / link.n
        n = 20000
        dt = 2 * t_half / n
        ts = -t_half + (np.arange(n) + 0.5) * dt
        s = np.array([link.esn0_at_time(t, beta) for t in ts])
        dense = np.count_nonzero(s >= x_db) * dt
        # each crossing can be off by at most one sample
        assert link.time_above(x_db, beta) == pytest.approx(dense, abs=2.01 * dt)


def test_time_above_limits(patch_link):
    T = 2 * patch_link.pass_half_angle(0.0) / patch_link.n
    assert patch_link.time_above(-30.0, 0.0) == pytest.approx(T)
    assert patch_link.time_above(40.0, 0.0) == 0.0
    assert patch_link.time_above(0.0, patch_link.g_mask * 1.01) == 0.0


@pytest.mark.parametrize("beta_deg", [0.0, 5.0, 12.0, 17.0])
def test_acm_layer_cake_vs_brute_force_and_bounds(patch_link, iso_link, beta_deg):
    beta = math.radians(beta_deg)
    table = modcod_table()
    fr = efficient_frontier(table)
    for link in (patch_link, iso_link):
        v = link.acm_volume(fr, beta)
        v_step = link.acm_volume_stepped(fr, beta, dt=0.05)
        assert v == pytest.approx(v_step, rel=2e-4)
        assert all(v >= link.fixed_volume(row, beta) - 1e-6 for row in table)
        assert v < link.shannon_volume(beta)
