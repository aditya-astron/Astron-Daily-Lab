# Astron Built this AP
# Project 101 | Radiation shielding and effects | Heavy-ion SEU rate: exact RPP chord geometry, IRPP and the Petersen figure of merit
# Author: Aditya (aditya-astron)
# Date: 2026-12-13 IST
import numpy as np
import pytest
from scipy.integrate import quad

from seu_rate import (Box, Sphere, LETSpectrum, Weibull, rpp_rate, irpp_rate,
                      plate_rate, mc_rate, K_PC_PER_UM)

BOXES = [(1, 1, 1), (3, 2, 0.5), (2, 1.5, 0.7), (10, 10, 0.2)]


def test_charge_conversion():
    # 1 pC/um ~ 97 MeV cm^2/mg in silicon (3.6 eV/pair, 2.321 g/cm^3)
    assert 1 / K_PC_PER_UM == pytest.approx(96.8, abs=0.1)


@pytest.mark.parametrize("dims", BOXES)
def test_chord_identities(dims):
    b = Box(*dims)
    assert b.fbar(1e-12)[0] == pytest.approx(1.0, abs=1e-10)
    assert b.chord_moment(1) == pytest.approx(4 * b.V / b.S, rel=1e-12)
    assert b.chord_moment(4) == pytest.approx(12 * b.V ** 2 / (np.pi * b.S), rel=1e-12)
    assert b.fbar(b.diag * 1.0001)[0] == 0.0
    r = np.linspace(0.0, b.diag, 300)
    assert np.all(np.diff(b.fbar(r)) <= 1e-14)


def test_cube_matches_ray_tracing():
    b = Box(1, 1, 1)
    s = np.sort(b.sample_chords(1_000_000, np.random.default_rng(5)))
    r = np.linspace(0, b.diag, 200)
    emp = 1 - np.searchsorted(s, r, side="right") / s.size
    # DKW bound at 1e6 samples, 99.9 %: sqrt(ln(2/0.001)/2e6) = 2.0e-3
    assert np.max(np.abs(b.fbar(r) - emp)) < 2.0e-3


def test_thin_plate_law():
    b = Box(400, 400, 0.2)
    for r in (0.5, 1.0, 2.0):
        assert b.fbar(r)[0] == pytest.approx((0.2 / r) ** 2, rel=0.01)
    assert b.fbar(0.1)[0] == pytest.approx(1.0, abs=0.002)


def test_spectrum_moments_and_density():
    sp = LETSpectrum(g1=2.0)
    for p, Lc in [(0, None), (2, None), (2, 12.0), (1, 50.0)]:
        top = sp.Lmax if Lc is None else Lc
        num = sum(quad(lambda L: L ** p * sp.n(L), lo, hi, limit=200)[0]
                  for lo, hi in [(sp.Lmin, min(sp.Lk, top)), (sp.Lk, top)] if hi > lo)
        assert sp.moment(p, Lc) == pytest.approx(num, rel=1e-9)
    assert sp.I(sp.Lmin) == pytest.approx(sp.moment(0), rel=1e-12)
    assert sp.I(sp.Lmax) == 0.0
    assert sp.petersen_C() == pytest.approx(200.0)


@pytest.mark.parametrize("L0", [5.0, 20.0])
def test_rate_power_law_box(L0):
    pl = LETSpectrum(g1=1.8, Lk=1e7, Lmax=1e7, Lmin=1e-3)
    b = Box(2.0, 1.5, 0.7)
    exact = np.pi * b.S * 1e-8 * pl.A * (0.7 * L0) ** -1.8 * b.chord_moment(1.8)
    assert rpp_rate(b, pl, L0, 0.7) == pytest.approx(exact, rel=1e-9)


def test_rate_power_law_sphere():
    pl = LETSpectrum(g1=1.8, Lk=1e7, Lmax=1e7, Lmin=1e-3)
    sph = Sphere(0.8)
    exact = np.pi * sph.S * 1e-8 * pl.A * (10 / 1.6) ** -1.8 * 2 / 3.8
    assert rpp_rate(sph, pl, 10.0, 1.0) == pytest.approx(exact, rel=1e-9)


@pytest.mark.parametrize("L0", [3.0, 15.0, 40.0])
def test_rate_monte_carlo(L0):
    spec = LETSpectrum(g1=2.0)
    b = Box(2.0, 1.5, 0.7)
    r = rpp_rate(b, spec, L0, 0.7)
    m, se = mc_rate(b, spec, L0, 0.7, 2_000_000, np.random.default_rng(int(L0)))
    assert abs(m - r) < 4 * se


def test_thin_box_tends_to_plate_formula():
    spec = LETSpectrum(g1=2.0)
    # lateral size large enough that chords t L0 / L stay well inside the cell
    b = Box(300, 300, 0.01)
    r = rpp_rate(b, spec, 5.0, 0.01)
    assert r == pytest.approx(plate_rate(300 * 300 * 1e-8, spec, 5.0), rel=0.01)


def test_irpp_limits():
    spec = LETSpectrum(g1=2.0)
    # vanishing Weibull width collapses IRPP to the step RPP
    wb = Weibull(10.0, 1e-6, 2.0, 2e-8)
    side = np.sqrt(2.0)
    step = rpp_rate(Box(side, side, 0.5), spec, 10.0, 0.5)
    assert irpp_rate(wb, spec, 0.5) == pytest.approx(step, rel=1e-5)
    wb = Weibull(1.0, 15.0, 1.5, 2e-8)
    assert wb.sigma(wb.L25) == pytest.approx(0.25 * wb.sat)
    r64 = irpp_rate(wb, spec, 1.0, nodes_u=64)
    assert irpp_rate(wb, spec, 1.0, nodes_u=128) == pytest.approx(r64, rel=1e-6)
