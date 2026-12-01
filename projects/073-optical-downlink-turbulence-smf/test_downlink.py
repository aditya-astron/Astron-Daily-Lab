# Astron Built this AP
# Project 073 | Laser/optical communication | LEO optical downlink through turbulence: aperture averaging vs single-mode fiber coupling
# Author: Aditya (aditya-astron)
# Date: 2026-12-01 IST
import numpy as np
import pytest
from scipy import integrate, special, stats

import turbulence as tb
import coupling as cp

# adaptive-quadrature references hit subdivision limits on panels that
# are already converged
pytestmark = pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")


# ------------------------------------------------------------- turbulence

def test_hv57_reproduces_its_name():
    # HV5/7: r0 = 5 cm and theta0 = 7 urad at 0.5 um, zenith
    assert tb.fried_r0(0.5e-6, 0.0) == pytest.approx(0.05, rel=0.02)
    assert tb.isoplanatic_angle(0.5e-6, 0.0) == pytest.approx(7e-6, rel=0.03)


def test_r0_scaling_laws():
    r_a = tb.fried_r0(0.5e-6, 0.0)
    assert tb.fried_r0(1.55e-6, 0.0) / r_a == pytest.approx(3.1 ** 1.2, rel=1e-12)
    z = np.radians(60)
    assert tb.fried_r0(0.5e-6, z) / r_a == pytest.approx(np.cos(z) ** 0.6, rel=1e-12)


def test_height_quadrature_converged():
    h = np.linspace(0, 30e3, 3_000_001)
    ref = np.trapezoid(tb.hv_cn2(h) * h ** (5 / 6), h)
    assert tb.moment(5 / 6) == pytest.approx(ref, rel=1e-4)


def test_rytov_constants():
    # [0,1] directly; tail as int u^(-11/6) - QAWF for the cosine part
    f = lambda u: u ** (-11 / 6) * 2 * np.sin(u / 2) ** 2
    tail = 6 / 5 - integrate.quad(lambda u: u ** (-11 / 6), 1, np.inf,
                                  weight="cos", wvar=1.0)[0]
    num = integrate.quad(f, 0, 1)[0] + tail
    assert 0.5 * num == pytest.approx(tb.C_PT, rel=1e-5)
    assert tb.RYTOV_PLANE == pytest.approx(2.25, abs=0.005)


@pytest.mark.parametrize("q,tol", [(0.001, 2e-5), (0.01, 1e-6), (0.3, 1e-6),
                                   (1.0, 1e-6), (30.0, 1e-6), (1e3, 1e-6)])
def test_aperture_factor_against_adaptive_quadrature(q, tol):
    f = lambda x: x ** (-8 / 3) * 2 * np.sin(x * x / q / 2) ** 2 * (2 * special.j1(x) / x) ** 2
    pts = np.concatenate(([0.0], np.geomspace(1e-3, 3e3, 4000)))
    F = sum(integrate.quad(f, a, b, limit=200)[0] for a, b in zip(pts[:-1], pts[1:]))
    assert tb.aperture_factor(q) == pytest.approx(q ** (5 / 6) * F / tb.C_PT, rel=tol)


def test_weber_schafheitlin():
    f = lambda t: t ** (-2 / 3) * special.j1(t) ** 2
    num = sum(integrate.quad(f, a, a + np.pi)[0] for a in np.arange(0, 4000 * np.pi, np.pi))
    tail = 1 / np.pi * 3 * (4000 * np.pi) ** (-2 / 3) / 2   # mean J1^2 ~ 1/(pi t)
    assert tb.weber_schafheitlin_j1sq(2 / 3) == pytest.approx(num + tail, rel=1e-4)


def test_large_aperture_asymptote_and_its_rate():
    q = np.array([1e4, 1e5, 1e6, 1e7])
    err = 1 - tb.aperture_factor(q) * q ** (7 / 6) / tb.C_INF
    assert np.all(err > 0) and np.all(np.diff(err) < 0)
    assert err[-1] < 0.003
    # next term is q^(-1/3) relative: error shrinks 10^(1/3) per decade
    assert err[:-1] / err[1:] == pytest.approx(10 ** (1 / 3), rel=0.05)


def test_uniform_path_fit_recovered():
    # The textbook plane-wave fit [1 + 1.062 q]^(-7/6) is for uniform Cn2;
    # its large-q coefficient should be the path average (11/18) C_INF.
    assert 11 / 18 * tb.C_INF == pytest.approx(1.062 ** (-7 / 6), rel=0.002)
    s = np.linspace(1e-4, 1, 2001)
    qL = 1e3
    exact = 11 / 6 * np.trapezoid(s ** (5 / 6) * tb.aperture_factor(qL / s), s)
    assert exact == pytest.approx(tb.aperture_factor_andrews(qL), rel=0.06)


def test_scintillation_index_limits():
    z = np.radians(70)
    assert tb.scintillation_index(1.55e-6, z, 0.0) == pytest.approx(
        tb.rytov_plane(1.55e-6, z), rel=2e-4)
    s = [tb.scintillation_index(1.55e-6, z, D) for D in (0.01, 0.05, 0.2, 0.6)]
    assert np.all(np.diff(s) < 0)


@pytest.mark.parametrize("s2,p", [(0.05, 1e-2), (0.3, 1e-3), (0.8, 0.1)])
def test_lognormal_fade(s2, p):
    s = np.sqrt(np.log1p(s2))
    dist = stats.lognorm(s=s, scale=np.exp(-s * s / 2))
    assert dist.mean() == pytest.approx(1.0)
    assert tb.lognormal_fade_db(s2, p) == pytest.approx(-10 * np.log10(dist.ppf(p)), rel=1e-10)


# ------------------------------------------------------------- coupling

def test_no_turbulence_optimum():
    # Dikmelik and Davidson: 81.45 % at beta = 1.121
    assert cp.ETA0_MAX == pytest.approx(0.8145, abs=5e-5)
    assert cp.ETA0_BETA == pytest.approx(1.1209, abs=1e-4)
    assert cp.mean_coupling_kolmogorov(0.0) == pytest.approx(cp.ETA0_MAX, rel=1e-12)


@pytest.mark.parametrize("d", [0.5, 2.0, 6.0])
def test_angle_quadrature(d):
    # numeric angle integral reproduces the I0 closed form exactly
    assert cp.mean_coupling_quadratic(d, n_theta=256) == pytest.approx(
        cp.mean_coupling_quadratic(d), rel=1e-10)
    # the Kolmogorov cusp is converged at 512 points
    assert cp.mean_coupling_kolmogorov(d) == pytest.approx(
        cp.mean_coupling_kolmogorov(d, n_theta=4096), rel=1e-6)


def test_large_d_falloff():
    # Mean coupling ~ (r0/D)^2 once D >> r0: <eta> (D/r0)^2 levels off
    v = [cp.mean_coupling_kolmogorov(d) * d * d for d in (8, 12, 16)]
    assert v[2] == pytest.approx(v[1], rel=0.03)


@pytest.fixture(scope="module")
def pupil():
    return cp.PupilCoupler(32)


def test_covariance_is_psd(pupil):
    assert pupil.min_eig_ratio > -1e-12


def test_sampled_structure_function(pupil):
    rng = np.random.default_rng(7)
    phi = pupil.sample_phase(rng, 3.0, 20000)
    i = np.argmin(np.hypot(pupil.x + 0.25, pupil.y))
    j = np.argmin(np.hypot(pupil.x - 0.25, pupil.y))
    sep = np.hypot(pupil.x[i] - pupil.x[j], pupil.y[i] - pupil.y[j])
    Dij = np.mean((phi[i] - phi[j]) ** 2)
    assert Dij == pytest.approx(6.88 * (3.0 * sep) ** (5 / 3), rel=0.03)


@pytest.mark.parametrize("d", [1.0, 3.0])
def test_monte_carlo_mean_matches_exact(pupil, d):
    rng = np.random.default_rng(11)
    raw, tt = cp.coupling_monte_carlo(pupil, d, 6000, rng)
    se = raw.std() / np.sqrt(raw.size)
    # 4 sigma plus 1.5 % for the 32-pixel aperture edge and phase sampling
    assert abs(raw.mean() - cp.mean_coupling_kolmogorov(d)) < 4 * se + 0.015 * raw.mean()
    assert tt.mean() > raw.mean()
