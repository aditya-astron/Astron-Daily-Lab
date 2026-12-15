# Astron Built this AP
# Project 108 | Electronics and circuit analysis | FPGA core-rail PDN: target impedance, anti-resonance and worst-case droop
# Author: Aditya (aditya-astron)
# Date: 2026-12-15 IST
import numpy as np
import pytest

from pdn import (PDN, Branch, ImpulseResponse, fast_worst_case,
                 parallel_rlc_rpt, simulate_piecewise, step_droop,
                 worst_case_droop, worst_case_pattern)
from study import BASE, DI, design


@pytest.fixture(scope="module")
def pdn():
    return design(3, 2, 0, 44)


class ParallelRLC:
    """R || L || C tank driven by the load, droop = -v."""

    def __init__(self, R, L, C):
        self.R, self.L, self.C = R, L, C

    def state_space(self):
        A = np.array([[0.0, 1.0 / self.L],
                      [-1.0 / self.C, -1.0 / (self.R * self.C)]])
        return A, np.array([0.0, -1.0 / self.C]), np.array([0.0, -1.0])


def test_state_space_matches_branch_impedance(pdn):
    A, B, C = pdn.state_space()
    f = np.geomspace(1e2, 3e9, 60)
    zs = np.array([C @ np.linalg.solve(2j * np.pi * x * np.eye(len(A)) - A, B) for x in f])
    assert np.allclose(zs, pdn.impedance(f), rtol=1e-9, atol=0)


def test_dc_and_impulse_area(pdn):
    h = ImpulseResponse(pdn)
    z0 = pdn.dc_resistance()
    assert abs(pdn.impedance(1e-6).real - z0) < 1e-12 * z0
    assert abs(h.integral(60 * h.tau_slow)[0] - z0) < 1e-9 * z0
    res = worst_case_droop(pdn, 1.0)
    assert abs(res["areas"].sum() - z0) < 1e-9 * z0
    # droop - overshoot = Z(0) dI, droop + overshoot = p2p
    assert res["droop"] - res["overshoot"] == pytest.approx(z0, rel=1e-9)


def test_lumping_identical_parts():
    one = Branch("c", 4e-3, 0.5e-9, 2.2e-6, 1)
    lumped = PDN((Branch("v", 1e-3, 10e-9), Branch("c", 4e-3, 0.5e-9, 2.2e-6, 5)),
                 20e-9, 0.5e-3, 4e-12, 4e-6)
    split = PDN((Branch("v", 1e-3, 10e-9),) + (one,) * 5, 20e-9, 0.5e-3, 4e-12, 4e-6)
    f = np.geomspace(1e3, 1e9, 200)
    assert np.allclose(lumped.impedance(f), split.impedance(f), rtol=1e-12)
    assert worst_case_droop(lumped, 1)["droop"] == pytest.approx(
        worst_case_droop(split, 1)["droop"], rel=1e-8)


def test_series_rlc_srf():
    b = Branch("c", 3e-3, 0.8e-9, 22e-6, 1)
    f0 = 1 / (2 * np.pi * np.sqrt(b.L * b.C))
    assert abs(b.impedance(2 * np.pi * f0)) == pytest.approx(b.R, rel=1e-12)


@pytest.mark.parametrize("R,L,C", [(5e-3, 1e-9, 50e-6), (20e-3, 0.2e-9, 4e-6),
                                   (50e-3, 1e-12, 10e-6)])
def test_parallel_rlc_closed_form(R, L, C):
    res = worst_case_droop(ParallelRLC(R, L, C), 1.0)
    exact = parallel_rlc_rpt(R, L, C)
    assert res["droop"] == pytest.approx(exact, rel=1e-9)
    assert res["overshoot"] == pytest.approx(exact, rel=1e-9)   # Z(0) = 0
    # high-Q limit 2R/pi: square-wave fundamental 2 dI / pi into |Z| = R
    if np.sqrt(L / C) / R < 0.01:
        assert exact == pytest.approx(2 * R / np.pi, rel=0.02)


def test_worst_pattern_attains_bound_and_random_loads_do_not_exceed(pdn):
    res = worst_case_droop(pdn, DI)
    sw, lv, T = worst_case_pattern(res, DI)
    assert simulate_piecewise(pdn, sw, lv, T) == pytest.approx(res["droop"], rel=1e-9)
    rng = np.random.default_rng(7)
    for _ in range(30):
        n = rng.integers(2, 40)
        times = np.sort(rng.uniform(0, 2e-6, n))
        levels = rng.uniform(0, DI, n + 1)
        d = simulate_piecewise(pdn, times, levels, 2e-6 + rng.uniform(0, 3e-7))
        assert -res["overshoot"] - 1e-12 <= d <= res["droop"] + 1e-12


def test_step_against_matrix_exponential(pdn):
    sd, ts = step_droop(pdn, DI)
    assert simulate_piecewise(pdn, [], [DI], ts) == pytest.approx(sd, rel=1e-9)


def test_screening_integral_and_sinusoid_bound(pdn):
    exact = worst_case_droop(pdn, DI)["droop"]
    assert fast_worst_case(pdn, DI) == pytest.approx(exact, rel=1e-4)
    zmax = np.abs(pdn.impedance(np.geomspace(1e3, 1e9, 20000))).max()
    assert exact >= DI * (pdn.dc_resistance() + zmax) / 2
