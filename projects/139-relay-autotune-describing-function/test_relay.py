# Astron Built this AP
# Project 139 | PID and control systems | Relay autotuning: exact limit cycle vs describing function
# Author: Aditya (aditya-astron)
# Date: 2026-12-31 IST
#
# Run: python3 -m pytest -q

import numpy as np
import pytest

import relay as R

HEATER = (2.4, 900.0, 150.0, 60.0)


@pytest.mark.parametrize("eps", [0.0, 0.3, 1.5])
@pytest.mark.parametrize("L", [6.0, 60.0, 900.0, 5000.0])
def test_fopdt_closed_form(L, eps):
    K, T, d = 2.4, 900.0, 5.0
    h, a, _ = R.relay_cycle(R.Plant(K, T, 0.0, L), d, eps)
    hc, ac = R.fopdt_cycle(K, T, L, d, eps)
    assert h == pytest.approx(hc, rel=1e-11)
    assert a == pytest.approx(ac, rel=1e-9)


@pytest.mark.parametrize("plant,eps", [(HEATER, 0.0), (HEATER, 0.1), ((1.0, 1.0, 1.0, 0.3), 0.05),
                                       ((1.0, 1.0, 0.0, 2.0), 0.0)])
def test_periodic_solution_matches_simulation_from_rest(plant, eps):
    p = R.Plant(*plant)
    h, a, _ = R.relay_cycle(p, 5.0, eps)
    hs, as_, _ = R.simulate_relay(p, 5.0, eps, n_switch=80)
    assert hs == pytest.approx(h, rel=1e-10)
    assert as_ == pytest.approx(a, rel=1e-5)     # sampled peak in the simulator


@pytest.mark.parametrize("eps", [0.0, 0.1, 0.4])
def test_tsypkin_condition(eps):
    p = R.Plant(*HEATER)
    h, _, _ = R.relay_cycle(p, 5.0, eps)
    w = R.tsypkin_frequency(p, 5.0, eps, 0.8 * np.pi / h, 1.2 * np.pi / h)
    assert w == pytest.approx(np.pi / h, rel=1e-10)


def test_cycle_is_half_wave_symmetric_and_switches_at_eps():
    p = R.Plant(*HEATER)
    eps = 0.1
    h, a, cyc = R.relay_cycle(p, 5.0, eps)
    for t in np.linspace(0.0, h, 37):
        assert cyc.y(t + h) == pytest.approx(-cyc.y(t), abs=1e-12)
    assert cyc.y(h - p.L) == pytest.approx(eps, abs=1e-12)
    assert cyc.y(2 * h - p.L) == pytest.approx(-eps, abs=1e-12)
    # the refined peak bounds any sample and agrees with a fine grid
    grid = max(abs(cyc.y(t)) for t in np.linspace(0, 2 * h, 4001))
    assert grid <= a + 1e-12
    assert grid == pytest.approx(a, rel=1e-6)


def test_ultimate_point():
    p = R.Plant(*HEATER)
    wu, Ku = p.ultimate()
    G = p.G(wu)
    assert G.real == pytest.approx(-1.0 / Ku, rel=1e-12)
    assert abs(G.imag) < 1e-12 * abs(G)


def test_describing_function_limits_for_fopdt():
    # lag-dominant: a -> K d L / T, Ku -> (pi/2) T / (K L)  =>  ratio 8/pi^2
    p = R.Plant(1.0, 1.0, 0.0, 1e-4)
    h, a, _ = R.relay_cycle(p, 1.0)
    assert (4 / (np.pi * a)) / p.ultimate()[1] == pytest.approx(8 / np.pi**2, rel=1e-3)
    # delay-dominant: a -> K d, Ku -> 1/K  =>  ratio 4/pi
    p = R.Plant(1.0, 1.0, 0.0, 500.0)
    h, a, _ = R.relay_cycle(p, 1.0)
    assert (4 / (np.pi * a)) / p.ultimate()[1] == pytest.approx(4 / np.pi, rel=1e-4)
    assert np.pi / h == pytest.approx(p.ultimate()[0], rel=2e-3)


@pytest.mark.parametrize("N", [None, 10.0, 20.0])
@pytest.mark.parametrize("pm", [30.0, 45.0, 55.0])
def test_pm_design_exact_from_true_point(N, pm):
    p = R.Plant(*HEATER)
    wu, Ku = p.ultimate()
    Kp, Ti, Td = R.pm_pid(Ku, wu, pm, N=N)
    L = R.pid_frf(wu, Kp, Ti, Td, N) * p.G(wu)
    assert L == pytest.approx(-np.exp(1j * np.radians(pm)), abs=1e-12)
    assert R.margins(p, Kp, Ti, Td, N=N)[0] == pytest.approx(pm, abs=1e-8)


def test_filter_limits_reachable_phase():
    # with N = 10 and Ti = 4 Td the controller can lead at most 55.67 deg
    with pytest.raises(ValueError):
        R.pm_pid(1.0, 1.0, 56.0, N=10.0)
    R.pm_pid(1.0, 1.0, 55.6, N=10.0)


def test_ideal_pm_rule_closed_form():
    Kp, Ti, Td = R.pm_pid(2.0, 0.5, 45.0, alpha=4.0)
    x = 0.5 * Td
    assert Kp == pytest.approx(2.0 / np.sqrt(2))
    assert x - 1 / (4 * x) == pytest.approx(1.0, abs=1e-14)


def test_pid_simulation_settles_and_rejects_load():
    p = R.Plant(*HEATER)
    wu, Ku = p.ultimate()
    Kp, Ti, Td = R.pm_pid(Ku, wu, 45.0, N=10.0)
    t, y, u, iae_sp, iae_ld, os_ = R.simulate_pid(p, Kp, Ti, Td, N=10.0)
    assert abs(y[-1] - 1.0) < 1e-4
    # steady control effort cancels the 1 W load: u -> 1/K - 1
    assert u[-1] == pytest.approx(1 / HEATER[0] - 1.0, abs=1e-4)


def test_delay_free_ideal_relay_rejected():
    with pytest.raises(ValueError):
        R.relay_cycle(R.Plant(1.0, 1.0, 0.5, 0.0), 1.0, 0.0)
