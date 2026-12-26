# Astron Built this AP
# Project 128 | Attitude control | PWPF thruster modulation and attitude limit cycles
# Author: Aditya (aditya-astron)
# Date: 2026-12-26 IST
#
# Verification: hand-computed pulse times, the event-driven open loop and the
# matrix-exponential closed loop against an independent DOP853 hybrid
# integration, the limit-cycle closed forms, and momentum bookkeeping.

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from pwpf import (Modulator, Axis, ClosedLoop, open_loop_pulses, pulses,
                  steady_fuel_rate, firing_angle, pwpf_width, schmitt_width,
                  symmetric_rate, two_sided_cycle, one_sided_threshold,
                  one_sided_fuel_rate, G0)

M = Modulator()


def test_hand_values():
    # E = 0.5: on phase decays toward Km(E-1) = -2.25, off phase rises to 2.25.
    assert M.t_on(0.5) == pytest.approx(0.15 * np.log(2.70 / 2.40), rel=1e-14)
    assert M.t_off(0.5) == pytest.approx(0.15 * np.log(2.10 / 1.80), rel=1e-14)
    assert 1e3 * M.t_on(0.5) == pytest.approx(17.6675, abs=1e-4)
    assert 1e3 * M.t_off(0.5) == pytest.approx(23.1226, abs=1e-4)
    assert M.dead_zone == pytest.approx(0.1)
    assert M.saturation == pytest.approx(1.0 + 1.0 / 30.0)
    # min pulse: -tau ln(1 - h / (Uon + Km (1 - E_d))) = -0.15 ln(1 - 0.3/4.5)
    assert M.min_pulse() == pytest.approx(-0.15 * np.log(1 - 0.3 / 4.5), rel=1e-14)


def test_min_pulse_small_h_limit():
    for h in (0.1, 0.01, 0.001):
        m = Modulator(Uon=0.45, Uoff=0.45 - h)
        assert m.min_pulse() / m.min_pulse_approx() == pytest.approx(1.0, abs=1.2 * h / 4)


def test_dead_zone_and_saturation():
    assert open_loop_pulses(M, 0.0999, 100.0) == []
    ev = open_loop_pulses(M, 1.034, 100.0)
    assert len(ev) == 1 and ev[0][1] == 1          # turns on and never off
    assert len(open_loop_pulses(M, 0.1001, 100.0)) > 2
    assert len(open_loop_pulses(M, 1.033, 100.0)) > 2


def hybrid_reference(rhs, guard_fn, guards, x0, t_end):
    """Independent hybrid integration: DOP853 with event location, restarted
    at every switch. Returns the switch times."""
    t, x, u, switches = 0.0, np.array(x0, float), 0, []
    while t < t_end:
        hit = [nu for level, sgn, nu in guards(u) if sgn * (guard_fn(x) - level) >= 0]
        if hit:                       # already past a threshold: switch now
            u = hit[0]
            switches.append(t)
            continue
        evs = []
        for level, sgn, nu in guards(u):
            def ev(t_, y, level=level):
                return guard_fn(y) - level
            ev.terminal = True
            ev.direction = sgn
            evs.append((ev, nu))
        sol = solve_ivp(lambda t_, y: rhs(y, u), (t, t_end), x, method="DOP853",
                        events=[e for e, _ in evs], rtol=1e-12, atol=1e-14)
        if sol.status != 1:
            break
        k = next(i for i, te in enumerate(sol.t_events) if len(te))
        t, x = sol.t_events[k][0], sol.y_events[k][0]
        u = evs[k][1]
        switches.append(t)
    return np.array(switches)


def test_open_loop_against_ode():
    E = 0.3
    rhs = lambda y, u: np.array([(M.Km * (E - u) - y[0]) / M.tau])

    def guards(u):
        return [(M.Uon, 1, 1)] if u == 0 else [(M.Uoff, -1, 0)]

    ref = hybrid_reference(rhs, lambda y: y[0], guards, [0.0], 1.0)
    exact = np.array([t for t, _ in open_loop_pulses(M, E, 1.0)])
    assert len(ref) == len(exact) > 30
    assert np.max(np.abs(ref - exact)) < 1e-9
    # steady pulses equal the closed forms
    d = np.diff(exact)
    assert np.allclose(d[2::2], M.t_on(E), atol=1e-13)
    assert np.allclose(d[3::2], M.t_off(E), atol=1e-13)


@pytest.mark.parametrize("kind", ["pwpf", "schmitt"])
def test_closed_loop_against_ode(kind):
    ax = Axis(torque_dist=3e-3)
    cl = ClosedLoop(ax, M, ref=np.radians(5.0), kind=kind)
    sim = cl.simulate([0.0, 0.0, 0.0], 40.0)
    exact = np.array([t for t, _, _ in sim["log"]])

    def rhs(y, u):
        e = -(ax.kp * (y[0] - cl.ref) + ax.kd * y[1]) / ax.torque
        df = (M.Km * (e - u) - y[2]) / M.tau if kind == "pwpf" else 0.0
        return np.array([y[1], (ax.torque * u + ax.torque_dist) / ax.inertia, df])

    ref = hybrid_reference(rhs, cl.guard, cl.guards, [0.0, 0.0, 0.0], 40.0)
    assert len(exact) == len(ref) > 10
    assert np.max(np.abs(exact - ref)) < 1e-7


def test_propagator_double_integrator():
    ax = Axis(kp=0.0, kd=0.0)
    cl = ClosedLoop(ax, M)
    x = cl.propagate_uncached(np.array([0.1, 0.002, 0.0]), 1, 7.0)
    alpha = ax.torque / ax.inertia
    assert x[0] == pytest.approx(0.1 + 0.002 * 7 + 0.5 * alpha * 49, rel=1e-13)
    assert x[1] == pytest.approx(0.002 + alpha * 7, rel=1e-13)


@pytest.mark.parametrize("kind", ["pwpf", "schmitt"])
def test_two_sided_cycle_matches_theory(kind):
    ax = Axis()
    a = symmetric_rate(ax, M, kind)
    w = (pwpf_width if kind == "pwpf" else schmitt_width)(ax, M, a)
    th = firing_angle(ax, M, a, kind)
    cyc = two_sided_cycle(ax, th, w)
    x0 = [0.0, -a, M.Km * ax.kd * a / ax.torque if kind == "pwpf" else 0.0]
    sim = ClosedLoop(ax, M, kind=kind).simulate(x0, 3.5 * cyc["period"])
    p = pulses(sim["log"])
    tol = 2e-6 if kind == "pwpf" else 1e-9
    assert p[2][0] - p[0][0] == pytest.approx(cyc["period"], rel=tol)
    assert p[1][1] == pytest.approx(w, rel=tol)
    assert abs(sim["log"][0][2][0]) == pytest.approx(th, rel=tol)
    assert steady_fuel_rate(ax, p, 0.0) == pytest.approx(cyc["fuel_rate"], rel=tol)


def test_schmitt_symmetric_cycle_closed_form():
    # With these gains the symmetric Schmitt cycle has W = 2a/alpha exactly
    # and theta_f = (F L E_d - kd a)/kp; check against the quadratic.
    ax = Axis()
    a = symmetric_rate(ax, M, "schmitt")
    alpha = ax.torque / ax.inertia
    W = 2 * a / alpha
    resid = 0.5 * ax.kp * alpha * W**2 + (ax.kd * alpha - ax.kp * a) * W - ax.torque * M.h / M.Km
    assert abs(resid) < 1e-12


def test_one_sided_fuel_rate_equals_momentum_bound():
    ax = Axis(torque_dist=1e-4)
    sim = ClosedLoop(ax, M).simulate([0.0, 0.0, 0.0], 3000.0)
    p = pulses(sim["log"])
    assert all(s == -1 for _, _, s in p[1:])
    bound = one_sided_fuel_rate(ax)
    assert bound == pytest.approx(1e-4 / (G0 * 220.0))
    # Over a finite window the drift rate before the first and last pulse can
    # differ by up to one pulse's dw, so the error is at most ~1 pulse in n.
    for t_end in (3000.0, 12000.0):
        sim = ClosedLoop(ax, M).simulate([0.0, 0.0, 0.0], t_end)
        p = pulses(sim["log"])
        n = sum(1 for q in p if q[0] >= 500.0)
        rate = steady_fuel_rate(ax, p, 500.0)
        assert abs(rate / bound - 1.0) < 1.0 / n
    # exactly: (negative) thruster impulse + disturbance impulse = I * (change in rate)
    q = [x for x in p if x[0] >= 500.0]
    w_before = {round(t, 9): x[1] for t, _, x in sim["log"] if _ != 0}
    dwr = w_before[round(q[-1][0], 9)] - w_before[round(q[0][0], 9)]
    impulse = ax.torque * sum(x[1] for x in q[:-1])
    assert impulse == pytest.approx(
        ax.torque_dist * (q[-1][0] - q[0][0]) - ax.inertia * dwr, rel=1e-9)


def test_one_sided_threshold():
    base = Axis()
    a = symmetric_rate(base, M)
    w = pwpf_width(base, M, a)
    td = one_sided_threshold(base, w, firing_angle(base, M, a))
    for scale, one_sided in ((0.7, False), (1.4, True)):
        ax = Axis(torque_dist=scale * td)
        sim = ClosedLoop(ax, M).simulate([0.0, 0.0, 0.0], 12000.0)
        signs = {s for t, _, s in pulses(sim["log"]) if t > 3000.0}
        assert (signs == {-1}) == one_sided


@pytest.mark.parametrize("kind", ["pwpf", "schmitt"])
def test_momentum_and_fuel_bookkeeping(kind):
    ax = Axis(torque_dist=-5e-4)
    sim = ClosedLoop(ax, M, ref=np.radians(3.0), kind=kind).simulate(
        [0.0, 0.0, 0.0], 400.0)
    p = pulses(sim["log"])
    impulse = sum(ax.torque * w * s for _, w, s in p)
    if sim["u"][-1] != 0:             # pulse still on at the end
        impulse += ax.torque * sim["u"][-1] * (sim["t"][-1] - sim["log"][-1][0])
    dh = ax.inertia * (sim["x"][-1, 1] - sim["x"][0, 1])
    assert impulse + ax.torque_dist * 400.0 == pytest.approx(dh, abs=1e-10)
    assert sim["fuel"] == pytest.approx(ax.mdot * sim["on_time"].sum())
