# Astron Built this AP
# Project 140 | Spacecraft power systems | Passive cell balancing of a LEO Li-ion string
# Author: Aditya (aditya-astron)
# Date: 2027-01-01 IST
#
# Run: python3 -m pytest -q

import numpy as np
import pytest

import balance as B

STR = B.reference_string()
Q0 = 0.65 * STR.cap_ah
ORB = B.Orbit()


def run(bal, days=60, string=STR, q0=Q0, dt=10.0):
    return B.simulate(string, q0, days, ORB, bal, dt)


def excess_bleed(r, string=STR):
    return B.steady_bleed(r, 300, ORB.period_s).sum() - B.ideal_bleed(string).sum()


def test_ocv_table_kernel_and_inverse():
    s = np.linspace(-0.05, 1.05, 2001)
    v = B.ocv(s)
    assert np.all(np.diff(v) > 0)
    assert np.allclose(B.ocv(B.SOC_PTS), B.OCV_PTS, atol=1e-12)
    nb = np.array([B._ocv_nb(x, B._BRK, B._COEF, B._SLOPE0, B._SLOPE1) for x in s])
    assert np.max(np.abs(nb - v)) < 1e-12
    inside = s[(s > 0) & (s < 1)]
    assert np.max(np.abs(B.soc_from_ocv(B.ocv(inside)) - inside)) < 1e-12


def test_usable_capacity_matches_coulomb_count():
    rng = np.random.default_rng(3)
    for _ in range(6):
        cap = 5.0 * (1 + 0.03 * rng.standard_normal(8))
        q = cap * rng.uniform(0.3, 0.9, 8)
        assert B.usable_capacity(q, cap) == pytest.approx(B.usable_capacity_bruteforce(q, cap), abs=2e-5)
    cap = STR.cap_ah
    assert B.usable_capacity(0.42 * cap, cap) == pytest.approx(cap.min(), abs=1e-12)


def test_unbalanced_drift_is_exactly_the_leak_mismatch():
    r = run(B.Balancer("none"), days=200)
    t_h = len(r["days"]) * ORB.period_s / 3600
    dq = r["q"] - Q0
    expect = -(STR.i_leak - STR.i_leak[0]) * t_h
    assert np.max(np.abs((dq - dq[0]) - expect)) < 1e-8


@pytest.mark.parametrize("policy", ["cv", "charge", "ocv", "ocv-cv"])
def test_charge_ledger_closes(policy):
    r = run(B.Balancer(policy, delta=0.002), days=20)
    lhs = r["q"] - Q0
    rhs = r["q_in"].sum() - r["q_bleed"].sum(axis=0) - r["q_leak"].sum(axis=0)
    assert np.max(np.abs(lhs - rhs)) < 1e-9


@pytest.mark.parametrize("policy", ["cv", "charge", "ocv"])
def test_steady_state_equal_loss_rate(policy):
    # Periodic steady state: bleed + leak is the same for every cell, whatever
    # the common-mode part of the bleed is
    r = run(B.Balancer(policy, delta=0.002), days=120)
    n = 1500
    loss = (r["q_bleed"][-n:] + r["q_leak"][-n:]).sum(axis=0) * 3600 / (n * ORB.period_s)
    assert np.ptp(loss) < 2e-3 * loss.mean()


def test_ir_compensated_taper_balancing_is_ideal():
    dl = 0.002
    r = run(B.Balancer("ocv-cv", delta=dl), days=120)
    bl = B.steady_bleed(r, 500, ORB.period_s)
    assert np.max(np.abs(bl - B.ideal_bleed(STR))) < 1e-6
    st = r["q_top"][-1] / STR.cap_ah
    assert np.ptp(st) == pytest.approx(dl / float(B.docv(st.mean())), rel=0.05)
    assert B.usable_capacity(r["q_top"][-1], STR.cap_ah) == pytest.approx(STR.cap_ah.min(), abs=1e-9)


def test_terminal_voltage_balancing_fights_ir_spread():
    bad = run(B.Balancer("cv", delta=0.002), days=90)
    assert excess_bleed(bad) > 10 * B.ideal_bleed(STR).sum()
    eq_r = B.String(STR.cap_ah, np.full(8, STR.r0.mean()), STR.i_leak)
    good = run(B.Balancer("cv", delta=0.002), days=90, string=eq_r)
    assert abs(excess_bleed(good, eq_r)) < 2e-6


@pytest.mark.parametrize("policy,window", [("ocv", "sun"), ("ocv-cv", "cv")])
def test_capacity_fight_threshold_brackets_onset(policy, window):
    r = run(B.Balancer("ocv-cv", delta=0.002), days=20)
    s_top = (r["q_top"][-1] / STR.cap_ah).mean()
    win = r["i_trace"] > 0 if window == "sun" else r["cv_trace"] > 0
    pred = B.capacity_fight_threshold(STR, s_top, r["i_trace"], win, 10.0)
    assert excess_bleed(run(B.Balancer(policy, delta=0.8 * pred))) > 1e-4
    assert abs(excess_bleed(run(B.Balancer(policy, delta=1.2 * pred)))) < 2e-6


@pytest.mark.parametrize("rb", [330.0, 1000.0])
def test_recovery_time_estimate(rb):
    q0 = Q0.copy()
    q0[3] += 0.08 * STR.cap_ah[3]
    r = run(B.Balancer("ocv-cv", delta=0.002, r_bleed=rb), days=40, q0=q0)
    st = r["q_top"] / STR.cap_ah
    n_rec = np.nonzero(np.ptp(st, axis=1) < 0.01)[0][0] + 1
    est = B.recovery_orbits((np.ptp(st[0]) - 0.01) * STR.cap_ah.mean(), rb, 4.08, r["t_cv"][-1])
    assert n_rec == pytest.approx(est, rel=0.1)


def test_step_size_convergence():
    a = run(B.Balancer("ocv-cv", delta=0.002), days=90, dt=10.0)
    b = run(B.Balancer("ocv-cv", delta=0.002), days=90, dt=5.0)
    sa, sb = [np.ptp(x["q_top"][-1] / STR.cap_ah) for x in (a, b)]
    assert sa == pytest.approx(sb, rel=0.03)
    qa, qb = a["q_in"][-100:].mean(), b["q_in"][-100:].mean()
    assert qa == pytest.approx(qb, abs=1e-4)


def test_bad_step_rejected():
    with pytest.raises(ValueError):
        run(B.Balancer("none"), days=1, dt=7.0)
