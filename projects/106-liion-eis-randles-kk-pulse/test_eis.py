# Astron Built this AP
# Project 106 | Spacecraft power systems | Li-ion cell impedance spectroscopy: CNLS fit, Kramers-Kronig check and pulse resistance
# Author: Aditya (aditya-astron)
# Date: 2026-12-15 IST
"""Checks: element limits and closed forms, Talbot inversion against exact
step responses, CNLS recovery and its covariance, Lin-KK acceptance and
rejection."""

import numpy as np
import eis

P = np.array([0.4e-6, 0.020, 0.015, 1.5, 0.85, 0.030, 300.0])
F = eis.freq_grid(1e4, 1e-3, 10)
S = 2j * np.pi * F


def test_coth_over_continuous_at_switch():
    x = np.array([0.999e-3, 1.001e-3]) * np.exp(1j * np.pi / 4)
    direct = 1 / np.tanh(x) / x
    assert np.allclose(eis.coth_over(x), direct, rtol=1e-9)


def test_warburg_limits():
    Rd, tau = 0.03, 300.0
    # low frequency: Rd/3 in series with C_int = tau/Rd
    s = 2j * np.pi * np.array([1e-7, 1e-6])
    zw = eis.z_warburg_reflective(s, Rd, tau)
    assert np.allclose(zw, Rd / 3 + Rd / (s * tau), rtol=1e-6)
    # high frequency: semi-infinite Warburg Rd / sqrt(s tau), 45 deg line
    s = 2j * np.pi * np.array([1.0, 10.0])
    zw = eis.z_warburg_reflective(s, Rd, tau)
    assert np.allclose(zw, Rd / np.sqrt(s * tau), rtol=1e-12)
    assert np.allclose(np.angle(zw), -np.pi / 4)


def test_zarc_apex():
    # Rct || CPE: peak -Im = (Rct/2) tan(n pi/4) at f = 1/(2 pi (Rct Q)^(1/n))
    Rct, Q, n = 0.015, 1.5, 0.85
    p = [0.0, 0.0, Rct, Q, n, 1e-15, 1e6]
    f = np.logspace(0, 2, 20001)
    z = eis.z_cell(2j * np.pi * f, p)
    k = np.argmax(-z.imag)
    assert np.isclose(f[k], 1 / (2 * np.pi * (Rct * Q) ** (1 / n)), rtol=1e-3)
    assert np.isclose(-z.imag[k], Rct / 2 * np.tan(n * np.pi / 4), rtol=1e-7)


def test_cpe_n1_is_capacitor():
    s = S
    p = [0.0, 0.01, 0.02, 3.0, 1.0, 1e-15, 1e6]
    assert np.allclose(eis.z_cell(s, p), eis.z_nrc(s, 0.01, [(0.02, 3.0)]), rtol=1e-12)


def test_talbot_rc_and_warburg():
    t = np.array([1e-3, 0.1, 1.0, 10.0, 100.0, 1000.0])
    v = eis.step_response(lambda s: eis.z_nrc(s, 0.0, [(0.01, 50.0)]), t)
    assert np.max(np.abs(v - 0.01 * (1 - np.exp(-t / 0.5)))) < 1e-13
    v = eis.step_response(lambda s: eis.z_warburg_reflective(s, 0.03, 300.0), t)
    assert np.max(np.abs(v - eis.warburg_step_exact(t, 0.03, 300.0))) < 1e-13


def test_warburg_short_time_sqrt_law():
    # t << tau: semi-infinite diffusion, v/I = 2 Rd sqrt(t / (pi tau))
    t = np.array([1e-3, 1e-2, 1.0])
    v = eis.warburg_step_exact(t, 0.03, 300.0)
    assert np.allclose(v, 2 * 0.03 * np.sqrt(t / (np.pi * 300.0)), rtol=1e-12)


def test_cell_step_long_time_asymptote():
    # n = 1: double layer Q shares charge with C_int, Zf = R + 1/(s C) gives
    # v/I -> R0 + R C^2/(C+Q)^2 + t/(C+Q), R = Rct + Rd/3, C = tau/Rd.
    # (With n < 1 the CPE admittance Q s^(n-1) keeps growing as s -> 0, so
    # there is no clean asymptote; that is a known artefact of the CPE.)
    p = P.copy()
    p[4] = 1.0
    L, R0, Rct, Q, n, Rd, tau = p
    R, C = Rct + Rd / 3, tau / Rd
    t = np.array([3000.0, 6000.0])
    v = eis.step_response(lambda s: eis.z_cell(s, p), t)
    assert np.allclose(v, R0 + R * C**2 / (C + Q) ** 2 + t / (C + Q), rtol=1e-9)


def test_cnls_recovers_noiseless():
    z = eis.z_cell(S, P)
    p0 = P * np.array([3, 1.5, 0.5, 3, 1.1, 2, 0.3])
    p, *_ = eis.fit_cnls(F, z, p0)
    assert np.allclose(p, P, rtol=1e-8)


def test_cnls_scatter_matches_crb():
    rng = np.random.default_rng(3)
    z = eis.z_cell(S, P)
    est = np.array([eis.fit_cnls(F, eis.add_noise(z, 0.002, rng), P)[0] for _ in range(80)])
    mc = np.std(np.log(est), axis=0, ddof=1)
    crb = eis.fisher_sigma(F, P, 0.002)
    # 80 samples: std of the std estimate ~8 %
    assert np.all(np.abs(mc / crb - 1) < 0.3)


def test_kk_accepts_causal_rejects_noncausal():
    z = eis.z_cell(S, P)
    M, zf, Rk, mu, rr, ri = eis.lin_kk_auto(F, z)
    assert np.max(np.abs(np.r_[rr, ri])) < 2e-3
    _, c2, dof, pv = eis.kk_chi2(F, eis.add_noise(z, 0.002, np.random.default_rng(1)), 0.002)
    assert pv > 0.01
    # complex conjugate = time-reversed response: no Voigt network fits it
    _, _, _, rr, ri = eis.lin_kk(F, np.conj(z), 25)
    assert np.sqrt(np.mean(rr**2 + ri**2)) > 0.05


def test_kk_residual_grows_with_drift():
    rms = []
    for a in (0.0, 0.05, 0.2):
        zd = eis.z_cell_drifting(F, P, a)
        _, _, _, rr, ri = eis.lin_kk(F, zd, 22)
        rms.append(np.sqrt(np.mean(rr**2 + ri**2)))
    assert rms[0] < 1e-3 and rms[0] < rms[1] < rms[2]


def test_ecm_series_cap_and_sweep_time():
    q = [0.0, 0.01, 1000.0, 0.005, 2.0]
    s = np.array([2j * np.pi * 0.1])
    assert np.isclose(eis.z_ecm(s, q, 1)[0], 0.01 + 0.005 / (1 + s[0] * 0.01) + 1 / (s[0] * 1000.0))
    f = np.array([10.0, 1.0])
    tm, T = eis.sweep_times(f, cycles=3, overhead=1)
    assert np.isclose(T, 1.3 + 4.0) and np.allclose(tm, [0.65, 1.3 + 2.0])
