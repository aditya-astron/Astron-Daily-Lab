# Astron Built this AP
# Project 097 | Electronics and Circuit Analysis | Harness reflections and termination: Bergeron, FDTD and Laplace-domain line solvers
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""Verification of the three line solvers against closed forms and against
each other. Run: python -m pytest -q"""
import numpy as np
import pytest
from scipy.special import erfc, ndtr

from study import prbs7
from tline import (C0, MU0, ErfEdge, Line, Load, bergeron, edge_metrics,
                   fdtd, invert_laplace, laplace_response, lattice_resistive,
                   twisted_pair_skin)

Z0, VEL, TD = 100.0, 0.7 * C0, 10e-9


def test_erf_edge_rise_time():
    e = ErfEdge.step(2e-9)
    t = np.linspace(0, 20e-9, 200001)
    m = edge_metrics(t, e(t), 1.0)
    assert m["rise"] == pytest.approx(2e-9, rel=1e-6)
    assert e(0.0) < 1e-9


@pytest.mark.parametrize("rl", [np.inf, 150.0, 47.0, 100.0])
def test_bergeron_matches_lattice(rl):
    vs = ErfEdge.step(1e-9)
    t, _, v2 = bergeron(Z0, TD, 20.0, Load(rl), vs, 30 * TD, m=50)
    assert np.abs(v2 - lattice_resistive(Z0, TD, 20.0, rl, vs, t)).max() < 1e-9


def test_laplace_matches_lattice():
    vs = ErfEdge.step(1e-9)
    line = Line(Z0, VEL, VEL * TD)
    t, _, v2 = laplace_response(line, 20.0, Load(150.0), vs, 30 * TD, 0.02e-9)
    assert np.abs(v2 - lattice_resistive(Z0, TD, 20.0, 150.0, vs, t)).max() < 1e-8


def test_capacitive_load_closed_form():
    # matched source, pure C load: V2 = erf edge through 1/(1 + s Z0 C),
    # i.e. Phi(u/sg) - exp(sg^2/(2 tc^2) - u/tc) Phi((u - sg^2/tc)/sg)
    c = 20e-12
    tc = Z0 * c
    vs = ErfEdge.step(1e-9)
    t, _, v2 = bergeron(Z0, TD, Z0, Load(np.inf, [(0.0, c)]), vs, 6 * TD, m=400)
    sg = vs.tau
    u = t - TD - vs.t0s[0]
    ref = ndtr(u / sg) - np.exp(sg ** 2 / (2 * tc ** 2) - u / tc) * ndtr((u - sg ** 2 / tc) / sg)
    assert np.abs(v2 - ref).max() < 2e-5


def test_bergeron_second_order_with_reactive_load():
    vs = ErfEdge.step(1e-9)
    ld = Load(12e3, [(0.0, 5e-12)])
    line = Line(Z0, VEL, VEL * TD)
    errs = []
    for m in (50, 100, 200):
        t, _, v2 = bergeron(Z0, TD, 20.0, ld, vs, 20 * TD, m=m)
        _, _, l2 = laplace_response(line, 20.0, ld, vs, 20 * TD, TD / m)
        n = min(len(v2), len(l2))
        errs.append(np.abs(v2[:n] - l2[:n]).max())
    assert errs[-1] < 1e-3
    assert np.log2(errs[0] / errs[1]) == pytest.approx(2, abs=0.1)
    assert np.log2(errs[1] / errs[2]) == pytest.approx(2, abs=0.1)


def test_ac_termination_bit_pattern_from_dc_state():
    bits = [1, 0, 1, 1, 0, 0, 0, 1]
    src = ErfEdge.bits(bits, 40e-9, 1e-9)
    ld = Load(np.inf, [(100.0, 220e-12), (0.0, 5e-12)])
    t, _, v2 = bergeron(Z0, TD, 20.0, ld, src, 360e-9, m=200)
    _, _, l2 = laplace_response(Line(Z0, VEL, VEL * TD), 20.0, ld, src, 360e-9, TD / 200)
    n = min(len(v2), len(l2))
    assert v2[0] == -1.0
    assert np.abs(v2[:n] - l2[:n]).max() < 5e-4


def test_parallel_termination_dc_level_and_no_ringing():
    vs = ErfEdge.step(1e-9)
    t, _, v2 = bergeron(Z0, TD, 20.0, Load(100.0), vs, 10 * TD, m=50)
    assert v2[-1] == pytest.approx(100 / 120, abs=1e-12)
    assert v2.max() <= 100 / 120 + 1e-12


def test_fdtd_converges_to_laplace_second_order():
    line = Line(Z0, VEL, 2.0, r_dc=1.0, g=2e-4)
    vs = ErfEdge.step(1e-9)
    tl, _, l2 = laplace_response(line, 20.0, Load(150.0, [(0.0, 5e-12)]), vs, 100e-9, 0.01e-9)
    errs = []
    for nz in (100, 200, 400):
        t, _, f2 = fdtd(line, 20.0, 150.0, 5e-12, vs, 100e-9, nz=nz)
        errs.append(np.abs(f2 - np.interp(t, tl, l2)).max())
    assert errs[-1] < 1e-3
    assert np.log2(errs[1] / errs[2]) == pytest.approx(2, abs=0.15)


def test_inverse_laplace_non_rational_kernel():
    a = 2e-4
    t, f = invert_laplace(lambda s: np.exp(-a * np.sqrt(s)) / s, 200e-9, 0.02e-9)
    ref = erfc(a / (2 * np.sqrt(np.maximum(t, 1e-300))))
    assert np.abs(f - ref).max() < 1e-9


def test_skin_effect_line_approaches_erfc():
    # matched ends, negligible DC resistance: V2 -> 0.5 erfc(a / 2 sqrt(t - Td))
    _, k = twisted_pair_skin(0.2555e-3)
    line = Line(Z0, VEL, 30.0, r_dc=1e-9, k_skin=k)
    vs = ErfEdge.step(0.02e-9)
    t, _, v2 = laplace_response(line, Z0, Load(Z0), vs, line.td + 2e-6, 0.005e-9)
    a = k * line.length / (2 * Z0)
    u = t - line.td - vs.t0s[0]
    ref = np.where(u > 0, 0.5 * erfc(a / (2 * np.sqrt(np.abs(u) + 1e-300))), 0.0)
    sel = u > 1e-9
    assert np.abs(v2[sel] - ref[sel]).max() < 2e-3


def test_wire_resistance_hand_values():
    r = 0.2555e-3
    r_dc, k = twisted_pair_skin(r)
    assert r_dc / 2 == pytest.approx(84.2e-3, rel=5e-3)        # 24 AWG table
    f = 10e6
    delta = 1 / np.sqrt(np.pi * f * MU0 * 5.8e7)
    assert delta == pytest.approx(20.9e-6, rel=5e-3)
    r_hf = 1 / (2 * np.pi * r * 5.8e7 * delta)                 # per conductor
    r_model = np.real(np.sqrt(r_dc ** 2 + k ** 2 * 2j * np.pi * f)) / 2
    # the sqrt(Rdc^2 + K^2 s) blend sits between the pure skin value and
    # Wheeler's Rdc (r / 2 delta + 1/4) at r / delta = 12
    assert r_hf < r_model < r_hf + r_dc / 2 / 4
    assert r_model == pytest.approx(r_hf, rel=1e-2)


def test_prbs7():
    b = prbs7(254)
    assert np.array_equal(b[:127], b[127:])
    assert b[:127].sum() == 64
