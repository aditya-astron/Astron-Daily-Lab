# Astron Built this AP
# Project 113 | Telemetry and error correction | CRC-aided polar codes for short telecommand frames
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
import itertools

import numpy as np

import polar as P


def test_transform_matches_kron_and_is_involution():
    rng = np.random.default_rng(0)
    G = P.generator_matrix(32)
    u = rng.integers(0, 2, (50, 32)).astype(np.uint8)
    assert np.array_equal(P.polar_transform(u), u @ G % 2)
    assert np.array_equal(P.polar_transform(P.polar_transform(u)), u)  # G^2 = I


def test_crc_reference_values():
    # CRC-8 (poly 0x07, init 0) of ASCII "123456789" is 0xF4
    msg = np.unpackbits(np.frombuffer(b"123456789", dtype=np.uint8))
    assert int("".join(map(str, P.CRC8.bits(msg))), 2) == 0xF4
    rng = np.random.default_rng(1)
    for _ in range(20):
        m = rng.integers(0, 2, 64)
        w = P.CRC11.append(m)
        assert P.CRC11.check(w)
        w[rng.integers(75)] ^= 1
        assert not P.CRC11.check(w)    # every single-bit error is detected


def test_f_llr_exact():
    a = np.linspace(-30, 30, 41)[:, None]
    b = np.linspace(-25, 25, 37)[None, :]
    # the same function as ln((1 + e^{a+b}) / (e^a + e^b)), stable everywhere
    ref = np.logaddexp(0, a + b) - np.logaddexp(a, b)
    assert np.max(np.abs(P.f_llr(a, b) - ref)) < 1e-12
    # direct tanh form where it is still well conditioned
    s, t = a[10:31], b[:, 9:28]
    direct = 2 * np.arctanh(np.tanh(s / 2) * np.tanh(t / 2))
    assert np.max(np.abs(P.f_llr(s, t) - direct)) < 1e-9


def test_bec_construction_matches_genie_monte_carlo():
    n, N, eps, T = 4, 16, 0.4, 20000
    z = P.bec_bhattacharyya(n, eps)
    assert abs(z.mean() - eps) < 1e-12             # capacity is conserved
    rng = np.random.default_rng(2)
    cnt = np.zeros(N)
    for _ in range(T):
        u = rng.integers(0, 2, N).astype(np.uint8)
        llr = np.where(P.polar_transform(u) == 0, 50.0, -50.0)
        llr[rng.random(N) < eps] = 0.0
        cnt += P.genie_bit_llrs(u, llr) == 0
    sd = np.sqrt(z * (1 - z) / T)
    assert np.all(np.abs(cnt / T - z) < 4.5 * sd + 1e-12)


def test_phi_approximation():
    for m in [0.5, 2.0, 8.0, 20.0, 60.0]:
        assert abs(P.phi(np.array([m]))[0] / P.phi_exact(m) - 1) < 0.03
    y = np.array([0.9, 0.3, 1e-3, 1e-8])
    assert np.allclose(P.phi(P.phi_inv(y)), y, rtol=1e-9)


def test_unpruned_list_is_ml_and_pm_identity():
    rng = np.random.default_rng(3)
    N, K = 16, 8
    info = P.info_set(P.bec_bhattacharyya(4, 0.5), K)
    G = P.generator_matrix(N)
    U = np.zeros((2 ** K, N), dtype=np.uint8)
    U[:, info] = np.array(list(itertools.product([0, 1], repeat=K)))
    S = 1 - 2.0 * (U @ G % 2)
    dec = P.SCList(N, info, L=2 ** K)
    for _ in range(50):
        llr = 2 * (S[rng.integers(2 ** K)] + 0.9 * rng.standard_normal(N)) / 0.81
        uh, ul, pm = dec.decode(llr, return_list=True)
        assert np.array_equal(uh, U[np.argmax(S @ llr)])
        sl = 1 - 2.0 * (ul @ G % 2)
        assert np.allclose(pm - pm[0], 0.5 * (sl[0] - sl) @ llr, atol=1e-9)
        assert np.isclose(P.path_metric(uh, llr), pm[0])


def _reference_scl(llr, info, L):
    """Naive list decoder: full path copies, bit LLRs recomputed per path."""
    N = len(llr)
    frozen = np.ones(N, bool)
    frozen[info] = False
    paths = [(0.0, np.zeros(N, np.uint8))]
    for i in range(N):
        new = []
        for pm, u in paths:
            l = P.genie_bit_llrs(u, llr)[i]   # depends only on u[:i]
            for b in ((0,) if frozen[i] else (0, 1)):
                v = u.copy()
                v[i] = b
                new.append((pm + np.logaddexp(0, -(1 - 2 * b) * l), v))
        new.sort(key=lambda t: t[0])
        paths = new[:L]
    return paths


def test_list_decoder_matches_naive_reference():
    rng = np.random.default_rng(4)
    N = 32
    info = P.info_set(P.bec_bhattacharyya(5, 0.5), 16)
    for _ in range(40):
        llr = 2 * rng.normal(1, 1.5, N)
        for L in (1, 2, 4, 8):
            u, ul, pm = P.SCList(N, info, L).decode(llr, return_list=True)
            ref = _reference_scl(llr, info, L)
            assert np.allclose(pm, [p for p, _ in ref], atol=1e-10)
            assert np.array_equal(u, ref[0][1])


def test_noiseless_decoding_and_crc_selection():
    rng = np.random.default_rng(5)
    N, K = 128, 64
    sig = np.sqrt(1 / (2 * 0.5 * 10 ** 0.2))
    info = P.info_set(P.ga_error_prob(7, sig), K + 11)
    dec = P.SCList(N, info, 8, P.CRC11)
    for _ in range(5):
        u = np.zeros(N, np.uint8)
        u[info] = P.CRC11.append(rng.integers(0, 2, K))
        llr = 20.0 * (1 - 2.0 * P.polar_transform(u))
        assert np.array_equal(dec.decode(llr), u)


def test_capacity_and_normal_approximation():
    # BPSK capacity at Es/sigma^2 = 1 (Es/N0 = 1/2) is 0.4859 bit
    C, V = P.biawgn_capacity_dispersion(0.5)
    assert abs(C - 0.4859) < 5e-4 and V > 0
    # rate 1/2 BPSK Shannon limit is Eb/N0 = 0.187 dB
    C2, _ = P.biawgn_capacity_dispersion(10 ** ((0.187 - 3.0103) / 10))
    assert abs(C2 - 0.5) < 1e-3
    # BLER of the NA decreases with SNR and is 1/2-ish near capacity
    b = [P.normal_approx_bler(128, 64, e - 3.0103) for e in (1, 2, 3)]
    assert b[0] > b[1] > b[2]
