# Astron Built this AP
# Project 084 | Error correction | LDPC density evolution vs finite-length decoding
# Author: Aditya (aditya-astron)
# Date: 2026-12-06 IST
import itertools

import numpy as np
import pytest
from scipy.special import logsumexp

from ldpc import (bec_threshold, bec_de, shannon_sigma, ebn0_db, phi, phi_ga_exact,
                  GaussApprox, GridDE, regular_tanner, parity_matrix,
                  systematic_encoder, encode, Decoder)


def test_bec_threshold_36():
    # Richardson-Urbanke: (3,6) BEC threshold 0.4294, Shannon limit 0.5
    eps, x = bec_threshold(3, 6)
    assert eps == pytest.approx(0.42944, abs=1e-5)
    assert bec_de(eps - 1e-3, 3, 6)[0] < 1e-12
    assert bec_de(eps + 1e-3, 3, 6)[0] > 0.1


def test_biawgn_shannon_limit_rate_half():
    # rate-1/2 binary-input AWGN limit: 0.187 dB
    assert ebn0_db(shannon_sigma(0.5), 0.5) == pytest.approx(0.187, abs=1e-3)


def test_phi_is_involution():
    x = np.logspace(-6, 1.5, 200)
    assert np.allclose(phi(phi(x)), x, rtol=1e-8)


def test_ga_phi_against_trapezoid():
    z = np.linspace(-40, 40, 400001)
    for m in (0.2, 2.0, 15.0):
        u = m + np.sqrt(2 * m) * z
        ref = np.trapezoid((1 - np.tanh(u / 2)) * np.exp(-z * z / 2), z) / np.sqrt(2 * np.pi)
        assert phi_ga_exact(m) == pytest.approx(ref, rel=1e-9)
    ga = GaussApprox(3, 6)
    for m in (0.01, 1.0, 50.0):
        assert ga.phi_inv(ga.phi(m)) == pytest.approx(m, rel=1e-6)


def test_grid_boxplus_table():
    g = GridDE(3, 6, delta=0.1, lmax=10)
    a, b = g.x[:, None], g.x[None, :]
    exact = 2 * np.arctanh(np.tanh(a / 2) * np.tanh(b / 2))
    got = g.x[g.table.reshape(g.L, g.L)]
    assert np.max(np.abs(got - exact)) <= g.delta / 2 + 1e-12


def test_grid_ops_preserve_mass_and_offset():
    g = GridDE(3, 6, delta=0.1, lmax=10, rule="minsum", offset=0.3)
    p = g.gaussian_pmf(2.0, 4.0)
    assert p.sum() == pytest.approx(1, abs=1e-14)
    assert g.check(p).sum() == pytest.approx(1, abs=1e-12)
    assert g.conv(p, p).sum() == pytest.approx(1, abs=1e-12)
    # offset of 3 grid steps: a point at +0.5 moves to +0.2, one at 0.2 to 0
    q = np.zeros(g.L); q[g.K + 5] = 0.6; q[g.K - 2] = 0.4
    r = g.apply_offset(q)
    assert r[g.K + 2] == 0.6 and r[g.K] == 0.4


def test_grid_de_brackets_bp_threshold():
    # published (3,6) sum-product threshold sigma* = 0.8809
    g = GridDE(3, 6, delta=0.1)
    assert g.run(0.870)[0]
    assert not g.run(0.890)[0]


def test_regular_graph_and_encoder():
    rng = np.random.default_rng(3)
    n = 600
    chk, var, m = regular_tanner(n, 3, 6, rng)
    H = parity_matrix(chk, var, m, n).astype(np.int64)
    assert set(H.sum(0)) == {3} and set(H.sum(1)) == {6}
    G = H.T @ H
    np.fill_diagonal(G, 0)
    assert G.max() <= 1                      # girth >= 6
    enc = systematic_encoder(H.astype(np.uint8))
    c = encode(rng.integers(0, 2, (20, enc[0].size)).astype(np.uint8), enc)
    assert not ((H @ c.T.astype(np.int64)) % 2).any()
    assert enc[0].size + enc[1].size == n


def _tree_code():
    checks = [[0, 1, 2, 3], [3, 4, 5], [5, 6, 7], [2, 8, 9]]
    chk = np.array([c for c, vs in enumerate(checks) for _ in vs])
    var = np.array([v for vs in checks for v in vs])
    return chk, var, len(checks), 10


def _codewords(chk, var, m, n):
    H = parity_matrix(chk, var, m, n).astype(np.int64)
    words = np.array(list(itertools.product((0, 1), repeat=n)))
    return words[~((words @ H.T) % 2).any(1)]


def test_bp_exact_on_tree():
    chk, var, m, n = _tree_code()
    cw = _codewords(chk, var, m, n)
    assert len(cw) == 2 ** (n - m)
    rng = np.random.default_rng(7)
    llr = rng.normal(0.8, 1.6, (30, n))
    dec = Decoder(chk, var, m, n)
    _, post, _ = dec.decode(llr, "bp", iters=10, stop=False)
    # brute force: log P(c) = -sum_i c_i L_i + const
    s = -cw @ llr.T                      # (codewords, frames)
    for i in range(n):
        ref = logsumexp(s[cw[:, i] == 0], 0) - logsumexp(s[cw[:, i] == 1], 0)
        assert np.allclose(post[:, i], ref, atol=1e-9)


def test_minsum_is_maxlog_on_tree():
    chk, var, m, n = _tree_code()
    cw = _codewords(chk, var, m, n)
    rng = np.random.default_rng(8)
    llr = rng.normal(0.5, 2.0, (30, n))
    dec = Decoder(chk, var, m, n)
    _, post, _ = dec.decode(llr, "minsum", iters=10, stop=False)
    s = -cw @ llr.T
    for i in range(n):
        ref = s[cw[:, i] == 0].max(0) - s[cw[:, i] == 1].max(0)
        assert np.allclose(post[:, i], ref, atol=1e-9)


def test_decoder_symmetry_codeword_vs_all_zero():
    # decoding codeword c under noise z must give exactly the error pattern of
    # decoding the all-zero word under noise z * (1 - 2c)
    rng = np.random.default_rng(11)
    n = 600
    chk, var, m = regular_tanner(n, 3, 6, rng)
    enc = systematic_encoder(parity_matrix(chk, var, m, n))
    dec = Decoder(chk, var, m, n)
    sigma = 0.9
    c = encode(rng.integers(0, 2, (40, enc[0].size)).astype(np.uint8), enc)
    z = rng.normal(size=c.shape)
    x = 1.0 - 2 * c
    for rule, off in (("bp", 0.0), ("minsum", 0.0), ("minsum", 0.4)):
        h1, _, it1 = dec.decode(2 * (x + sigma * z) / sigma**2, rule, 40, off)
        h0, _, it0 = dec.decode(2 * (1 + sigma * z * x) / sigma**2, rule, 40, off)
        assert np.array_equal(h1 ^ c, h0)
        assert np.array_equal(it1, it0)
