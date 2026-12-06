# Astron Built this AP
# Project 084 | Error correction | LDPC density evolution vs finite-length decoding
# Author: Aditya (aditya-astron)
# Date: 2026-12-06 IST
"""(3,6) LDPC study: Shannon limit, BEC and BI-AWGN thresholds by exact and
Gaussian-approximation density evolution, min-sum and offset min-sum
thresholds, then Monte Carlo of real codes at n = 500, 2000, 8000 to see how
close finite length gets and whether the DE ranking of decoders holds."""
import time
import numpy as np

from ldpc import (bec_threshold, shannon_sigma, ebn0_db, sigma_from_ebn0, GaussApprox,
                  GridDE, regular_tanner, parity_matrix, systematic_encoder, encode, Decoder)

DV, DC = 3, 6
R = 1 - DV / DC
ITERS = 100


def simulate(dec, n, ebn0, rule, offset, rng, max_frames, target_fe=100, batch=200):
    sigma = sigma_from_ebn0(ebn0, R)
    frames = fe = be = 0
    its = 0
    while frames < max_frames and fe < target_fe:
        F = min(batch, max_frames - frames)
        y = 1 + sigma * rng.normal(size=(F, n))
        h, _, used = dec.decode(2 * y / sigma**2, rule, ITERS, offset)
        frames += F
        fe += int(h.any(1).sum())
        be += int(h.sum())
        its += int(used.sum())
    return fe / frames, be / (frames * n), its / frames, frames, fe


def crossing(ebn0, fer, level):
    """Eb/N0 where FER falls through `level`, log-linear interpolation."""
    for i in range(len(ebn0) - 1):
        a, b = fer[i], fer[i + 1]
        if a >= level > b and b > 0:
            t = (np.log(a) - np.log(level)) / (np.log(a) - np.log(b))
            return ebn0[i] + t * (ebn0[i + 1] - ebn0[i])
    return float("nan")


def main():
    t0 = time.time()
    print("(3,6)-regular LDPC, rate 1/2, BPSK on AWGN\n")

    s_sh = shannon_sigma(R)
    print(f"Shannon limit (BI-AWGN, R = 1/2): sigma = {s_sh:.4f}, Eb/N0 = {ebn0_db(s_sh, R):.3f} dB")
    print("\nBEC thresholds (exact, eps* = min x / lambda(1 - rho(1 - x))):")
    for dv, dc in ((3, 6), (4, 8), (5, 10), (3, 4)):
        e, x = bec_threshold(dv, dc)
        print(f"  ({dv},{dc}) rate {1 - dv / dc:.3f}: eps* = {e:.6f} at x = {x:.4f}"
              f"   capacity limit {dv / dc:.3f}   gap {dv / dc - e:.4f}")

    print("\nBI-AWGN thresholds:")
    thr = {}
    ga = GaussApprox(DV, DC)
    thr["GA"] = ga.threshold()
    print(f"  Gaussian approximation         sigma* = {thr['GA']:.4f}   {ebn0_db(thr['GA'], R):.3f} dB")
    for d in (0.1, 0.05):
        t = time.time()
        s = GridDE(DV, DC, delta=d).threshold(0.86, 0.90)
        thr[f"BP{d}"] = s
        print(f"  sum-product DE, grid {d:<5}     sigma* = {s:.4f}   {ebn0_db(s, R):.3f} dB   ({time.time() - t:.0f} s)")
    thr["BP"] = thr["BP0.05"]
    s = GridDE(DV, DC, delta=0.05, rule="minsum").threshold(0.78, 0.86)
    thr["MS"] = s
    print(f"  min-sum DE                     sigma* = {s:.4f}   {ebn0_db(s, R):.3f} dB")
    print("  offset min-sum DE (grid 0.1), offset sweep:")
    best = (0, None)
    for beta in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        s = GridDE(DV, DC, delta=0.1, rule="minsum", offset=beta).threshold(0.80, 0.89)
        print(f"    beta = {beta:.1f}   sigma* = {s:.4f}   {ebn0_db(s, R):.3f} dB")
        if s > best[0]:
            best = (s, beta)
    beta = best[1]
    s = GridDE(DV, DC, delta=0.05, rule="minsum", offset=beta).threshold(0.84, 0.89)
    thr["OMS"] = s
    print(f"  offset min-sum, beta = {beta:.1f}, grid 0.05: sigma* = {s:.4f}   {ebn0_db(s, R):.3f} dB")
    db = {k: ebn0_db(v, R) for k, v in thr.items()}
    print(f"  gaps: BP to Shannon {db['BP'] - ebn0_db(s_sh, R):.3f} dB, GA error {db['GA'] - db['BP']:+.3f} dB,"
          f" min-sum {db['MS'] - db['BP']:+.3f} dB, offset MS {db['OMS'] - db['BP']:+.3f} dB")

    # ------------------------------------------------------------ finite length
    rng = np.random.default_rng(2026)
    grid = np.arange(1.0, 2.51, 0.25)
    codes = {}
    for n in (500, 2000, 8000):
        chk, var, m = regular_tanner(n, DV, DC, rng)
        codes[n] = (chk, var, m, Decoder(chk, var, m, n))

    print(f"\nFinite length, sum-product, flooding, max {ITERS} iterations, syndrome stop")
    print(f"(all-zero word; exact symmetry with random codewords is checked in the tests)")
    cross = {}
    for n in (500, 2000, 8000):
        dec = codes[n][3]
        print(f"\n  n = {n}")
        print("    Eb/N0    FER        BER        avg iters  frames")
        fers = []
        for e in grid:
            mf = int(4e6 / n) if e < 2.3 else int(8e6 / n)
            fer, ber, it, fr, fe = simulate(dec, n, e, "bp", 0.0, rng, mf, batch=max(25, 400000 // n))
            fers.append(fer)
            print(f"    {e:4.2f}   {fer:9.3e}  {ber:9.3e}   {it:6.1f}    {fr}")
        cross[("bp", n)] = [crossing(grid, fers, lv) for lv in (0.1, 0.01)]
        c1, c2 = cross[("bp", n)]
        print(f"    FER = 0.1 at {c1:.2f} dB ({c1 - db['BP']:+.2f} dB from threshold), "
              f"FER = 0.01 at {c2:.2f} dB ({c2 - db['BP']:+.2f})")

    n = 2000
    dec = codes[n][3]
    print(f"\nDecoder comparison on the same n = {n} code")
    for rule, off, name in (("minsum", 0.0, "min-sum"), ("minsum", beta, f"offset MS b={beta:.1f}")):
        print(f"\n  {name}")
        print("    Eb/N0    FER        BER        avg iters  frames")
        fers = []
        for e in np.arange(1.0, 2.76, 0.25):
            fer, ber, it, fr, fe = simulate(dec, n, e, rule, off, rng, 2000, batch=200)
            fers.append(fer)
            print(f"    {e:4.2f}   {fer:9.3e}  {ber:9.3e}   {it:6.1f}    {fr}")
        cross[(name, n)] = [crossing(np.arange(1.0, 2.76, 0.25), fers, lv) for lv in (0.1, 0.01)]

    bp1 = cross[("bp", n)]
    print("\n  Eb/N0 penalty vs sum-product at n = 2000, measured vs density evolution:")
    for name, key in (("min-sum", "MS"), (f"offset MS b={beta:.1f}", "OMS")):
        c = cross[(name, n)]
        print(f"    {name:<16} FER 0.1: {c[0] - bp1[0]:+.2f} dB   FER 0.01: {c[1] - bp1[1]:+.2f} dB"
              f"   DE: {db[key] - db['BP']:+.2f} dB")
    print(f"\ntotal {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
