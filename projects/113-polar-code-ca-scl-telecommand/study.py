# Astron Built this AP
# Project 113 | Telemetry and error correction | CRC-aided polar codes for short telecommand frames
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
"""
A 64-bit telecommand payload in a 128-bit polar codeword on BI-AWGN.

1. ML check: on a (16, 8) code an unpruned list (L = 256) returns the
   brute-force ML codeword, and path metric gaps equal the correlation
   identity PM(u) - PM(u') = 1/2 sum (s - s') L to rounding.
2. Construction: Gaussian-approximation channel error rates against
   genie-aided Monte Carlo, and the SC block error estimate
   1 - prod(1 - p_i) against simulation.
3. BLER vs Eb/N0 for SC, SCL-8 and CRC-aided SCL-8 with CRC-8 and CRC-11
   (payload fixed at 64 bits, so the CRC is paid for with frozen bits),
   against the normal approximation for (128, 64).
4. List size sweep at 2.5 dB with the ML lower bound: an error where the
   decoded word passes the CRC and has a smaller path metric than the
   transmitted one would also be made by an ML decoder of the
   concatenated code.
"""
import itertools
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import polar as P

N, n, K = 128, 7, 64
DESIGN_EBN0 = 2.0          # dB, construction point
QUICK = "--quick" in sys.argv


def sigma_of(ebn0_db, rate):
    return np.sqrt(1.0 / (2 * rate * 10 ** (ebn0_db / 10)))


def make_code(crc):
    w = 0 if crc is None else crc.w
    pe = P.ga_error_prob(n, sigma_of(DESIGN_EBN0, K / N))
    return P.info_set(pe, K + w)


CODES = {
    "SC": dict(L=1, crc=None),
    "SCL-8": dict(L=8, crc=None),
    "CA-SCL-8 CRC8": dict(L=8, crc=P.CRC8),
    "CA-SCL-8 CRC11": dict(L=8, crc=P.CRC11),
}


def run_block(args):
    """Simulate frames until max_err errors or max_frames; returns counts."""
    name, L, crc, ebn0, max_err, max_frames, seed = args
    info = make_code(crc)
    dec = P.SCList(N, info, L, crc)
    sig = sigma_of(ebn0, K / N)
    rng = np.random.default_rng(seed)
    fr = err = ml_err = 0
    while err < max_err and fr < max_frames:
        msg = rng.integers(0, 2, K).astype(np.uint8)
        u = np.zeros(N, dtype=np.uint8)
        u[info] = msg if crc is None else crc.append(msg)
        x = P.polar_transform(u)
        llr = 2 * (1 - 2.0 * x + sig * rng.standard_normal(N)) / sig ** 2
        uh = dec.decode(llr)
        fr += 1
        if not np.array_equal(uh[info[:K]] if crc else uh[info], msg):
            err += 1
            ok = crc is None or crc.check(uh[info])
            if ok and P.path_metric(uh, llr) < P.path_metric(u, llr):
                ml_err += 1
    return fr, err, ml_err


def simulate(name, ebn0, max_err, max_frames, workers, base_seed):
    cfg = CODES.get(name)
    jobs = [(name, cfg["L"], cfg["crc"], ebn0, -(-max_err // workers),
             -(-max_frames // workers), base_seed + w) for w in range(workers)]
    with Pool(workers) as pool:
        res = pool.map(run_block, jobs)
    fr, err, ml = (sum(r[i] for r in res) for i in range(3))
    return fr, err, ml


def ml_check():
    rng = np.random.default_rng(11)
    n0, N0, K0 = 4, 16, 8
    info = P.info_set(P.bec_bhattacharyya(n0, 0.5), K0)
    G = P.generator_matrix(N0)
    U = np.zeros((2 ** K0, N0), dtype=np.uint8)
    U[:, info] = np.array(list(itertools.product([0, 1], repeat=K0)), dtype=np.uint8)
    S = 1 - 2.0 * (U @ G % 2)
    dec = P.SCList(N0, info, L=2 ** K0)
    agree, worst = 0, 0.0
    trials = 300
    for _ in range(trials):
        sig = 0.9
        llr = 2 * (S[rng.integers(2 ** K0)] + sig * rng.standard_normal(N0)) / sig ** 2
        uh, ulist, pms = dec.decode(llr, return_list=True)
        best = U[np.argmax(S @ llr)]
        agree += np.array_equal(uh, best)
        # correlation identity over the whole (unpruned) list
        s_list = 1 - 2.0 * (ulist @ G % 2)
        gap_pm = pms - pms[0]
        gap_corr = 0.5 * (s_list[0] - s_list) @ llr
        worst = max(worst, np.max(np.abs(gap_pm - gap_corr)) / max(1, np.max(np.abs(gap_corr))))
    return agree, trials, worst


def construction_check(frames):
    sig = sigma_of(DESIGN_EBN0, K / N)
    pe = P.ga_error_prob(n, sig)
    info = P.info_set(pe, K)
    rng = np.random.default_rng(5)
    bit_err = np.zeros(N)
    sc_err = 0
    dec = P.SCList(N, info, 1)
    for _ in range(frames):
        u = np.zeros(N, dtype=np.uint8)
        u[info] = rng.integers(0, 2, K)
        x = P.polar_transform(u)
        llr = 2 * (1 - 2.0 * x + sig * rng.standard_normal(N)) / sig ** 2
        g = P.genie_bit_llrs(u, llr)
        bit_err += (g < 0) != (u == 1)
        bit_err += 0.5 * (g == 0)
        sc_err += not np.array_equal(dec.decode(llr)[info], u[info])
    mc = bit_err / frames
    return pe, mc, info, sc_err


def main():
    workers = min(8, os.cpu_count() or 1)
    t0 = time.time()

    agree, trials, worst = ml_check()
    print("1. Unpruned list vs brute-force ML, (16, 8) code, sigma 0.9")
    print(f"   SCL(L=256) == ML in {agree}/{trials} frames; "
          f"max relative |PM gap - correlation gap| = {worst:.1e}")

    frames = 2000 if QUICK else 20000
    pe, mc, info, sc_err = construction_check(frames)
    sel = info[pe[info] > 30.0 / frames]   # >= ~30 expected MC errors
    rel = np.abs(mc[sel] / pe[sel] - 1)
    print(f"\n2. GA construction at Eb/N0 = {DESIGN_EBN0} dB, (128, 64), {frames} frames")
    print(f"   info channels with p > {30 / frames:.0e}: {sel.size}; GA vs genie MC rel. error "
          f"median {np.median(rel) * 100:.1f} %, max {rel.max() * 100:.1f} %")
    worst_frozen = np.min(pe[np.setdiff1d(np.arange(N), info)])
    print(f"   worst info channel p = {pe[info].max():.3e} (MC {mc[info].max():.3e}), "
          f"best frozen channel p = {worst_frozen:.3e}")
    est = 1 - np.prod(1 - pe[info])
    est_mc = 1 - np.prod(1 - mc[info])
    bler = sc_err / frames
    print(f"   SC BLER: 1 - prod(1 - p_i) = {est:.4f} (GA), {est_mc:.4f} (genie MC), "
          f"simulated {bler:.4f} +- {np.sqrt(bler * (1 - bler) / frames):.4f}")

    print("\n3. BLER, payload k = 64, n = 128 (Eb/N0 per payload bit)")
    pts = [1.0, 1.5, 2.0, 2.5, 3.0]
    max_err = 60 if QUICK else 200
    max_fr = 4000 if QUICK else 60000
    hdr = "   Eb/N0  NA(128,64)  " + "  ".join(f"{k:>15s}" for k in CODES)
    print(hdr)
    seed = 1000
    for e in pts:
        na = P.normal_approx_bler(N, K, e + 10 * np.log10(K / N))
        row = f"   {e:4.1f}   {na:9.2e}  "
        for name in CODES:
            fr, err, _ = simulate(name, e, max_err, max_fr, workers, seed)
            seed += 100
            row += f"  {err / fr:9.2e} ({err:3d})"
        print(row, flush=True)

    print("\n4. CRC-aided list decoding vs list size at Eb/N0 = 2.5 dB")
    print("   CRC    L      BLER   errors   frames   ML lower bound")
    sweep_err = 40 if QUICK else 150
    sweep_fr = 2000 if QUICK else 30000
    for crc in (P.CRC8, P.CRC11):
        for L in [1, 2, 4, 8, 16, 32, 64]:
            CODES["tmp"] = dict(L=L, crc=crc)
            fr, err, ml = simulate("tmp", 2.5, sweep_err, sweep_fr, workers, seed)
            seed += 100
            print(f"   {crc.w:3d}  {L:3d}  {err / fr:9.2e}  {err:6d}  {fr:8d}   "
                  f"{ml / fr:9.2e} ({ml})", flush=True)
    print(f"\n   normal approximation (128, 64) at 2.5 dB: "
          f"{P.normal_approx_bler(N, K, 2.5 + 10 * np.log10(0.5)):.2e}")
    print(f"\nrun time {time.time() - t0:.0f} s on {workers} workers")


if __name__ == "__main__":
    main()
