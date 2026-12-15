# Astron Built this AP
# Project 108 | Electronics and circuit analysis | FPGA core-rail PDN: target impedance, anti-resonance and worst-case droop
# Author: Aditya (aditya-astron)
# Date: 2026-12-15 IST
"""
Payload-processor FPGA core rail: 0.85 V, 5 A load steps, +-3 % transient
budget (25.5 mV). Target impedance Zt = 25.5 mV / 5 A = 5.1 mOhm.

1. Cheapest board decoupling that keeps |Z_die| <= Zt from 1 kHz to 1 GHz
   (exhaustive integer search over four part types).
2. What that design actually does in the time domain: single step vs the
   exact worst case over all loads in [0, 5 A] (reverse pulse technique),
   with the worst-case load pattern replayed through an independent
   matrix-exponential simulation.
3. How much the worst case varies among designs that all pass the
   frequency-domain screen, and the cheapest design that meets 25.5 mV
   against every load pattern.
"""
import time

import numpy as np

from pdn import (PDN, Branch, ImpulseResponse, antiresonance_estimate,
                 fast_worst_case, simulate_piecewise, step_droop,
                 worst_case_droop, worst_case_pattern)

V_RAIL = 0.85
BUDGET = 0.03 * V_RAIL          # V
DI = 5.0                        # A
ZT = BUDGET / DI                # ohm

# Mounted values: ESL includes pads, vias and the plane loop to the BGA.
PARTS = (
    Branch("vrm", 0.8e-3, 12e-9),                 # closed-loop output impedance
    Branch("bulk", 5e-3, 2.5e-9, 470e-6, 0),      # polymer tantalum, 7343
    Branch("c22", 3e-3, 0.8e-9, 22e-6, 0),        # X7R 0805
    Branch("c47", 5e-3, 0.6e-9, 4.7e-6, 0),       # X7R 0603
    Branch("c1", 8e-3, 0.45e-9, 1e-6, 0),         # X7R 0402
)
BASE = PDN(PARTS, Cb=20e-9, Rpkg=0.5e-3, Lpkg=4e-12, Cdie=4e-6)
RANGES = dict(bulk=range(0, 7), c22=range(0, 61), c47=range(0, 41), c1=range(0, 81))
F_COARSE = np.geomspace(1e3, 1e9, 800)
F_FINE = np.geomspace(1e3, 1e9, 40000)


def design(nb, n22, n47, n1):
    return BASE.with_counts(bulk=nb, c22=n22, c47=n47, c1=n1)


def peak_z(p, f=F_FINE):
    z = np.abs(p.impedance(f))
    k = np.argmax(z)
    return z[k], f[k]


def coarse_peak_table():
    """max |Z_die| on the coarse grid for every count combination.

    The board admittance is linear in the counts, so the whole table is a
    broadcast sum. A coarse-grid maximum never exceeds the true maximum,
    so it is a safe pre-filter for both screens below.
    """
    w = 2 * np.pi * F_COARSE
    Y = {b.name: 1.0 / Branch(b.name, b.R, b.L, b.C, 1).impedance(w) for b in PARTS}
    n47 = np.array(RANGES["c47"])[:, None, None]
    n1 = np.array(RANGES["c1"])[None, :, None]
    zpk = 1j * w * BASE.Lpkg + BASE.Rpkg
    table = np.empty([len(r) for r in RANGES.values()])
    for nb in RANGES["bulk"]:
        for n22 in RANGES["c22"]:
            Yb = Y["vrm"] + 1j * w * BASE.Cb + nb * Y["bulk"] + n22 * Y["c22"]
            Yb = Yb + n47 * Y["c47"] + n1 * Y["c1"]
            Z = 1.0 / (1j * w * BASE.Cdie + 1.0 / (zpk + 1.0 / Yb))
            table[nb, n22] = np.abs(Z).max(axis=-1)
    return table


def tanks(d):
    """L, C and loop resistance of the three hand-off tanks for counts d."""
    vrm, bulk, c22, c47, c1 = PARTS
    mlcc = [(c22, d[1]), (c47, d[2]), (c1, d[3])]
    par = lambda xs: 1.0 / sum(1.0 / x for x in xs)
    C_mlcc = sum(b.C * n for b, n in mlcc)
    L_mlcc = par([b.L / n for b, n in mlcc if n])
    R_mlcc = par([b.R / n for b, n in mlcc if n])
    R_bulk = bulk.R / d[0]
    return {
        "VRM L vs bulk C": (vrm.L, bulk.C * d[0] + C_mlcc, vrm.R + par([R_bulk, R_mlcc])),
        "bulk ESL vs MLCC C": (bulk.L / d[0], C_mlcc, R_bulk + R_mlcc),
        "board+pkg L vs Cdie": (BASE.Lpkg + L_mlcc, BASE.Cdie, BASE.Rpkg + R_mlcc),
    }


def by_count(mask):
    idx = np.argwhere(mask)
    cnt = idx.sum(axis=1)
    order = np.lexsort((idx[:, 0], cnt))     # fewest parts, then fewest bulk
    return idx[order], cnt[order]


def describe(d):
    return f"{d[0]} x 470u + {d[1]} x 22u + {d[2]} x 4.7u + {d[3]} x 1u ({sum(d)} parts)"


def main():
    t0 = time.time()
    print(f"Rail {V_RAIL} V, budget {BUDGET*1e3:.1f} mV, step {DI} A, Zt = {ZT*1e3:.2f} mOhm")
    z0 = BASE.with_counts().dc_resistance()
    print(f"Z(0) = R_vrm + R_pkg = {z0*1e3:.2f} mOhm\n")

    # ---- 1. frequency-domain screen --------------------------------------
    table = coarse_peak_table()
    n_total = table.size
    cand, cnt = by_count(table <= ZT)
    freq_design = None
    checked = 0
    for d in cand:
        checked += 1
        zmax, fpk = peak_z(design(*d))
        if zmax <= ZT:
            freq_design = tuple(int(x) for x in d)
            break
    print("1. Cheapest design with |Z_die| <= Zt, 1 kHz - 1 GHz")
    print(f"   {n_total} combinations, {len(cand)} pass the coarse grid, "
          f"{checked} re-checked on 40000 points")
    pf = design(*freq_design)
    zmax, fpk = peak_z(pf)
    print(f"   {describe(freq_design)}")
    print(f"   max |Z| = {zmax*1e3:.3f} mOhm at {fpk/1e6:.3f} MHz")

    # local maxima of |Z| for the record
    zf = np.abs(pf.impedance(F_FINE))
    pk = np.nonzero((zf[1:-1] > zf[:-2]) & (zf[1:-1] > zf[2:]))[0] + 1
    for k in pk:
        if zf[k] > 0.3 * ZT:
            print(f"     peak {zf[k]*1e3:6.3f} mOhm at {F_FINE[k]/1e6:9.4f} MHz")
    print("   hand estimates, f = 1/(2 pi sqrt(L C)), |Z| ~ (L/C)/R_loop:")
    for name, (L, C, R) in tanks(freq_design).items():
        fe, ze = antiresonance_estimate(L, C, R)
        k = pk[np.argmin(np.abs(np.log(F_FINE[pk] / fe)))]
        q = np.sqrt(L / C) / R
        print(f"     {name:20s} Q {q:4.1f}  {fe/1e6:8.4f} MHz {ze*1e3:6.2f} mOhm   "
              f"(found {F_FINE[k]/1e6:8.4f} MHz {zf[k]*1e3:6.2f} mOhm)")
    print()

    # ---- 2. time domain of the frequency-screened design -----------------
    res = worst_case_droop(pf, DI)
    sd, ts = step_droop(pf, DI)
    p2p_bound = 0.5 * DI * (z0 + res["p2p"] / DI)
    print("2. Time domain, same design, loads 0 .. 5 A")
    print(f"   single 0 -> 5 A step:    {sd*1e3:6.2f} mV peak droop at {ts*1e9:.0f} ns "
          f"({sd/BUDGET:.2f} of budget)")
    print(f"   worst case (RPT):        {res['droop']*1e3:6.2f} mV droop "
          f"({res['droop']/BUDGET:.2f} of budget), "
          f"{res['overshoot']*1e3:.2f} mV overshoot, {res['p2p']*1e3:.2f} mV p-p")
    print(f"   identity (Z(0) dI + p2p)/2 = {p2p_bound*1e3:.6f} mV")
    print(f"   sinusoid lower bound dI (Z(0) + max|Z|)/2 = {DI*(z0+zmax)/2*1e3:.2f} mV")
    sw, lv, T = worst_case_pattern(res, DI)
    sim = simulate_piecewise(pf, sw, lv, T)
    print(f"   worst-case load replayed by exact matrix-exponential stepping:"
          f" {sim*1e3:.6f} mV ({len(sw)} switching edges over {T*1e6:.0f} us)")
    lobes = res["areas"]
    big = np.argsort(-np.abs(lobes))[:4]
    for k in sorted(big):
        a, b = res["edges"][k], res["edges"][k + 1]
        print(f"     lobe {k:3d}: {a*1e9:10.1f} - {b*1e9:10.1f} ns  area {lobes[k]*DI*1e3:+7.2f} mV")
    print()

    # ---- 3. worst case across designs ------------------------------------
    # All frequency-passing designs within +8 parts of the cheapest one.
    nmin = sum(freq_design)
    near = [tuple(int(x) for x in d) for d, c in zip(cand, cnt) if c <= nmin + 8]
    rows = []
    for d in near:
        p = design(*d)
        zmax_d, _ = peak_z(p, np.geomspace(1e3, 1e9, 8000))
        if zmax_d > ZT:
            continue
        rows.append((sum(d), fast_worst_case(p, DI), zmax_d, d))
    rows.sort()
    print("3a. Worst-case droop among designs that pass |Z| <= Zt")
    print("    parts  designs  worst droop min / max (mV)")
    for n in range(nmin, nmin + 9):
        r = [x[1] for x in rows if x[0] == n]
        if r:
            print(f"    {n:5d}  {len(r):7d}  {min(r)*1e3:7.2f} / {max(r)*1e3:7.2f}")
    print(f"    every one of the {len(rows)} exceeds {BUDGET*1e3:.1f} mV: "
          f"{all(x[1] > BUDGET for x in rows)}\n")

    # Exhaustive search for 3b is out of reach: the only cheap necessary
    # condition, the sinusoidal-load bound dI (Z(0) + max|Z|)/2 <= budget,
    # still leaves hundreds of thousands of combinations. Greedy additions
    # from the frequency design, then a local search over removals and
    # one-for-one swaps.
    cache = {}

    def wc(d):
        if d not in cache:
            cache[d] = fast_worst_case(design(*d), DI)
        return cache[d]

    lim = [len(r) - 1 for r in RANGES.values()]
    unit = np.eye(4, dtype=int)
    d = freq_design
    while wc(d) > BUDGET:
        moves = [tuple(np.add(d, unit[k])) for k in range(4) if d[k] < lim[k]]
        d = min(moves, key=wc)
    greedy = d
    improved = True
    while improved:
        improved = False
        for k in range(4):
            e = tuple(np.subtract(d, unit[k]))
            if d[k] > 0 and wc(e) <= BUDGET:
                d, improved = e, True
                break
        if improved:
            continue
        for i in range(4):
            for j in range(4):
                e = tuple(np.add(np.subtract(d, unit[i]), unit[j]))
                if i != j and d[i] > 0 and d[j] < lim[j] and wc(e) < wc(d):
                    d, improved = e, True
                    break
            if improved:
                break
    best = tuple(int(x) for x in d)
    pb = design(*best)
    exact = worst_case_droop(pb, DI)
    zb, fb = peak_z(pb)
    sdb, _ = step_droop(pb, DI)
    print("3b. Design meeting the budget against every load pattern")
    print(f"    greedy from the screened design: {describe(tuple(int(x) for x in greedy))}")
    print(f"    after local search ({len(cache)} worst cases evaluated):")
    print(f"    {describe(best)}")
    print(f"    worst case {exact['droop']*1e3:.2f} mV (screen {wc(d)*1e3:.2f}), "
          f"step {sdb*1e3:.2f} mV, max |Z| = {zb*1e3:.3f} mOhm "
          f"= {zb/ZT:.2f} Zt at {fb/1e6:.2f} MHz")
    zcap = 2 * BUDGET / DI - z0
    print(f"    sinusoid bound only asks max |Z| <= {zcap*1e3:.2f} mOhm; "
          f"cost of the guarantee {sum(best) - nmin:+d} parts")
    print(f"\n(run time {time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()
