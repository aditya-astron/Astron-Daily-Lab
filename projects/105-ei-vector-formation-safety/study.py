# Astron Built this AP
# Project 105 | Orbital mechanics | E/I-vector separation for passively safe formation flying under J2
# Author: Aditya (aditya-astron)
# Date: 2026-12-14 IST
"""
Study for a two-satellite formation in a 700 km sun-synchronous orbit with a
300 m e/i separation (a|de| = a|di| = 300 m, dix = 0):

1. Closed-form RN minimum vs brute-force search of the linear model.
2. Closed form vs exact two-body motion of both spacecraft.
3. 45 days of point-mass + J2 propagation: measured rotation rate of de,
   per-orbit RN minimum vs the sqrt(1 - |sin D|) prediction, and the gain
   from pre-rotating de so J2 sweeps it through the parallel state.
"""

import time
import numpy as np
import formation as f

A = f.RE + 700e3
INC = np.radians(98.19)          # sun-synchronous at 700 km
CHIEF = np.array([A, 0.001, INC, np.radians(30.0), np.radians(90.0), 0.0])
SEP = 300.0                      # a|de| = a|di| [m]
D_REQ = 100.0                    # minimum acceptable RN separation [m]
PERIOD = 2 * np.pi * np.sqrt(A**3 / f.MU)


def roe_for(angle_deg, delta=SEP / A):
    """de at (90 + angle) deg, di along +y (pure RAAN offset, dix = 0)."""
    phi = np.radians(90.0 + angle_deg)
    return np.array([0.0, 0.0, delta * np.cos(phi), delta * np.sin(phi), 0.0, delta])


def part1():
    print("1. Closed form vs brute-force minimum of the linear RN ellipse")
    print("   |de|a  |di|a  angle   closed [m]   search [m]")
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(6):
        me, mi = rng.uniform(50, 500, 2) / A
        pe, pi = rng.uniform(0, 2 * np.pi, 2)
        de, di = me * np.array([np.cos(pe), np.sin(pe)]), mi * np.array([np.cos(pi), np.sin(pi)])
        c, b = f.dmin_rn(A, de, di), f.dmin_rn_bruteforce(A, de, di)
        worst = max(worst, abs(c - b))
        ang = np.degrees(wrap_deg(pe - pi))
        print(f"   {me*A:5.0f}  {mi*A:5.0f}  {ang:6.1f}  {c:10.4f}  {b:10.4f}")
    print(f"   max difference {worst:.2e} m (search grid limited)\n")


def wrap_deg(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def part2():
    print("2. Closed form vs exact two-body motion (one orbit, 7200 samples)")
    print("   angle   closed [m]   Kepler [m]   error")
    t = np.linspace(0, PERIOD, 7201)
    for ang in (0, 30, 60, 80, 90):
        roe = roe_for(ang)
        od = f.roe_to_oe(CHIEF, roe)
        (rc, vc), (rd, _) = f.keplerian_pair(CHIEF, od, t)
        rtn = f.rtn_relative(rc, vc, rd)
        truth = np.min(np.hypot(rtn[:, 0], rtn[:, 2]))
        pred = f.dmin_rn(A, roe[2:4], roe[4:6])
        print(f"   {ang:5d}  {pred:10.3f}  {truth:10.3f}  {truth - pred:+7.3f} m")
    print()


def osculating_phase(t, rc, vc, rd, vd, stride):
    """Angle of de and |di| from osculating elements, orbit-averaged."""
    idx = np.arange(0, len(t), stride)
    roe = np.array([f.oe_to_roe(f.rv_to_oe(rc[k], vc[k]), f.rv_to_oe(rd[k], vd[k])) for k in idx])
    orbit = np.floor((t[idx] - t[0]) / PERIOD).astype(int)
    norb = orbit.max()
    m = np.array([roe[orbit == j].mean(0) for j in range(norb)])
    tm = np.array([t[idx][orbit == j].mean() for j in range(norb)])
    return tm, np.unwrap(np.arctan2(m[:, 3], m[:, 2])), m


def drift_free(roe, rc1, vc1, t1, iters=3):
    """Osculating da = 0 is not mean da = 0 under J2: the deputy drifts
    along-track by kilometres per month. Trim da until the orbit-averaged
    dl has no secular rate (dl' = -1.5 n da)."""
    n = 2 * np.pi / PERIOD
    roe = roe.copy()
    for _ in range(iters):
        rd, vd = f.propagate_j2(f.roe_to_oe(CHIEF, roe), t1)
        tp, _, m = osculating_phase(t1, rc1, vc1, rd, vd, 10)
        roe[0] += np.polyfit(tp, m[:, 1], 1)[0] / (1.5 * n)
    return roe


def part3():
    days = 45
    w = f.apsidal_rate(A, INC)
    print("3. Point-mass + J2 propagation, 45 days")
    print(f"   SSO check: RAAN rate {np.degrees(f.nodal_rate(A, INC))*86400*365.2422:.3f} deg/yr"
          " (360 for sun-synchronous)")
    print(f"   predicted de rotation {np.degrees(w)*86400:+.4f} deg/day")
    tdays = f.days_to_threshold(A, SEP / A, D_REQ, INC)
    Dmax = np.degrees(np.arcsin(1 - (D_REQ / SEP) ** 2))
    print(f"   {SEP:.0f} m -> {D_REQ:.0f} m allows |angle| <= {Dmax:.2f} deg:"
          f" {tdays:.2f} days from parallel, {2*tdays:.2f} days if pre-rotated\n")

    t = np.arange(0, days * 86400, PERIOD / 360)
    t0 = time.time()
    rc, vc = f.propagate_j2(CHIEF, t)
    cases = {"parallel": 0.0, "pre-rotated": Dmax}  # w < 0 sweeps angle downwards
    res = {}
    t1 = t[t < 86400]
    rc1, vc1 = rc[: len(t1)], vc[: len(t1)]
    for name, ang in cases.items():
        roe = drift_free(roe_for(ang), rc1, vc1, t1)
        print(f"   {name}: osculating a*da trimmed to {roe[0]*A:+.3f} m for zero mean drift")
        rd, vd = f.propagate_j2(f.roe_to_oe(CHIEF, roe), t)
        rtn = f.rtn_relative(rc, vc, rd)
        tm, dmin = f.per_orbit_min(t, rtn, PERIOD)
        tp, phase, m = osculating_phase(t, rc, vc, rd, vd, 30)
        rate = np.polyfit(tp, phase, 1)[0]
        ang_t = np.radians(ang) + w * tm  # predicted angle between de and di
        pred = SEP * np.sqrt(1 - np.abs(np.sin(ang_t)))
        below = tm[dmin < D_REQ]
        res[name] = dict(tm=tm, dmin=dmin, pred=pred, rate=rate, below=below,
                         diy=m[:, 5] * A, dix=m[:, 4] * A, dT=np.abs(rtn[:, 1]).max())
    print(f"   propagation time {time.time() - t0:.1f} s\n")

    for name, r in res.items():
        err = r["dmin"] - r["pred"]
        first = r["below"][0] / 86400 if len(r["below"]) else float("nan")
        print(f"   {name}: measured de rotation {np.degrees(r['rate'])*86400:+.4f} deg/day"
              f" ({100*(r['rate']/w-1):+.2f} %)")
        print(f"     per-orbit RN minimum vs prediction: max |error| {np.abs(err).max():.2f} m")
        print(f"     a*dix drift {r['dix'][-1]-r['dix'][0]:+.3f} m, a*diy drift"
              f" {r['diy'][-1]-r['diy'][0]:+.3f} m, max |T| {r['dT']:.0f} m")
        print(f"     first orbit below {D_REQ:.0f} m: day {first:.2f}")
        print("     day   RN min [m]   predicted [m]")
        for d in (0, 5, 10, 15, 20, 25, 30, 35, 40, 44):
            j = np.argmin(np.abs(r["tm"] / 86400 - d))
            print(f"     {r['tm'][j]/86400:5.1f}  {r['dmin'][j]:9.1f}  {r['pred'][j]:11.1f}")
        print()
    return res


if __name__ == "__main__":
    part1()
    part2()
    part3()
