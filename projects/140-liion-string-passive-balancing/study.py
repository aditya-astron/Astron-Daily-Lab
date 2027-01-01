# Astron Built this AP
# Project 140 | Spacecraft power systems | Passive cell balancing of a LEO Li-ion string
# Author: Aditya (aditya-astron)
# Date: 2027-01-01 IST
#
# Run: python3 study.py   (about 30 s, most of it numba compilation on first run)

import numpy as np

import balance as B

ORB = B.Orbit()
STR = B.reference_string()
Q0 = 0.65 * STR.cap_ah
DT = 10.0
N_LAST = 500                                   # orbits averaged for steady state
IDEAL = B.ideal_bleed(STR)


def run(bal, days=120, string=STR, q0=Q0, dt=DT):
    return B.simulate(string, q0, days, ORB, bal, dt)


def summary(r, string=STR):
    st = r["q_top"][-1] / string.cap_ah
    bl = B.steady_bleed(r, N_LAST, ORB.period_s)
    return dict(spread=np.ptp(st), smax=st.max(), use=B.usable_capacity(r["q_top"][-1], string.cap_ah),
                bleed=bl.sum(), excess=bl.sum() - B.ideal_bleed(string).sum(),
                veod=r["v_eod"][-1].min())


def section(t):
    print("\n" + t + "\n" + "-" * len(t))


def main():
    section("Reference string and orbit")
    print(f"8S1P, C = {STR.cap_ah.min():.3f}..{STR.cap_ah.max():.3f} Ah, R0 = {STR.r0.min()*1e3:.1f}.."
          f"{STR.r0.max()*1e3:.1f} mohm, leak = {STR.i_leak.min()*1e3:.2f}..{STR.i_leak.max()*1e3:.2f} mA")
    r = run(B.Balancer("ocv-cv", delta=0.002), days=30)
    q_out = -r["i_trace"][r["i_trace"] < 0].sum() * DT / 3600
    s_top = (r["q_top"][-1] / STR.cap_ah).mean()
    t_ecl = (ORB.period_s - ORB.sun_s) / 3600
    # Hand: at mid-eclipse SOC the cell gives P/8 = V I with V = OCV - R0 I
    e_mid = float(B.ocv(s_top - q_out / 2 / STR.cap_ah.mean()))
    p_c, r_m = ORB.p_eclipse / 8, STR.r0.mean()
    i_hand = (e_mid - np.sqrt(e_mid**2 - 4 * r_m * p_c)) / (2 * r_m)
    print(f"eclipse: {q_out*1e3:.1f} mAh out, DOD {q_out/5:.1%}; by hand OCV(mid) {e_mid:.3f} V, "
          f"I = {i_hand:.3f} A, {i_hand*t_ecl*1e3:.1f} mAh")
    print(f"top of charge SOC {s_top:.4f}, OCV slope there {float(B.docv(s_top)):.3f} V/unit SOC, "
          f"CV taper {r['t_cv'][-1]:.0f} s from {r['i_trace'][r['cv_trace'] > 0][0]:.2f} A to "
          f"{r['i_trace'][r['cv_trace'] > 0][-1]:.2f} A")
    print(f"ideal mean bleed = leak_max - leak_i, total {IDEAL.sum()*1e3:.2f} mA")

    section("No balancing, one year")
    r = run(B.Balancer("none"), days=365)
    dq = r["q"] - Q0
    t_h = len(r["days"]) * ORB.period_s / 3600
    drift_err = np.abs((dq - dq[0]) - (-(STR.i_leak - STR.i_leak[0]) * t_h)).max()
    print(f"q_i - q_0 against -(I_leak,i - I_leak,0) t after {t_h:.0f} h: max error {drift_err:.1e} Ah")
    st = r["q_top"] / STR.cap_ah
    for d in (30, 90, 180, 365):
        k = int(d * 86400 / ORB.period_s) - 1
        print(f"  day {d:3d}: top SOC {st[k].min():.4f}..{st[k].max():.4f}, usable "
              f"{B.usable_capacity(r['q_top'][k], STR.cap_ah):.3f} Ah, min EOD {r['v_eod'][k].min():.3f} V")
    hi = int(np.argmax(st[-1]))
    k_full = int(np.argmax(st[:, hi] >= 1.0))
    # Hand estimate: if the string limit held the mean top SOC fixed, the
    # least-leaky cell would climb at (mean leak - its leak) / C. It really
    # holds the sum of voltages, and the climbing cell moves up the steeper
    # end of the OCV curve, so it gets there later.
    rate = (STR.i_leak.mean() - STR.i_leak[hi]) / STR.cap_ah[hi] * 24
    est = (1.0 - st[0, hi]) / rate
    print(f"cell {hi} (leak {STR.i_leak[hi]*1e3:.2f} mA) passes 100 % SOC (OCV 4.20 V) at day "
          f"{r['days'][k_full]:.0f}; estimate {est:.0f} days; string voltage never exceeds "
          f"{8*ORB.v_cell_lim:.1f} V")

    section("Balancing policies, steady state after 120 days (Rb = 100 ohm)")
    print("policy   delta   top SOC spread  max top SOC  usable Ah   bleed mA  x ideal   bleed W")
    rows = {}
    for pol in ("cv", "charge", "ocv", "ocv-cv"):
        for dl in (0.005, 0.002):
            sm = summary(run(B.Balancer(pol, delta=dl)))
            rows[pol, dl] = sm
            print(f"{pol:7s} {dl*1e3:4.0f} mV   {sm['spread']:9.2%}    {sm['smax']:9.4f}   {sm['use']:8.4f}"
                  f"   {sm['bleed']*1e3:7.2f}  {sm['bleed']/IDEAL.sum():6.1f}   {sm['bleed']*4.0:.4f}")
    print(f"(weakest cell = {STR.cap_ah.min():.3f} Ah is the upper bound on usable capacity)")
    sm = rows["ocv-cv", 0.002]
    print(f"deadband: ocv-cv 2 mV spread {sm['spread']:.3%} vs delta / k = "
          f"{0.002/float(B.docv(s_top)):.3%}; ocv 5 mV {rows['ocv', 0.005]['spread']:.3%} vs "
          f"{0.005/float(B.docv(s_top)):.3%}")

    section("Causal controls")
    eq_r = B.String(STR.cap_ah, np.full(8, STR.r0.mean()), STR.i_leak)
    eq_c = B.String(np.full(8, STR.cap_ah.mean()), STR.r0, STR.i_leak)
    a = summary(run(B.Balancer("cv", delta=0.002), string=eq_r), eq_r)
    b = summary(run(B.Balancer("ocv", delta=0.001), string=eq_c, q0=0.65 * eq_c.cap_ah), eq_c)
    print(f"cv at 2 mV with all R0 equal:        spread {a['spread']:.3%}, excess bleed {a['excess']*1e3:.3f} mA")
    print(f"ocv at 1 mV with all capacities equal: spread {b['spread']:.3%}, excess bleed {b['excess']*1e3:.3f} mA")

    section("Capacity-spread threshold for IR-compensated balancing")
    r = run(B.Balancer("ocv-cv", delta=0.002), days=30)
    s_top = (r["q_top"][-1] / STR.cap_ah).mean()
    for pol, win in (("ocv", r["i_trace"] > 0), ("ocv-cv", r["cv_trace"] > 0)):
        pred = B.capacity_fight_threshold(STR, s_top, r["i_trace"], win, DT)
        lo, hi_ = 0.0002, 0.008
        for _ in range(12):
            mid = 0.5 * (lo + hi_)
            if summary(run(B.Balancer(pol, delta=mid), days=60))["excess"] > 2e-5:
                lo = mid
            else:
                hi_ = mid
        print(f"{pol:7s}: predicted delta* = W/2 = {pred*1e3:.3f} mV, simulated onset of excess bleed "
              f"{lo*1e3:.3f}..{hi_*1e3:.3f} mV")

    section("R0 estimate error, ocv-cv at 2 mV")
    z = np.array([1, -1, 1, -1, -1, 1, 1, -1], float)
    for lab, est in [("exact", STR.r0), ("+-5 %", STR.r0 * (1 + 0.05 * z)), ("+-10 %", STR.r0 * (1 + 0.10 * z)),
                     ("+-20 %", STR.r0 * (1 + 0.20 * z)), ("nominal 40 mohm", np.full(8, 0.040))]:
        sm = summary(run(B.Balancer("ocv-cv", delta=0.002, r0_est=est)))
        print(f"  {lab:16s} spread {sm['spread']:.3%}, usable {sm['use']:.4f} Ah, bleed x{sm['bleed']/IDEAL.sum():.1f}")

    section("Recovery from an 8 % SOC step, ocv-cv at 2 mV")
    t_cv = 1630.0
    for sign, lab in ((+1, "one cell high"), (-1, "one cell low")):
        q0 = Q0.copy()
        q0[3] += sign * 0.08 * STR.cap_ah[3]
        for rb in (33.0, 100.0, 330.0, 1000.0):
            r = run(B.Balancer("ocv-cv", delta=0.002, r_bleed=rb), days=40, q0=q0)
            st = r["q_top"] / STR.cap_ah
            ok = np.nonzero(np.ptp(st, axis=1) < 0.01)[0]
            n_rec = ok[0] + 1 if ok.size else np.inf
            # first orbit's top misalignment minus the 1 % target, bled for the whole taper
            dq = (np.ptp(st[0]) - 0.01) * STR.cap_ah.mean()
            est = B.recovery_orbits(dq, rb, 4.08, t_cv)
            print(f"  {lab}, Rb {rb:6.0f} ohm ({4.08/rb*1e3:5.1f} mA): within 1 % after {n_rec:5.0f} orbits, "
                  f"estimate {est:6.1f}")

    section("Step size (ocv-cv 2 mV and cv 5 mV, 120 days)")
    for dt in (20.0, 10.0, 5.0):
        a = summary(run(B.Balancer("ocv-cv", delta=0.002), dt=dt))
        b = summary(run(B.Balancer("cv", delta=0.005), dt=dt))
        print(f"  dt {dt:4.0f} s: ocv-cv spread {a['spread']:.4%} bleed {a['bleed']*1e3:.3f} mA | "
              f"cv spread {b['spread']:.4%} bleed {b['bleed']*1e3:.2f} mA")


if __name__ == "__main__":
    main()
