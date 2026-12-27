# Astron Built this AP
# Project 131 | Kalman filtering and sensor fusion | Sounding-rocket trajectory reconstruction across a GPS outage
# Author: Aditya (aditya-astron)
# Date: 2026-12-27 IST
#
# Post-flight reconstruction study: how much of a GPS outage through boost the
# RTS smoother recovers, which accelerometer error dominates, and what the pad
# dwell and outage length buy.
#
# Run: python3 study.py

import numpy as np
from rts import G0, RE, NX, Model, kalman_filter, rts_smoother, flight_profile

DT = 0.1
H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
R = np.diag([8.0**2, 0.15**2])            # GPS 1-sigma: 8 m altitude, 0.15 m/s
Q_ACC = (0.3 / 60.0)**2                   # 0.3 m/s/sqrt(h) velocity random walk
Q_BIAS = (3e-5)**2                        # bias random walk, (m/s^2)^2/s
SIG0 = np.array([2.0, 0.05, 0.05, 3e-3])  # prior: 2 m, 0.05 m/s, 5 mg, 3000 ppm
F_BURN, T_BURN = 100.0, 12.0


def setup(t_pad=120.0, lost=2.0, reacq=65.0, q_acc=Q_ACC, q_bias=Q_BIAS, sig0=SIG0):
    t, f = flight_profile(DT, t_pad, T_BURN, F_BURN)
    m = Model(f, DT, q_acc, q_bias)
    tm = t - t_pad
    step = int(round(1.0 / DT))
    have = np.zeros(len(t), bool)
    have[::step] = True
    have &= ~((tm >= lost) & (tm < reacq))
    return m, tm, have, np.diag(sig0**2)


def run_cov(m, have, P0):
    # Covariances do not depend on the data; feed zeros.
    meas = [np.zeros(2) if h else None for h in have]
    xp, Pp, xf, Pf = kalman_filter(m, np.zeros(NX), P0, H, R, meas)
    xs, Ps = rts_smoother(m, xp, Pp, xf, Pf)
    return Pf, Ps


def gap_stats(tm, Pf, Ps, lost, reacq):
    g = (tm >= lost) & (tm < reacq)
    sf = np.sqrt(Pf[g, 0, 0]); ss = np.sqrt(Ps[g, 0, 0])
    vf = np.sqrt(Pf[g, 1, 1]); vs = np.sqrt(Ps[g, 1, 1])
    i = np.argmax(ss)
    return dict(filt_h_end=sf[-1], filt_v_end=vf[-1], sm_h_peak=ss[i],
                t_peak=tm[g][i], sm_v_peak=vs.max())


def main():
    t_apo = T_BURN + (F_BURN - G0) * T_BURN / G0
    v_bo = (F_BURN - G0) * T_BURN
    h_apo = 0.5 * (F_BURN - G0) * T_BURN**2 + v_bo**2 / (2 * G0)
    print("Flight: boost %.0f s at %.0f m/s^2, burnout %.1f m/s, apogee %.1f km at T+%.1f s"
          " (flat gravity)" % (T_BURN, F_BURN, v_bo, h_apo / 1e3, t_apo))
    w = np.sqrt(2 * G0 / RE)
    print("Vertical-channel time constant sqrt(Re/2g0) = %.0f s; over a 63 s outage an"
          " initial altitude error grows by cosh = %.5f" % (1 / w, np.cosh(w * 63.0)))

    # Nominal case
    m, tm, have, P0 = setup()
    Pf, Ps = run_cov(m, have, P0)
    st = gap_stats(tm, Pf, Ps, 2.0, 65.0)
    print("\nNominal: 120 s pad, GPS lost T+2 s, reacquired T+65 s (1 Hz, 8 m / 0.15 m/s)")
    print("  filter    sigma_h just before reacquisition  %7.2f m   sigma_v %6.3f m/s"
          % (st['filt_h_end'], st['filt_v_end']))
    print("  smoother  peak sigma_h inside the outage     %7.2f m   at T+%.1f s, peak sigma_v %6.3f m/s"
          % (st['sm_h_peak'], st['t_peak'], st['sm_v_peak']))
    k0 = np.searchsorted(tm, 0.0)
    ke = len(tm) - 1
    kr = np.searchsorted(tm, 65.0)
    for name, j, sc in [("bias", 2, 1e3 / G0), ("scale", 3, 1e6)]:
        unit = "mg" if name == "bias" else "ppm"
        print("  sigma_%-5s prior %7.2f  at liftoff (filter) %7.2f  after reacq (filter) %7.2f"
              "  end %7.2f  liftoff (smoother) %7.2f %s"
              % (name, np.sqrt(P0[j, j]) * sc, np.sqrt(Pf[k0, j, j]) * sc,
                 np.sqrt(Pf[kr, j, j]) * sc, np.sqrt(Pf[ke, j, j]) * sc,
                 np.sqrt(Ps[k0, j, j]) * sc, unit))
    c = Pf[k0, 2, 3] / np.sqrt(Pf[k0, 2, 2] * Pf[k0, 3, 3])
    print("  bias/scale correlation at liftoff (filter) %.4f: the pad sees only b + g0 s" % c)

    # Monte Carlo check of the nominal sigmas
    rng = np.random.default_rng(2026)
    runs = 500
    g = (tm >= 2.0) & (tm < 65.0)
    ef_end = []; es_gap = []
    for _ in range(runs):
        z = m.simulate(np.sqrt(np.diag(P0)) * rng.standard_normal(NX), rng)
        meas = [H @ z[k] + np.sqrt(np.diag(R)) * rng.standard_normal(2) if have[k] else None
                for k in range(len(tm))]
        xp, Pp_, xf, Pf_ = kalman_filter(m, np.zeros(NX), P0, H, R, meas)
        xs, _ = rts_smoother(m, xp, Pp_, xf, Pf_)
        ef_end.append(z[g][-1, 0] - xf[g][-1, 0])
        es_gap.append(z[g, 0] - xs[g, 0])
    es_gap = np.array(es_gap)
    i = np.argmax(np.sqrt(Ps[g, 0, 0]))
    print("  Monte Carlo (%d runs): filter h RMS at reacq %.2f m (sigma %.2f), smoother h RMS"
          " at T+%.1f s %.2f m (sigma %.2f)" % (runs, np.sqrt(np.mean(np.square(ef_end))),
                                                st['filt_h_end'], tm[g][i],
                                                np.sqrt(np.mean(es_gap[:, i]**2)), st['sm_h_peak']))

    # Sensitivity: remove one error source at a time. The sources interact
    # (the pad only calibrates b + g0 s), so the removals are not additive.
    print("\nSensitivity, one error source removed at a time (outage T+2 to T+65 s):")
    print("  %-34s %12s %14s" % ("case", "filter h end", "smoother peak"))
    tiny = 1e-9
    cases = [("nominal", Q_ACC, Q_BIAS, SIG0),
             ("no velocity random walk", 0.0, Q_BIAS, SIG0),
             ("no bias (prior or walk)", Q_ACC, 0.0, np.array([2.0, 0.05, tiny, 3e-3])),
             ("no scale-factor error", Q_ACC, Q_BIAS, np.array([2.0, 0.05, 0.05, tiny])),
             ("scale factor calibrated to 100 ppm", Q_ACC, Q_BIAS, np.array([2.0, 0.05, 0.05, 1e-4]))]
    for name, qa, qb, s0 in cases:
        m2, tm2, have2, P02 = setup(q_acc=qa, q_bias=qb, sig0=s0)
        Pf2, Ps2 = run_cov(m2, have2, P02)
        s2 = gap_stats(tm2, Pf2, Ps2, 2.0, 65.0)
        print("  %-34s %10.2f m %12.2f m" % (name, s2['filt_h_end'], s2['sm_h_peak']))
    # Hand check of the dominant term. The pad pins b + g0 s, so with s the
    # only error the acceleration error is s (f - g0): +(f - g0) s in boost but
    # -g0 s in coast, where the (anti-correlated) bias shows through. Integrate
    # from the last fix at T+1 to reacquisition.
    kl = np.searchsorted(tm, 1.0)
    ss = np.sqrt(Pf[kl, 3, 3])
    ta, tb = 1.0, 65.0
    dv = ss * ((F_BURN - G0) * (T_BURN - ta) - G0 * (tb - T_BURN))
    dh = ss * ((F_BURN - G0) * ((T_BURN - ta) * tb - (T_BURN**2 - ta**2) / 2)
               - G0 * (tb - T_BURN)**2 / 2)
    print("  hand estimate from sigma_s = %.0f ppm at the last fix (%.0f at liftoff),"
          " acceleration error s (f - g0):" % (ss * 1e6, np.sqrt(Pf[k0, 3, 3]) * 1e6))
    print("    dv = %.3f m/s (filter %.3f), dh = %.1f m (filter %.1f)"
          % (abs(dv), st['filt_v_end'], dh, st['filt_h_end']))

    print("\nLock-loss time (reacquired T+65 s):")
    print("  %10s %14s %12s %14s" % ("lost [s]", "sigma_s [ppm]", "filter h end", "smoother peak"))
    for lo in [0.0, 1.0, 2.0, 4.0, 8.0]:
        m2, tm2, have2, P02 = setup(lost=lo)
        Pf2, Ps2 = run_cov(m2, have2, P02)
        s2 = gap_stats(tm2, Pf2, Ps2, lo, 65.0)
        kl2 = np.searchsorted(tm2, lo)
        print("  %10.0f %14.0f %10.2f m %12.2f m"
              % (lo, np.sqrt(Pf2[kl2, 3, 3]) * 1e6, s2['filt_h_end'], s2['sm_h_peak']))

    print("\nPad dwell (outage T+2 to T+65 s):")
    print("  %8s %12s %14s %16s" % ("pad [s]", "filter h end", "smoother peak", "sigma_b lift [mg]"))
    for tp in [5.0, 30.0, 120.0, 600.0]:
        m2, tm2, have2, P02 = setup(t_pad=tp)
        Pf2, Ps2 = run_cov(m2, have2, P02)
        s2 = gap_stats(tm2, Pf2, Ps2, 2.0, 65.0)
        k0 = np.searchsorted(tm2, 0.0)
        print("  %8.0f %10.2f m %12.2f m %16.3f"
              % (tp, s2['filt_h_end'], s2['sm_h_peak'], np.sqrt(Pf2[k0, 2, 2]) * 1e3 / G0))

    print("\nOutage length (lock lost T+2 s, 120 s pad):")
    print("  %10s %12s %14s %8s %20s" % ("reacq [s]", "filter h end", "smoother peak",
                                         "ratio", "VRW bridge sqrt(qT^3/192)"))
    for ra in [20.0, 40.0, 65.0, 100.0, 140.0]:
        m2, tm2, have2, P02 = setup(reacq=ra)
        Pf2, Ps2 = run_cov(m2, have2, P02)
        s2 = gap_stats(tm2, Pf2, Ps2, 2.0, ra)
        T = ra - 2.0
        print("  %10.0f %10.2f m %12.2f m %8.1f %18.2f m"
              % (ra, s2['filt_h_end'], s2['sm_h_peak'], s2['filt_h_end'] / s2['sm_h_peak'],
                 np.sqrt(Q_ACC * T**3 / 192)))


if __name__ == "__main__":
    main()
