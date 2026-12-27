# Astron Built this AP
# Project 129 | Navigation | Photon-limited X-ray pulsar TOA estimation
# Author: Aditya (aditya-astron)
# Date: 2026-12-27 IST
#
# Design study: how well two pulsar profiles range, when the ML estimator
# reaches its Cramer-Rao bound, where it breaks down at low photon counts,
# what epoch folding into bins costs, and what an unknown velocity costs.
#
# Rates are assumed scenario values for a detector of roughly 0.1 m^2, not
# fitted to catalogue fluxes; the profiles are Crab-like and MSP-like shapes.

import numpy as np
from xnav import (Profile, C_LIGHT, fisher_rate, crlb_phase, crlb_range,
                  fisher_binned, mle_phase, mle_phase_freq, mle_binned, wrap,
                  secondary_offsets, lock_probability, lock_probability_gauss,
                  predicted_rmse)

CRAB = Profile(alpha=1000.0, beta=2000.0, freq=29.6,
               peaks=[(0.6, 0.0, 100.0), (0.4, 0.40, 60.0)])
MSP = Profile(alpha=0.2, beta=1.0, freq=641.9,
              peaks=[(0.55, 0.0, 80.0), (0.45, 0.47, 80.0)])


def mc_phase_errors(prof, T, trials, rng):
    e = np.empty(trials)
    for k in range(trials):
        d = rng.uniform(-0.5, 0.5)
        _, phi = prof.sample(T, rng, delta=d)
        e[k] = wrap(mle_phase(phi, prof) - d)
    return e


def section_profiles():
    print("== Profiles and Cramer-Rao bound (known frequency)")
    print(f"{'':6s} {'f Hz':>7s} {'rate c/s':>9s} {'J 1/s':>11s} "
          f"{'c/(f sqrt J) m s^.5':>20s} {'sig 100 s':>10s} {'sig 1000 s':>11s} {'T for 1 km':>11s}")
    for name, p in (("Crab", CRAB), ("MSP", MSP)):
        J = fisher_rate(p)
        fom = C_LIGHT / (p.freq * np.sqrt(J))
        print(f"{name:6s} {p.freq:7.1f} {p.total_rate:9.1f} {J:11.4g} {fom:20.1f} "
              f"{crlb_range(p, 100)/1e3:8.3f}km {crlb_range(p, 1000)/1e3:9.3f}km "
              f"{(fom/1e3)**2:9.1f} s")
    print()


def section_efficiency(rng):
    print("== Crab-like: ML phase RMSE vs CRLB, 2000 trials each")
    print(f"{'T s':>6s} {'counts':>7s} {'RMSE cyc':>10s} {'CRLB cyc':>10s} {'ratio':>7s} "
          f"{'+-2se':>6s} {'predicted':>10s}")
    for T in (0.02, 0.03, 0.05, 0.2, 1.0):
        e = mc_phase_errors(CRAB, T, 2000, rng)
        r = np.sqrt(np.mean(e**2))
        c = crlb_phase(CRAB, T)
        print(f"{T:6.2f} {CRAB.total_rate*T:7.0f} {r:10.3e} {c:10.3e} {r/c:7.3f} "
              f"{2*0.5/np.sqrt(2000)*r/c:6.3f} {predicted_rmse(CRAB, T):10.3e}")
    print()


def section_threshold(rng):
    p = MSP
    ds = secondary_offsets(p)
    print("== MSP-like: low-count threshold")
    print("secondary maxima of the expected log-likelihood at offsets",
          ", ".join(f"{d:+.4f}" for d in ds), "cycles")
    print(f"{'T s':>6s} {'counts':>7s} {'MC RMSE':>9s} {'saddle':>9s} {'Gauss':>9s} "
          f"{'CRLB':>9s} {'MC lock':>8s} {'pred lock':>9s}")
    for T in (60, 120, 160, 200, 240, 320, 400, 800):
        e = mc_phase_errors(p, T, 4000, rng)
        lock = np.mean(np.abs(e) > 0.1)
        pl = sum(lock_probability(p, T, d) for d in ds)
        c2 = crlb_phase(p, T)**2
        pg = [min(lock_probability_gauss(p, T, d), 0.5) for d in ds]
        g = np.sqrt((1 - sum(pg)) * c2 + sum(q * d * d for q, d in zip(pg, ds)))
        print(f"{T:6.0f} {p.total_rate*T:7.0f} {np.sqrt(np.mean(e**2)):9.2e} "
              f"{predicted_rmse(p, T):9.2e} {g:9.2e} {np.sqrt(c2):9.2e} "
              f"{lock:8.4f} {pl:9.4f}")
    # dwell needed for a total lock probability of 1e-3
    lo, hi = 10.0, 5000.0
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if sum(lock_probability(p, mid, d) for d in ds) > 1e-3:
            lo = mid
        else:
            hi = mid
    print(f"P_lock = 1e-3 needs T = {hi:.0f} s ({p.total_rate*hi:.0f} counts, "
          f"{p.alpha*hi:.0f} pulsed); CRLB there {crlb_range(p, hi)/1e3:.1f} km")
    print()


def section_binning(rng):
    print("== Epoch folding: binned Fisher information / unbinned, averaged over bin phase")
    print(f"{'bins':>5s} {'Crab':>7s} {'MSP':>7s}")
    for b in (8, 16, 32, 64, 128, 256):
        out = []
        for p in (CRAB, MSP):
            J = fisher_rate(p)
            eff = np.mean([fisher_binned(p, 1.0, b, o) for o in np.linspace(0, 1, 16, endpoint=False)]) / J
            out.append(eff)
        print(f"{b:5d} {out[0]:7.4f} {out[1]:7.4f}")
    T, b, n = 1.0, 16, 2000
    e = np.empty(n)
    offs = np.empty(n)
    for k in range(n):
        d = rng.uniform(-0.5, 0.5)
        _, phi = CRAB.sample(T, rng, delta=d)
        e[k] = wrap(mle_binned(phi, CRAB, T, b) - d)
        offs[k] = (d * b) % 1.0
    pred = np.mean([1.0 / fisher_binned(CRAB, T, b, o) for o in offs])
    print(f"Crab, 16 bins, T = 1 s: binned-ML RMSE {np.sqrt(np.mean(e**2)):.4e} vs "
          f"predicted {np.sqrt(pred):.4e} (unbinned CRLB {crlb_phase(CRAB, T):.4e})")
    print()


def section_frequency(rng):
    print("== Unknown frequency (velocity error), Crab-like, T = 1 s, 2000 trials")
    T, n = 1.0, 2000
    J = fisher_rate(CRAB)
    for centred in (False, True):
        ed, en = np.empty(n), np.empty(n)
        for k in range(n):
            d = rng.uniform(-0.5, 0.5)
            nu = rng.normal(0.0, 0.01)
            t, phi = CRAB.sample(T, rng, delta=d, nu=nu)
            dh, nh = mle_phase_freq(t, phi, CRAB, T, centred=centred)
            dref = d + (0.5 * T * nu if centred else 0.0)
            ed[k], en[k] = wrap(dh - dref), nh - nu
        fac = 1.0 if centred else 4.0
        print(f"{'centred' if centred else 'start  '} epoch: var(delta) / (1/TJ) = "
              f"{np.var(ed)*T*J:.3f} (theory {fac:.0f}), var(nu) / (12/T^3 J) = "
              f"{np.var(en)*T**3*J/12:.3f} (theory 1)")
    for name, p in (("Crab", CRAB), ("MSP", MSP)):
        T = 1000.0
        sv = C_LIGHT / p.freq * np.sqrt(12.0 / (T**3 * fisher_rate(p)))
        drift = p.freq / C_LIGHT * 1.0 * T / crlb_phase(p, T)
        print(f"{name}: T = 1000 s, velocity sigma {sv:.3g} m/s; a 1 m/s error drifts "
              f"phase by {drift:.3g} CRLB sigmas over the dwell")
    print()


if __name__ == "__main__":
    rng = np.random.default_rng(20261227)
    section_profiles()
    section_efficiency(rng)
    section_threshold(rng)
    section_binning(rng)
    section_frequency(rng)
