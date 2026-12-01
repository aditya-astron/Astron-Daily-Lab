# Astron Built this AP
# Project 073 | Laser/optical communication | LEO optical downlink through turbulence: aperture averaging vs single-mode fiber coupling
# Author: Aditya (aditya-astron)
# Date: 2026-12-01 IST
"""
A 1550 nm LEO downlink into a sea-level ground station under HV5/7.

Question: how large should the receive telescope be? A bigger aperture
averages scintillation, but a receiver that couples into single-mode fiber
(coherent detection, EDFA preamp) loses coupling once D passes r0. Compare
the power delivered at 1 % outage by

  * a photon-bucket receiver (large-area APD or multimode fiber): D^2 * I_1%
  * SMF with a fast steering mirror removing tip/tilt: D^2 * (eta * I)_1%
  * SMF with no tilt correction

at 20 deg elevation, where turbulence is worst during a usable pass.
"""
import numpy as np

import turbulence as tb
import coupling as cp

LAM = 1.55e-6
P_OUT = 0.01
N_MC = 20000


def section(title):
    print()
    print(title)
    print("-" * len(title))


def main():
    rng = np.random.default_rng(20261201)

    section("HV5/7 reference values (0.5 um, zenith)")
    print(f"r0     = {tb.fried_r0(0.5e-6, 0.0) * 100:6.2f} cm   (named value 5 cm)")
    print(f"theta0 = {tb.isoplanatic_angle(0.5e-6, 0.0) * 1e6:6.2f} urad (named value 7 urad)")
    print(f"Rytov constant 8 pi^2 0.033 * (-Gamma(-5/6) cos(5 pi/12))/2 = {tb.RYTOV_PLANE:.4f}")
    print(f"single-layer large-aperture limit A -> {tb.C_INF:.4f} q^(-7/6)")
    print(f"uniform path: (11/18) * that = {11 / 18 * tb.C_INF:.4f}, "
          f"fit [1 + 1.062 q]^(-7/6) -> {1.062 ** (-7 / 6):.4f}")

    section("1550 nm downlink vs elevation")
    print(" elev   r0[cm]  theta0[urad]  sigma_R^2  sigma_I^2(D=0.1 m)  (0.3 m)")
    for el in (90, 45, 30, 20, 15):
        zen = np.radians(90 - el)
        print(f"{el:5d}  {tb.fried_r0(LAM, zen) * 100:7.2f}  {tb.isoplanatic_angle(LAM, zen) * 1e6:11.2f}"
              f"  {tb.rytov_plane(LAM, zen):9.4f}  {tb.scintillation_index(LAM, zen, 0.1):17.4f}"
              f"  {tb.scintillation_index(LAM, zen, 0.3):7.4f}")

    zen = np.radians(70.0)
    r0 = tb.fried_r0(LAM, zen)

    section("SMF coupling vs D/r0: exact Kolmogorov, quadratic approx, Monte Carlo")
    pc = cp.PupilCoupler(48)
    print(f"pupil samples {pc.n}, eta(no turbulence) = {pc.eta(np.zeros((pc.n, 1)))[0]:.4f}"
          f" (continuous {cp.ETA0_MAX:.4f} at beta = {cp.ETA0_BETA:.4f})")
    print(" D/r0   exact   quadratic   MC mean (+-1 sd)   best beta  eta(best)")
    for d in (0.5, 1, 2, 3, 4, 6):
        raw, _ = cp.coupling_monte_carlo(pc, d, 4000, rng)
        bb, eb = cp.best_beta(d)
        print(f"{d:5.1f}  {cp.mean_coupling_kolmogorov(d):6.4f}  {cp.mean_coupling_quadratic(d):9.4f}"
              f"   {raw.mean():6.4f} +- {raw.std() / np.sqrt(raw.size):6.4f}"
              f"   {bb:8.3f}  {eb:8.4f}")

    section(f"Receiver trade at 20 deg elevation, r0 = {r0 * 100:.2f} cm, outage {P_OUT:.0%}")
    print("power at outage relative to a 10 cm photon bucket at its mean [dB]")
    print("  D[cm] D/r0  sigma_I^2  scint fade  bucket   <eta>tt  eta_tt,1%  SMF+FSM   SMF no-FSM")
    rows = []
    for D in (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60):
        d = D / r0
        s2 = tb.scintillation_index(LAM, zen, D)
        fade = tb.lognormal_fade_db(s2, P_OUT)
        sl = np.sqrt(np.log1p(s2))
        I = np.exp(-0.5 * sl ** 2 + sl * rng.standard_normal(N_MC))
        raw, tt = cp.coupling_monte_carlo(pc, d, N_MC, rng)
        area = 10 * np.log10((D / 0.10) ** 2)
        bucket = area - fade
        smf_tt = area + 10 * np.log10(np.quantile(tt * I, P_OUT))
        smf_raw = area + 10 * np.log10(np.quantile(raw * I, P_OUT))
        rows.append((D, smf_tt))
        print(f"{D * 100:6.1f} {d:5.2f}  {s2:9.4f}  {fade:9.2f}  {bucket:7.2f}"
              f"   {tt.mean():6.3f}  {np.quantile(tt, P_OUT):9.4f}  {smf_tt:7.2f}  {smf_raw:9.2f}")
    Dbest, best = max(rows, key=lambda r: r[1])
    print(f"SMF+FSM peaks at D = {Dbest * 100:.1f} cm ({Dbest / r0:.2f} r0): {best:+.2f} dB")


if __name__ == "__main__":
    main()
