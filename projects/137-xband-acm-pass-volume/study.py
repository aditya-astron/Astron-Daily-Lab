# Astron Built this AP
# Project 137 | RF link budgets | X-band LEO downlink: DVB-S2 ACM vs fixed MODCOD pass volume
# Author: Aditya (aditya-astron)
# Date: 2026-12-31 IST
#
# Run: python3 study.py
#
# How much does ACM buy over the best fixed MODCOD on a 600 km X-band
# downlink, and how does the answer change between a simple nadir patch and
# a shaped isoflux antenna?

import math

import numpy as np

from acm_link import (R_EARTH, Downlink, GroundStation, IsofluxAntenna,
                      PatchAntenna, efficient_frontier, fspl_db,
                      geometry_from_central_angle, central_angle_from_elevation,
                      modcod_table)

ALT = 600e3
EL_MASK = 5.0
GB = 8e9  # bits per gigabyte


def links(margin=1.0):
    r = R_EARTH + ALT
    return {
        "patch": Downlink(altitude=ALT, antenna=PatchAntenna(q=1.5, loss_db=1.0),
                          el_mask_deg=EL_MASK, impl_margin_db=margin),
        "isoflux": Downlink(altitude=ALT,
                            antenna=IsofluxAntenna(r, math.radians(EL_MASK)),
                            el_mask_deg=EL_MASK, impl_margin_db=margin),
    }


def section(title):
    print()
    print(title)
    print("-" * len(title))


def main():
    table = modcod_table()
    frontier = efficient_frontier(table)
    L = links()

    section("DVB-S2 frontier (normal frames, pilots off)")
    print(f"{'MODCOD':<14}{'eta b/sym':>10}{'Es/N0 dB':>10}{'Shannon gap dB':>16}")
    for name, eta, thr in frontier:
        gap = thr - 10 * math.log10(2 ** eta - 1)
        print(f"{name:<14}{eta:>10.4f}{thr:>10.2f}{gap:>16.2f}")
    print(f"{len(frontier)} of {len(table)} MODCODs are on the frontier; "
          f"skipped: {', '.join(r[0] for r in table if r not in frontier)}")

    section("Link budget vs elevation (2 W, 100 Msym/s, 3.7 m dish)")
    gs = GroundStation()
    print(f"ground G = {gs.gain_db:.2f} dBi, isoflux K = "
          f"{10 * math.log10(L['isoflux'].antenna.k):.2f} dBi at nadir")
    print(f"{'el':>4}{'range km':>10}{'nadir':>7}{'FSPL':>8}{'Tsys K':>8}"
          f"{'G/T':>7}{'Gpatch':>8}{'Giso':>7}{'EsN0 p':>8}{'EsN0 i':>8}")
    r = R_EARTH + ALT
    for e in (5, 10, 20, 30, 45, 60, 90):
        el = math.radians(e)
        d, _, nadir = geometry_from_central_angle(central_angle_from_elevation(el, r), r)
        print(f"{e:>4}{d / 1e3:>10.1f}{math.degrees(nadir):>7.1f}"
              f"{fspl_db(d, gs.freq):>8.2f}{gs.t_sys(el):>8.1f}{gs.g_over_t_db(el):>7.2f}"
              f"{L['patch'].antenna.gain_db(nadir):>8.2f}"
              f"{L['isoflux'].antenna.gain_db(nadir):>7.2f}"
              f"{L['patch'].esn0_at_elevation(el):>8.2f}"
              f"{L['isoflux'].esn0_at_elevation(el):>8.2f}")

    section("Overhead pass (beta = 0), 1 dB implementation margin")
    for key, link in L.items():
        T = 2 * link.pass_half_angle(0.0) / link.n
        fixed = sorted(((link.fixed_volume(row, 0.0), row[0]) for row in table),
                       reverse=True)
        acm = link.acm_volume(frontier, 0.0)
        sh = link.shannon_volume(0.0)
        print(f"{key:<8} pass {T:.1f} s | ACM {acm / GB:.2f} GB | best fixed "
              f"{fixed[0][1]} {fixed[0][0] / GB:.2f} GB ({fixed[0][0] / acm:.1%}) | "
              f"next {fixed[1][1]} {fixed[1][0] / GB:.2f} GB | Shannon {sh / GB:.2f} GB "
              f"(ACM at {acm / sh:.1%})")

    # Over many passes the ground-track offset beta is close to uniform on
    # [0, beta_mask]; average with Gauss-Legendre in beta.
    section("Pass ensemble: uniform cross-track offset, mean per pass")
    nodes, weights = np.polynomial.legendre.leggauss(24)
    for key, link in L.items():
        bm = link.g_mask
        betas = 0.5 * bm * (nodes + 1)
        w = 0.5 * weights  # mean over [0, bm]
        el_max = np.degrees([link.max_elevation(b) for b in betas])
        V_fixed = np.array([[link.fixed_volume(row, b) for row in table]
                            for b in betas])
        V_acm = np.array([link.acm_volume(frontier, b) for b in betas])
        mean_fixed = w @ V_fixed
        k = int(np.argmax(mean_fixed))
        per_pass_best = w @ V_fixed.max(axis=1)
        mean_acm = w @ V_acm
        dur = w @ np.array([2 * link.pass_half_angle(b) / link.n for b in betas])
        print(f"{key}: mean pass {dur:.0f} s, ACM {mean_acm / GB:.2f} GB | one MODCOD for "
              f"all passes: {table[k][0]} {mean_fixed[k] / GB:.2f} GB ({mean_fixed[k] / mean_acm:.1%}) | "
              f"best MODCOD chosen per pass: {per_pass_best / GB:.2f} GB "
              f"({per_pass_best / mean_acm:.1%})")
        if key == "patch":
            print(f"  P(el_max > 30 deg) = {_frac_above(link, 30):.3f}, "
                  f"P(el_max > 60 deg) = {_frac_above(link, 60):.3f}")
            print(f"  {'beta deg':>8}{'el_max':>8}{'ACM GB':>8}  best fixed")
            for i in range(0, 24, 4):
                j = int(np.argmax(V_fixed[i]))
                print(f"  {math.degrees(betas[i]):>8.2f}{el_max[i]:>8.1f}"
                      f"{V_acm[i] / GB:>8.2f}  {table[j][0]} {V_fixed[i, j] / GB:.2f}")

    section("Weather: fixed MODCOD carrying a fade margin, ACM tracking clear sky")
    for key, link in L.items():
        acm = link.acm_volume(frontier, 0.0)
        out = []
        for extra in (0.0, 2.0, 4.0):
            l2 = links(margin=1.0 + extra)[key]
            best = max(l2.fixed_volume(row, 0.0) for row in table)
            out.append(f"+{extra:.0f} dB {best / acm:.1%}")
        print(f"{key:<8} best fixed / clear-sky ACM, overhead pass: " + ", ".join(out))


def _frac_above(link, el_deg):
    b = central_angle_from_elevation(math.radians(el_deg), link.r)
    return b / link.g_mask


if __name__ == "__main__":
    main()
