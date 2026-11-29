# Astron Built this AP
# Project 070 | RF link budgets / Antennas | LEO Ka-band phased-array downlink: directivity, tapers, grating lobes, scan loss
# Author: Aditya (aditya-astron)
# Date: 2026-11-29 IST
"""
Sizing a Ka-band electronically steered downlink array for a 550 km LEO
satellite that has to hold 1.5 Gbit/s to a ground station from zenith down to
10 deg elevation, plus the array-theory checks the sizing leans on.

  1. Taylor taper trade on a 32-element line: sidelobe vs taper loss vs beamwidth
  2. Grating-lobe onset: where directivity peaks vs element spacing at large scan
  3. Scan loss of the planar array directivity -> cos(theta) for large N
  4. Link: smallest N x N array closing with >= 3 dB at every elevation >= 10 deg
"""
import numpy as np
import phased_array as pa

DEG = np.pi / 180.0


def db(x):
    return 10.0 * np.log10(x)


def taylor_trade():
    print("1. Taylor n-bar taper, N = 32, d = lambda/2, nbar = 5")
    print("   design SLL   measured PSL   taper loss   HPBW / uniform")
    n, d = 32, 0.5
    bw0 = pa.half_power_beamwidth_u(np.ones(n), d)
    print(f"   uniform      {pa.peak_sidelobe_db(np.ones(n), d):8.2f} dB      0.000 dB      1.000")
    for sll in (-20, -25, -30, -35, -40):
        w = pa.taylor_weights(n, sll, 5)
        psl = pa.peak_sidelobe_db(w, d)
        eta = pa.taper_efficiency(w)
        bw = pa.half_power_beamwidth_u(w, d)
        print(f"   {sll:5d} dB     {psl:8.2f} dB     {-db(eta):6.3f} dB      {bw / bw0:.3f}")
    print()


def grating_lobes():
    print("2. Grating-lobe onset (directivity vs spacing at fixed scan)")
    n, s = 32, np.sin(60 * DEG)
    ds = np.linspace(0.40, 0.70, 3001)
    D = np.array([pa.linear_directivity_closed(np.ones(n), d, s) for d in ds])
    i = int(np.argmax(D))
    print(f"   linear N = 32 isotropic, 60 deg scan: peak D at d = {ds[i]:.4f} lambda "
          f"({db(D[i]):.2f} dBi)")
    print(f"     bracket (1 - 1/N)/(1 + sin) = {(1 - 1 / n) / (1 + s):.4f}  "
          f"1/(1 + sin) = {1 / (1 + s):.4f}")
    t = 65 * DEG
    print("   planar 16 x 16, cos^1.2 element, 65 deg scan (phi = 0):")
    print("     d/lambda   D (dBi)   D - 4 pi N^2 d^2 cos(t) (dB)")
    for d in (0.45, 0.50, 0.52, 0.53, 0.55, 0.60, 0.70):
        A = pa.SeparableArray(np.ones(16), np.ones(16), d, d, q=1.2)
        Dp = A.directivity(t, 0.0)
        print(f"     {d:6.3f}    {db(Dp):6.2f}    {db(Dp / (4 * np.pi * 256 * d * d * np.cos(t))):+6.2f}")
    print(f"     grating lobe enters visible space at d = 1/(1 + sin 65) = {1 / (1 + np.sin(t)):.4f}")
    print()


def scan_loss():
    print("3. Planar directivity scan loss, d = lambda/2, uniform, cos^1.2 element pattern")
    print("     N      D0 / (pi N^2)   loss@30   loss@50   loss@65 (dB, phi = 0)")
    for n in (8, 16, 32):
        A = pa.SeparableArray(np.ones(n), np.ones(n), 0.5, 0.5, q=1.2)
        d0 = A.directivity(0.0, 0.0)
        loss = [db(A.directivity(a * DEG, 0.0) / d0) for a in (30, 50, 65)]
        print(f"   {n:4d}       {d0 / (np.pi * n * n):.4f}        "
              + "   ".join(f"{x:6.2f}" for x in loss))
    print("   cos(t)              " + "   ".join(f"{db(np.cos(a * DEG)):6.2f}" for a in (30, 50, 65)))
    print("   cos^1.2(t)          " + "   ".join(f"{1.2 * db(np.cos(a * DEG)):6.2f}" for a in (30, 50, 65)))
    print("   Directivity alone falls as the projected aperture; the extra cos^0.2 is the")
    print("   active mismatch the realised gain must carry, so the link uses")
    print("   G = N^2 4 pi d^2 cos^q(t) (Hannan cell gain) rather than the directivity.")
    print()


# Link parameters
LINK = dict(
    h_km=550.0,
    f_hz=26.0e9,          # EESS Ka-band downlink, 25.5-27 GHz
    rb=1.5e9,             # QPSK r = 3/4 at 1 Gsym/s, 0.35 roll-off fits 1.5 GHz
    ebn0_req_db=3.3,      # DVB-S2 QPSK 3/4 threshold 4.03 dB Es/N0 -> 2.3 dB Eb/N0, +1 dB implementation
    margin_db=3.0,
    gt_dbk=32.0,          # ~3.7 m Ka station
    atm_zenith_db=1.5,    # gas + cloud + rain at 99 % for a temperate site, scaled 1/sin(elev)
    pol_point_db=0.8,
    tx_loss_db=0.5,       # SSPA-to-radiator, per element chain
    pe_w=0.1,             # per-element RF output
    d=0.5,                # lambda; grating-lobe free to 65.4 deg nadir
    q=1.2,                # embedded element scan exponent
    elev_min_deg=10.0,
)


def link_margin(n, elev, p=LINK):
    eta = pa.nadir_angle(elev, p["h_km"])
    rng = pa.slant_range_km(elev, p["h_km"])
    g_el = 4.0 * np.pi * p["d"] ** 2 * np.cos(eta) ** p["q"]
    eirp = db(n * n * p["pe_w"]) + db(n * n * g_el) - p["tx_loss_db"]
    losses = pa.fspl_db(rng, p["f_hz"]) + p["atm_zenith_db"] / np.sin(elev) + p["pol_point_db"]
    ebn0 = eirp - losses + p["gt_dbk"] - pa.BOLTZMANN_DBW - db(p["rb"])
    return ebn0 - p["ebn0_req_db"], eirp, eta, rng


def size_link():
    p = LINK
    print("4. Ka-band downlink sizing: 550 km, 26 GHz, 1.5 Gbit/s, G/T 32 dB/K, 0.1 W per element")
    elev = np.linspace(p["elev_min_deg"], 90.0, 801) * DEG
    eta_max = pa.nadir_angle(elev[0], p["h_km"])
    print(f"   max nadir scan {eta_max / DEG:.2f} deg, slant range {pa.slant_range_km(elev[0], p['h_km']):.1f} km "
          f"at {p['elev_min_deg']:.0f} deg elevation")
    print(f"   grating-lobe-free spacing to that scan: d <= {1 / (1 + np.sin(eta_max)):.4f} lambda (using 0.5)")
    print("     N   elements   min margin (dB)   at elev (deg)")
    chosen = None
    for n in range(6, 15):
        m = link_margin(n, elev)[0]
        i = int(np.argmin(m))
        print(f"   {n:3d}   {n * n:6d}      {m[i]:8.2f}          {elev[i] / DEG:6.1f}")
        if chosen is None and m[i] >= p["margin_db"]:
            chosen = n
    print(f"   smallest square array with >= {p['margin_db']:.0f} dB everywhere: {chosen} x {chosen} "
          f"({chosen * chosen} elements, {chosen * chosen * p['pe_w']:.1f} W RF, "
          f"{chosen * p['d'] * 299792458.0 / p['f_hz'] * 100:.1f} cm square)")
    print()
    print(f"   {chosen} x {chosen} margin over the pass:")
    print("     elev   nadir   range km   EIRP dBW   margin dB")
    for e in (10, 15, 20, 30, 45, 60, 90):
        m, eirp, eta, rng = link_margin(chosen, e * DEG)
        print(f"     {e:4d}   {eta / DEG:5.1f}   {rng:8.1f}   {eirp:8.2f}   {m:8.2f}")
    # cross-check the Hannan gain against the quadrature directivity of the actual array
    print()
    print("   Hannan cell gain vs. quadrature directivity x cos^(q-1) mismatch for the chosen array:")
    A = pa.SeparableArray(np.ones(chosen), np.ones(chosen), p["d"], p["d"], q=1.0)
    for e in (90, 30, 10):
        eta = pa.nadir_angle(e * DEG, p["h_km"])
        g_h = chosen**2 * 4 * np.pi * p["d"] ** 2 * np.cos(eta) ** p["q"]
        for phi in (0.0, 45.0):
            g_q = A.directivity(eta, phi * DEG) * np.cos(eta) ** (p["q"] - 1)
            print(f"     elev {e:2d} phi {phi:4.0f}:  Hannan {db(g_h):6.2f} dBi   quadrature {db(g_q):6.2f} dBi"
                  f"   diff {db(g_q / g_h):+5.2f} dB")
    return chosen


if __name__ == "__main__":
    taylor_trade()
    grating_lobes()
    scan_loss()
    size_link()
