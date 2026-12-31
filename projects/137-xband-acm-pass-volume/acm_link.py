# Astron Built this AP
# Project 137 | RF link budgets | X-band LEO downlink: DVB-S2 ACM vs fixed MODCOD pass volume
# Author: Aditya (aditya-astron)
# Date: 2026-12-31 IST
#
# Elevation-resolved link budget for an EESS X-band downlink (8025-8400 MHz)
# from a 600 km LEO spacecraft to a 3.7 m ground station, and the data
# volume a pass delivers with a fixed DVB-S2 MODCOD versus adaptive coding
# and modulation (ACM) that follows Es/N0 frame by frame.
#
# Geometry is a circular orbit over a non-rotating spherical Earth. A pass
# whose ground track misses the station by central angle beta has, at
# along-track angle a = n t from closest approach, central angle
#     cos g = cos(beta) cos(a)          (right spherical triangle)
# and the slant range / elevation follow from the plane triangle
# Earth centre - station - spacecraft.

import math

import numpy as np
from scipy.optimize import brentq

C = 299_792_458.0
K_BOLTZ_DB = -228.5991  # 10 log10(1.380649e-23)
MU_EARTH = 3.986004418e14
R_EARTH = 6_378_137.0
T0 = 290.0
T_CMB = 2.725


# --- DVB-S2 normal-frame MODCODs (EN 302 307-1, pilots off) ----------------
# K_bch is the BCH information length of a 64800-bit FECFRAME. The ideal
# Es/N0 is the quasi-error-free (PER 1e-7) AWGN threshold from Table 13.
_BITS = {"QPSK": 2, "8PSK": 3, "16APSK": 4, "32APSK": 5}
_KBCH = {"1/4": 16008, "1/3": 21408, "2/5": 25728, "1/2": 32208,
         "3/5": 38688, "2/3": 43040, "3/4": 48408, "4/5": 51648,
         "5/6": 53840, "8/9": 57472, "9/10": 58192}
_THRESH = [
    ("QPSK", "1/4", -2.35), ("QPSK", "1/3", -1.24), ("QPSK", "2/5", -0.30),
    ("QPSK", "1/2", 1.00), ("QPSK", "3/5", 2.23), ("QPSK", "2/3", 3.10),
    ("QPSK", "3/4", 4.03), ("QPSK", "4/5", 4.68), ("QPSK", "5/6", 5.18),
    ("QPSK", "8/9", 6.20), ("QPSK", "9/10", 6.42),
    ("8PSK", "3/5", 5.50), ("8PSK", "2/3", 6.62), ("8PSK", "3/4", 7.91),
    ("8PSK", "5/6", 9.35), ("8PSK", "8/9", 10.69), ("8PSK", "9/10", 10.98),
    ("16APSK", "2/3", 8.97), ("16APSK", "3/4", 10.21), ("16APSK", "4/5", 11.03),
    ("16APSK", "5/6", 11.61), ("16APSK", "8/9", 12.89), ("16APSK", "9/10", 13.13),
    ("32APSK", "3/4", 12.73), ("32APSK", "4/5", 13.64), ("32APSK", "5/6", 14.28),
    ("32APSK", "8/9", 15.69), ("32APSK", "9/10", 16.05),
]


def spectral_efficiency(mod, rate):
    """Information bits per transmitted symbol.

    A PLFRAME carries 64800/m data symbols plus a 90-symbol PLHEADER, and
    the first 80 bits of the BCH payload are the BBHEADER, so
        eta = (K_bch - 80) / (64800/m + 90).
    """
    m = _BITS[mod]
    return (_KBCH[rate] - 80) / (64800 / m + 90)


def modcod_table():
    """List of (name, eta, Es/N0 threshold dB), sorted by threshold."""
    rows = [(f"{mod} {rate}", spectral_efficiency(mod, rate), thr)
            for mod, rate, thr in _THRESH]
    return sorted(rows, key=lambda r: r[2])


def efficient_frontier(table):
    """MODCODs that no cheaper-threshold MODCOD beats on efficiency.

    ACM only ever selects these: e.g. 8PSK 5/6 (9.35 dB, 2.479 b/sym) is
    never used because 16APSK 2/3 delivers 2.637 b/sym at 8.97 dB.
    """
    out, best = [], -1.0
    for row in table:
        if row[1] > best:
            out.append(row)
            best = row[1]
    return out


# --- Geometry ---------------------------------------------------------------
def slant_range_from_elevation(el, r):
    """Range from station to a satellite at radius r seen at elevation el."""
    return math.sqrt(r * r - (R_EARTH * math.cos(el)) ** 2) - R_EARTH * math.sin(el)


def central_angle_from_elevation(el, r):
    """Earth central angle station-subsatellite point for elevation el."""
    return math.acos(R_EARTH * math.cos(el) / r) - el


def geometry_from_central_angle(g, r):
    """(slant range, elevation, off-nadir angle) for central angle g."""
    d = math.sqrt(R_EARTH ** 2 + r * r - 2 * R_EARTH * r * math.cos(g))
    el = math.asin((r * math.cos(g) - R_EARTH) / d)
    nadir = math.asin(R_EARTH * math.sin(g) / d)
    return d, el, nadir


# --- Antennas -----------------------------------------------------------------
def dish_gain_db(diameter, freq, efficiency):
    lam = C / freq
    return 10 * math.log10(efficiency * (math.pi * diameter / lam) ** 2)


class PatchAntenna:
    """cos^q pattern over the forward hemisphere, nothing behind.

    Directivity normalisation: (1/4pi) int_0^{pi/2} D0 cos^q t 2 pi sin t dt
    = D0 / (2 (q + 1)) = 1, so D0 = 2 (q + 1).
    """

    def __init__(self, q=1.5, loss_db=1.0):
        self.q = q
        self.d0 = 2 * (q + 1)
        self.loss_db = loss_db

    def gain_db(self, nadir):
        c = math.cos(nadir)
        if c <= 0:
            return -60.0
        return 10 * math.log10(self.d0 * c ** self.q) - self.loss_db


class IsofluxAntenna:
    """Shaped beam with gain proportional to range^2 out to the edge of
    coverage, so the flux at the ground is the same at every elevation.

    G(t) = K (d(t)/h)^2 for t <= t_edge and G_back outside. K follows from
    the same directivity integral as the patch, done numerically.
    """

    def __init__(self, r, el_edge, back_dbi=-10.0, loss_db=1.5, n=200):
        self.r = r
        self.h = r - R_EARTH
        self.t_edge = math.asin(R_EARTH * math.cos(el_edge) / r)
        self.g_back = 10 ** (back_dbi / 10)
        self.loss_db = loss_db
        # Gauss-Legendre on [0, t_edge] for int (d/h)^2 sin t dt
        x, w = np.polynomial.legendre.leggauss(n)
        t = 0.5 * self.t_edge * (x + 1)
        dh = np.array([self._range(ti) for ti in t]) / self.h
        main = 0.5 * self.t_edge * np.sum(w * dh ** 2 * np.sin(t))
        back = self.g_back * (1 + math.cos(self.t_edge))
        # 2 pi (K main + back) = 4 pi
        self.k = (2.0 - back) / main

    def _range(self, nadir):
        # Range to the Earth surface along a ray at off-nadir angle `nadir`.
        s = self.r * math.sin(nadir)
        return self.r * math.cos(nadir) - math.sqrt(R_EARTH ** 2 - s * s)

    def gain_db(self, nadir):
        if nadir <= self.t_edge:
            g = self.k * (self._range(nadir) / self.h) ** 2
        else:
            g = self.g_back
        return 10 * math.log10(g) - self.loss_db

    def directivity_integral(self, n=20000):
        """(1/4pi) int D dOmega by an independent midpoint rule, split at the
        beam edge where the pattern jumps; must come out as 1."""
        total = 0.0
        for lo, hi in ((0.0, self.t_edge), (self.t_edge, math.pi)):
            h = (hi - lo) / n
            t = lo + (np.arange(n) + 0.5) * h
            g = np.array([10 ** ((self.gain_db(ti) + self.loss_db) / 10) for ti in t])
            total += 0.5 * np.sum(g * np.sin(t)) * h
        return total


# --- Ground station noise -----------------------------------------------------
class GroundStation:
    """Clear-sky G/T versus elevation.

    Atmospheric loss A(el) = A_zenith / sin(el) (flat-layer cosecant law,
    fine above a 5 deg mask). Sky brightness by radiative transfer through
    a layer at mean temperature Tm:
        T_sky = Tm (1 - 1/L) + T_cmb / L,   L = 10^(A/10).
    Feed loss Lf at T0 ahead of the LNA, all referred to the LNA input:
        T_sys = (T_sky + T_spill) / Lf + T0 (1 - 1/Lf) + T_lna.
    """

    def __init__(self, diameter=3.7, freq=8.2e9, efficiency=0.60,
                 a_zenith_db=0.06, t_mean=275.0, t_spill=10.0,
                 feed_loss_db=0.2, t_lna=50.0, pol_loss_db=0.3,
                 point_loss_db=0.2):
        self.freq = freq
        self.gain_db = dish_gain_db(diameter, freq, efficiency)
        self.a_zenith_db = a_zenith_db
        self.t_mean = t_mean
        self.t_spill = t_spill
        self.lf = 10 ** (feed_loss_db / 10)
        self.t_lna = t_lna
        self.misc_loss_db = pol_loss_db + point_loss_db

    def atm_loss_db(self, el):
        return self.a_zenith_db / math.sin(el)

    def t_sky(self, el):
        L = 10 ** (self.atm_loss_db(el) / 10)
        return self.t_mean * (1 - 1 / L) + T_CMB / L

    def t_sys(self, el):
        return ((self.t_sky(el) + self.t_spill) / self.lf
                + T0 * (1 - 1 / self.lf) + self.t_lna)

    def g_over_t_db(self, el):
        return self.gain_db - 10 * math.log10(self.t_sys(el))


def fspl_db(d, freq):
    return 20 * math.log10(4 * math.pi * d * freq / C)


# --- Link and pass ------------------------------------------------------------
class Downlink:
    def __init__(self, altitude=600e3, p_tx_w=2.0, tx_loss_db=1.0,
                 antenna=None, station=None, symbol_rate=100e6,
                 el_mask_deg=5.0, impl_margin_db=1.0):
        self.r = R_EARTH + altitude
        self.n = math.sqrt(MU_EARTH / self.r ** 3)
        self.p_tx_dbw = 10 * math.log10(p_tx_w)
        self.tx_loss_db = tx_loss_db
        self.antenna = antenna or PatchAntenna()
        self.gs = station or GroundStation()
        self.rs = symbol_rate
        self.el_mask = math.radians(el_mask_deg)
        self.margin = impl_margin_db
        self.g_mask = central_angle_from_elevation(self.el_mask, self.r)
        self._scan = {}  # Es/N0 samples per pass, reused across thresholds

    def esn0_at_central_angle(self, g):
        d, el, nadir = geometry_from_central_angle(g, self.r)
        eirp = self.p_tx_dbw - self.tx_loss_db + self.antenna.gain_db(nadir)
        cn0 = (eirp - fspl_db(d, self.gs.freq) - self.gs.atm_loss_db(el)
               - self.gs.misc_loss_db + self.gs.g_over_t_db(el) - K_BOLTZ_DB)
        return cn0 - 10 * math.log10(self.rs)

    def esn0_at_elevation(self, el):
        return self.esn0_at_central_angle(central_angle_from_elevation(el, self.r))

    def pass_half_angle(self, beta):
        """Along-track half-angle of the visible arc, or 0 if never above mask."""
        if beta >= self.g_mask:
            return 0.0
        return math.acos(math.cos(self.g_mask) / math.cos(beta))

    def max_elevation(self, beta):
        return geometry_from_central_angle(beta, self.r)[1]

    def esn0_at_time(self, t, beta):
        g = math.acos(math.cos(beta) * math.cos(self.n * t))
        return self.esn0_at_central_angle(g)

    def time_above(self, x_db, beta, n_scan=400):
        """Total time in the pass with Es/N0 >= x_db.

        Scan the half-pass [0, T/2] to bracket every crossing, refine each
        with brentq, and double for symmetry about closest approach.
        """
        a_half = self.pass_half_angle(beta)
        if a_half == 0.0:
            return 0.0
        t_half = a_half / self.n
        key = (beta, n_scan)
        if key not in self._scan:
            ts = np.linspace(0.0, t_half, n_scan + 1)
            self._scan[key] = (ts, np.array([self.esn0_at_time(t, beta) for t in ts]))
        ts, s = self._scan[key]
        f = s - x_db
        total = 0.0
        start = 0.0 if f[0] >= 0 else None
        for i in range(n_scan):
            if (f[i] >= 0) != (f[i + 1] >= 0):
                tc = brentq(lambda t: self.esn0_at_time(t, beta) - x_db,
                            ts[i], ts[i + 1], xtol=1e-9, rtol=1e-14)
                if f[i] >= 0:
                    total += tc - start
                    start = None
                else:
                    start = tc
        if start is not None:
            total += t_half - start
        return 2.0 * total

    def fixed_volume(self, row, beta):
        """Bits delivered by one MODCOD held for the whole pass."""
        _, eta, thr = row
        return eta * self.rs * self.time_above(thr + self.margin, beta)

    def acm_volume(self, frontier, beta):
        """ACM volume as a layer-cake sum over the frontier:
        eta(t) = sum_k (eta_k - eta_{k-1}) [EsN0(t) >= thr_k + margin]."""
        v, prev = 0.0, 0.0
        for _, eta, thr in frontier:
            v += (eta - prev) * self.rs * self.time_above(thr + self.margin, beta)
            prev = eta
        return v

    def acm_volume_stepped(self, frontier, beta, dt):
        """Brute-force check: pick the best feasible MODCOD every dt."""
        a_half = self.pass_half_angle(beta)
        t_half = a_half / self.n
        n = int(math.ceil(2 * t_half / dt))
        ts = -t_half + (np.arange(n) + 0.5) * (2 * t_half / n)
        thr = np.array([row[2] for row in frontier]) + self.margin
        eta = np.array([row[1] for row in frontier])
        v = 0.0
        for t in ts:
            ok = np.nonzero(thr <= self.esn0_at_time(t, beta))[0]
            if ok.size:
                v += eta[ok[-1]]
        return v * self.rs * (2 * t_half / n)

    def shannon_volume(self, beta, n=4000):
        """Upper bound: log2(1 + Es/N0) after the same margin, midpoint rule."""
        a_half = self.pass_half_angle(beta)
        t_half = a_half / self.n
        ts = -t_half + (np.arange(n) + 0.5) * (2 * t_half / n)
        s = np.array([self.esn0_at_time(t, beta) for t in ts]) - self.margin
        return np.sum(np.log2(1 + 10 ** (s / 10))) * self.rs * (2 * t_half / n)
