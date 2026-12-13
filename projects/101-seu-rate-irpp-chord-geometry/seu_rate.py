# Astron Built this AP
# Project 101 | Radiation shielding and effects | Heavy-ion SEU rate: exact RPP chord geometry, IRPP and the Petersen figure of merit
# Author: Aditya (aditya-astron)
# Date: 2026-12-13 IST
"""
Heavy-ion single-event upset rate of a memory cell from its ground-test
Weibull curve, using the (integral) rectangular parallelepiped model.

Geometry. The sensitive volume is an a x b x c box (c = depth). Under an
isotropic environment the chords through a convex body are mu-random, and
their distribution follows from the set covariogram g(h) = vol(K n (K+h)).
For a box g is exact: g(h) = prod_i (a_i - |h_i|)_+. Writing
G(r) = int_{S^2} g(r w) dw, a line-by-line integration over the projected
area gives

    G(r) = pi S int_r^inf (s - r) f(s) ds          (S = surface area)
    Fbar(r) = P(chord > r) = -G'(r) / (pi S)

so the integral chord distribution needs only one derivative of a polynomial
integrated over the unit sphere. Checks: Fbar(0) = 1, int Fbar = 4V/S
(Cauchy), 4 int r^3 Fbar = <s^4> = 12 V^2 / (pi S), and Fbar = 0 beyond the
space diagonal.

Rate. An isotropic intensity n(L) dL (per cm^2 s sr) crosses a convex body at
pi S n(L) dL per second, along mu-random chords. A particle of LET L deposits
k L s on a chord s, so with the critical charge written as Q = k L0 c (L0 is
the normal-incidence threshold LET)

    R(L0) = pi S int n(L) Fbar(c L0 / L) dL.

IRPP: L0 is spread over the cells according to the Weibull fit
W(L) = 1 - exp(-((L - Lth)/w)^s), so R = int R(L0) dW(L0).

Petersen figure of merit. For a thin plate (c << a, b) Fbar = 1 for r < c and
(c/r)^2 for r > c, so S = 2 sigma and

    R = 2 pi sigma [ int_0^L0 (L/L0)^2 n dL + I(>L0) ]  ->  2 pi M2 sigma / L0^2

once L0 is above the iron knee (M2 = int L^2 n dL). That is the origin of
R = C sigma_sat / L_0.25^2 with C = 2 pi M2.
"""
import numpy as np

# Charge per unit length in silicon for unit LET: 1 MeV cm^2/mg * 2.321 g/cm^3
# = 0.2321 MeV/um; at 3.6 eV per pair that is 64 470 pairs/um = 0.01033 pC/um.
RHO_SI = 2.321          # g/cm^3
E_PAIR_SI = 3.6e-6      # MeV per electron-hole pair
Q_E_PC = 1.602176634e-7  # pC
K_PC_PER_UM = 1e3 * RHO_SI * 1e-4 / E_PAIR_SI * Q_E_PC   # pC/um per (MeV cm^2/mg)

UM2_TO_CM2 = 1e-8
SEC_PER_DAY = 86400.0


def _gl_cos(n):
    """Gauss-Legendre on [0,1] after t -> (1 - cos(pi t))/2.

    The map has zero slope at both ends, which turns the square-root endpoint
    behaviour of the chord integrands into something smooth.
    """
    x, w = np.polynomial.legendre.leggauss(n)
    t = 0.5 * (x + 1.0)
    u = 0.5 * (1.0 - np.cos(np.pi * t))
    du = 0.5 * np.pi * np.sin(np.pi * t) * 0.5 * w
    return u, du


class Box:
    """Rectangular parallelepiped sensitive volume, dimensions in um."""

    def __init__(self, a, b, c, nodes=48):
        self.a, self.b, self.c = float(a), float(b), float(c)
        self.V = a * b * c
        self.S = 2.0 * (a * b + b * c + a * c)
        self.diag = float(np.sqrt(a * a + b * b + c * c))
        self._u, self._du = _gl_cos(nodes)
        # Chord-distribution kinks: edges, face diagonals, space diagonal.
        self.kinks = np.array(sorted({a, b, c, np.hypot(a, b), np.hypot(a, c),
                                      np.hypot(b, c), self.diag}))

    def _neg_dG(self, r):
        """-G'(r) for an array of r > 0 (vectorised).

        Octant integral in (mu, phi) with w = (rho cos phi, rho sin phi, mu).
        Box constraints become phi > arccos(a/(r rho)), phi < arcsin(b/(r rho)),
        mu < c/r. The phi integral of the trig-polynomial integrand is done in
        closed form, the mu integral piecewise between the points where those
        limits change form.
        """
        a, b, c = self.a, self.b, self.c
        r = np.atleast_1d(np.asarray(r, float))[:, None]
        muc = np.minimum(1.0, c / r)

        def mu_of(x):
            q = x / r
            return np.where(q < 1.0, np.sqrt(np.clip(1.0 - q * q, 0, 1)), 0.0)

        pts = np.concatenate([np.zeros_like(r), mu_of(a), mu_of(b),
                              mu_of(np.hypot(a, b)), np.ones_like(r)], axis=1)
        pts = np.sort(np.minimum(pts, muc), axis=1)
        lo, hi = pts[:, :-1, None], pts[:, 1:, None]
        mu = lo + (hi - lo) * self._u
        wq = (hi - lo) * self._du
        rr = r[:, :, None]
        rho = np.sqrt(np.clip(1.0 - mu * mu, 0.0, 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            ca = np.where(rho > 0, a / (rr * rho), np.inf)
            cb = np.where(rho > 0, b / (rr * rho), np.inf)
        p1 = np.arccos(np.minimum(1.0, ca))
        p2 = np.arcsin(np.minimum(1.0, cb))
        p2 = np.maximum(p2, p1)
        k = c - rr * mu
        # h = A cos + B sin + D cos sin + E
        A = b * rho * (k - rr * mu)
        B = a * rho * (k - rr * mu)
        D = rr * rho * rho * (rr * mu - 2.0 * k)
        E = mu * a * b
        s1, s2, c1, c2 = np.sin(p1), np.sin(p2), np.cos(p1), np.cos(p2)
        inner = (A * (s2 - s1) + B * (c1 - c2)
                 + 0.5 * D * (s2 * s2 - s1 * s1) + E * (p2 - p1))
        return 8.0 * np.sum(inner * wq, axis=(1, 2))

    def fbar(self, r):
        """Integral chord distribution P(s > r) for mu-random chords."""
        r = np.atleast_1d(np.asarray(r, float))
        out = np.ones_like(r)
        pos = r > 0
        out[pos] = self._neg_dG(r[pos]) / (np.pi * self.S)
        out[r >= self.diag] = 0.0
        return out

    def chord_moment(self, p, nodes=40):
        """<s^p> = p int r^(p-1) Fbar(r) dr, piecewise between kinks."""
        edges = np.concatenate([[0.0], self.kinks])
        u, du = _gl_cos(nodes)
        tot = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi <= lo:
                continue
            r = lo + (hi - lo) * u
            tot += np.sum(p * r ** (p - 1) * self.fbar(r) * (hi - lo) * du)
        return tot

    def sample_chords(self, n, rng):
        """Monte Carlo mu-random chords: uniform point on the surface,
        cosine-weighted inward direction, ray traced to the exit face."""
        a, b, c = self.a, self.b, self.c
        dims = np.array([a, b, c])
        areas = np.array([b * c, a * c, a * b])
        ax = rng.choice(3, size=n, p=areas / areas.sum())
        side = rng.integers(0, 2, size=n)
        pos = rng.random((n, 3)) * dims
        pos[np.arange(n), ax] = side * dims[ax]
        # cosine-weighted direction about the inward normal
        u1, u2 = rng.random(n), rng.random(n)
        ct, st, ph = np.sqrt(u1), np.sqrt(1 - u1), 2 * np.pi * u2
        loc = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=1)
        d = np.empty_like(loc)
        for k in range(3):
            m = ax == k
            i, j = [q for q in range(3) if q != k]
            d[m, k] = loc[m, 2] * np.where(side[m] == 0, 1.0, -1.0)
            d[m, i] = loc[m, 0]
            d[m, j] = loc[m, 1]
        with np.errstate(divide="ignore"):
            t_hi = np.where(d > 0, (dims - pos) / d, np.where(d < 0, -pos / d, np.inf))
        return t_hi.min(axis=1)


class Sphere:
    """Reference body with a closed-form chord law: Fbar = 1 - r^2/(4R^2)."""

    def __init__(self, R):
        self.R = R
        self.S = 4 * np.pi * R * R
        self.V = 4 / 3 * np.pi * R ** 3

    def fbar(self, r):
        r = np.asarray(r, float)
        return np.clip(1.0 - r * r / (4 * self.R ** 2), 0.0, 1.0)


class LETSpectrum:
    """Isotropic integral LET spectrum I(>L), per cm^2 s sr, L in MeV cm^2/mg.

    Two power laws joined at the iron knee and a hard stop at Lmax:
        I(>L) = A L^-g1                 Lmin <= L <= Lk
              = A Lk^-g1 (L/Lk)^-g2     Lk < L <= Lmax
    A is set so the thin-plate constant 2 pi M2 equals C_ref (per day).
    """

    def __init__(self, g1=1.8, g2=10.0, Lk=28.0, Lmin=0.1, Lmax=100.0, C_ref=200.0):
        self.g1, self.g2, self.Lk, self.Lmin, self.Lmax = g1, g2, Lk, Lmin, Lmax
        self.A = 1.0
        self.A = C_ref / (2 * np.pi * self.moment(2) * SEC_PER_DAY)

    def I(self, L):
        L = np.asarray(L, float)
        lo = self.A * np.power(np.maximum(L, self.Lmin), -self.g1)
        hi = self.A * self.Lk ** -self.g1 * np.power(L / self.Lk, -self.g2)
        out = np.where(L <= self.Lk, lo, hi) - self.I_top()
        return np.where(L >= self.Lmax, 0.0, out)

    def I_top(self):
        return self.A * self.Lk ** -self.g1 * (self.Lmax / self.Lk) ** -self.g2

    def n(self, L):
        """Differential intensity -dI/dL."""
        L = np.asarray(L, float)
        lo = self.A * self.g1 * L ** (-self.g1 - 1)
        hi = self.A * self.Lk ** -self.g1 * self.g2 / self.Lk * (L / self.Lk) ** (-self.g2 - 1)
        out = np.where(L <= self.Lk, lo, hi)
        return np.where((L < self.Lmin) | (L > self.Lmax), 0.0, out)

    def moment(self, p, Lc=None):
        """int_Lmin^min(Lc,Lmax) L^p n(L) dL in closed form."""
        top = self.Lmax if Lc is None else min(Lc, self.Lmax)

        def seg(c, e, l0, l1):       # int c L^e dL
            if l1 <= l0:
                return 0.0
            if abs(e + 1) < 1e-12:
                return c * np.log(l1 / l0)
            return c * (l1 ** (e + 1) - l0 ** (e + 1)) / (e + 1)

        m = seg(self.A * self.g1, p - self.g1 - 1, self.Lmin, min(top, self.Lk))
        chi = self.A * self.Lk ** -self.g1 * self.g2 * self.Lk ** self.g2
        m += seg(chi, p - self.g2 - 1, self.Lk, top)
        return m

    def petersen_C(self):
        return 2 * np.pi * self.moment(2) * SEC_PER_DAY


def rpp_rate(body, spec, L0, depth, nodes=32):
    """Upsets per second per cell for a single threshold L0 (normal incidence).

    body.S in um^2; depth (um) sets the critical charge Q = k L0 depth.
    The LET integral is split at the knee and wherever depth*L0/L crosses a
    chord kink, and integrated in log L.
    """
    Lc_path = depth * L0          # LET x path needed (MeV cm^2/mg um)
    brk = [spec.Lmin, spec.Lk, spec.Lmax]
    kinks = getattr(body, "kinks", np.array([2 * getattr(body, "R", 0.0)]))
    brk += [Lc_path / x for x in kinks]
    brk = np.unique(np.clip(brk, spec.Lmin, spec.Lmax))
    u, du = _gl_cos(nodes)
    tot = 0.0
    for lo, hi in zip(brk[:-1], brk[1:]):
        if hi <= lo * (1 + 1e-14):
            continue
        x = np.log(lo) + (np.log(hi) - np.log(lo)) * u
        L = np.exp(x)
        w = (np.log(hi) - np.log(lo)) * du * L
        tot += np.sum(spec.n(L) * body.fbar(Lc_path / L) * w)
    return np.pi * body.S * UM2_TO_CM2 * tot


class Weibull:
    """sigma(L) = sat (1 - exp(-((L - Lth)/w)^s)), sat in cm^2."""

    def __init__(self, Lth, w, s, sat):
        self.Lth, self.w, self.s, self.sat = Lth, w, s, sat

    def sigma(self, L):
        x = np.maximum(np.asarray(L, float) - self.Lth, 0) / self.w
        return self.sat * (1 - np.exp(-x ** self.s))

    def L_at(self, frac):
        return self.Lth + self.w * (-np.log(1 - frac)) ** (1 / self.s)

    @property
    def L25(self):
        return self.L_at(0.25)


def irpp_rate(wb, spec, depth, nodes_u=64, aspect=1.0, nodes=32):
    """Integral RPP: cells share one box (lateral area = sigma_sat, depth
    given) but their thresholds follow the Weibull. Returns upsets/s/bit.

    The integral runs over u = W(L0) in (0, 1); the cosine map clusters nodes
    at both ends, where L0(u) has its singular derivatives.
    """
    side = np.sqrt(wb.sat / UM2_TO_CM2)
    body = Box(side * np.sqrt(aspect), side / np.sqrt(aspect), depth)
    u, du = _gl_cos(nodes_u)
    L0 = wb.Lth + wb.w * (-np.log1p(-u)) ** (1 / wb.s)
    vals = np.array([rpp_rate(body, spec, l0, depth, nodes) for l0 in L0])
    return float(np.sum(vals * du))


def fom_rate(wb, C_per_day):
    """Petersen figure of merit, upsets/s/bit."""
    return C_per_day * wb.sat / wb.L25 ** 2 / SEC_PER_DAY


def mc_rate(body, spec, L0, depth, n, rng):
    """Monte Carlo of the same rate: draw LET from n(L), a mu-random chord,
    upset if L s >= L0 depth. Only LETs that can reach the threshold on
    the longest chord are drawn, which keeps high thresholds resolvable."""
    Lfloor = max(spec.Lmin, L0 * depth / body.diag)
    Itot = float(spec.I(Lfloor))
    q = rng.random(n) * Itot
    Lgrid = np.geomspace(Lfloor, spec.Lmax * (1 - 1e-12), 20001)
    Ig = spec.I(Lgrid)
    L = np.interp(q, Ig[::-1], Lgrid[::-1])
    s = body.sample_chords(n, rng)
    hit = L * s >= L0 * depth
    p = hit.mean()
    se = np.sqrt(p * (1 - p) / n)
    scale = np.pi * body.S * UM2_TO_CM2 * Itot
    return scale * p, scale * se


def plate_rate(sigma_cm2, spec, L0):
    """Thin-plate limit with a step threshold, upsets/s:
    R = 2 pi sigma [ int_0^L0 (L/L0)^2 n dL + I(>L0) ]."""
    return 2 * np.pi * sigma_cm2 * (spec.moment(2, L0) / L0 ** 2 + spec.I(L0))
