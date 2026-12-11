// Astron Built this AP
// Project 095 | Numerical Methods | Eclipse event location with a Dormand-Prince 5(4) integrator and dense output
// Author: Aditya (aditya-astron)
// Date: 2026-12-11 IST
//
// Dormand-Prince 5(4) with Hairer's 4th-order continuous extension, an event
// locator that brackets sign changes on the dense interpolant and refines
// them with Brent's method, and conical/cylindrical Earth shadow functions.
//
// Units: km, s, km^3/s^2 throughout.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

namespace ecl {

using State = std::array<double, 6>;
using Rhs = std::function<State(double, const State&)>;
using EventFn = std::function<double(double, const State&)>;

constexpr double kPi = 3.14159265358979323846;
constexpr double kMuEarth = 398600.4418;       // km^3/s^2
constexpr double kReEarth = 6378.137;          // km, equatorial
constexpr double kJ2 = 1.08262668e-3;
constexpr double kRSun = 695700.0;             // km, IAU nominal
constexpr double kAU = 149597870.7;            // km

inline State axpy(const State& y, double a, const State& x) {
    State r;
    for (int i = 0; i < 6; ++i) r[i] = y[i] + a * x[i];
    return r;
}

// ---------------------------------------------------------------- Brent root
// Classic Brent (inverse quadratic / secant / bisection). f(a), f(b) must
// bracket a root. Converges to |b - a| <= 2*eps*|b| + tol.
inline double brent(const std::function<double(double)>& f, double a, double b,
                    double fa, double fb, double tol, int* iters = nullptr) {
    if (fa * fb > 0.0) throw std::runtime_error("brent: root not bracketed");
    double c = a, fc = fa, d = b - a, e = d;
    int it = 0;
    for (; it < 200; ++it) {
        if (fb * fc > 0.0) { c = a; fc = fa; d = e = b - a; }
        if (std::fabs(fc) < std::fabs(fb)) {
            a = b; b = c; c = a;
            fa = fb; fb = fc; fc = fa;
        }
        const double tol1 = 2.0 * 2.22e-16 * std::fabs(b) + 0.5 * tol;
        const double xm = 0.5 * (c - b);
        if (std::fabs(xm) <= tol1 || fb == 0.0) break;
        if (std::fabs(e) >= tol1 && std::fabs(fa) > std::fabs(fb)) {
            double p, q, r;
            const double s = fb / fa;
            if (a == c) {                       // secant
                p = 2.0 * xm * s;
                q = 1.0 - s;
            } else {                            // inverse quadratic
                q = fa / fc;
                r = fb / fc;
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0));
                q = (q - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0.0) q = -q;
            p = std::fabs(p);
            if (2.0 * p < std::fmin(3.0 * xm * q - std::fabs(tol1 * q),
                                    std::fabs(e * q))) {
                e = d; d = p / q;
            } else {
                d = xm; e = d;
            }
        } else {
            d = xm; e = d;
        }
        a = b; fa = fb;
        b += (std::fabs(d) > tol1) ? d : (xm > 0 ? tol1 : -tol1);
        fb = f(b);
    }
    if (iters) *iters = it;
    return b;
}

// ------------------------------------------------------- Dormand-Prince 5(4)
// Butcher tableau, Dormand & Prince (1980); dense output coefficients from
// Hairer, Norsett & Wanner, Solving ODEs I, routine DOPRI5 (CONTD5).
namespace dp {
constexpr double c2 = 1.0 / 5, c3 = 3.0 / 10, c4 = 4.0 / 5, c5 = 8.0 / 9;
constexpr double a21 = 1.0 / 5;
constexpr double a31 = 3.0 / 40, a32 = 9.0 / 40;
constexpr double a41 = 44.0 / 45, a42 = -56.0 / 15, a43 = 32.0 / 9;
constexpr double a51 = 19372.0 / 6561, a52 = -25360.0 / 2187,
                 a53 = 64448.0 / 6561, a54 = -212.0 / 729;
constexpr double a61 = 9017.0 / 3168, a62 = -355.0 / 33, a63 = 46732.0 / 5247,
                 a64 = 49.0 / 176, a65 = -5103.0 / 18656;
constexpr double b1 = 35.0 / 384, b3 = 500.0 / 1113, b4 = 125.0 / 192,
                 b5 = -2187.0 / 6784, b6 = 11.0 / 84;
// e = b(5th) - bhat(4th); the 7th stage is f(t+h, y1) (FSAL).
constexpr double e1 = 71.0 / 57600, e3 = -71.0 / 16695, e4 = 71.0 / 1920,
                 e5 = -17253.0 / 339200, e6 = 22.0 / 525, e7 = -1.0 / 40;
constexpr double d1 = -12715105075.0 / 11282082432.0,
                 d3 = 87487479700.0 / 32700410799.0,
                 d4 = -10690763975.0 / 1880347072.0,
                 d5 = 701980252875.0 / 199316789632.0,
                 d6 = -1453857185.0 / 822651844.0,
                 d7 = 69997945.0 / 29380423.0;
}  // namespace dp

// Continuous extension over one accepted step [t0, t0 + h]:
//   y(t0 + th*h) = r1 + th (r2 + (1-th) (r3 + th (r4 + (1-th) r5)))
// Exact at th = 0 and th = 1, local error O(h^5).
struct DenseStep {
    double t0 = 0, h = 0;
    State r1{}, r2{}, r3{}, r4{}, r5{};
    State operator()(double t) const {
        const double th = (t - t0) / h, th1 = 1.0 - th;
        State y;
        for (int i = 0; i < 6; ++i)
            y[i] = r1[i] + th * (r2[i] + th1 * (r3[i] + th * (r4[i] + th1 * r5[i])));
        return y;
    }
};

struct StepResult {
    State y1, k7;    // new state and f(t+h, y1) (first stage of next step)
    double err;      // scaled RMS error estimate (accept if <= 1)
    DenseStep dense;
};

inline StepResult dopri_step(const Rhs& f, double t, const State& y,
                             const State& k1, double h, double rtol,
                             double atol) {
    using namespace dp;
    State k2, k3, k4, k5, k6, tmp;
    for (int i = 0; i < 6; ++i) tmp[i] = y[i] + h * a21 * k1[i];
    k2 = f(t + c2 * h, tmp);
    for (int i = 0; i < 6; ++i) tmp[i] = y[i] + h * (a31 * k1[i] + a32 * k2[i]);
    k3 = f(t + c3 * h, tmp);
    for (int i = 0; i < 6; ++i)
        tmp[i] = y[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
    k4 = f(t + c4 * h, tmp);
    for (int i = 0; i < 6; ++i)
        tmp[i] = y[i] + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]);
    k5 = f(t + c5 * h, tmp);
    for (int i = 0; i < 6; ++i)
        tmp[i] = y[i] + h * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] +
                             a64 * k4[i] + a65 * k5[i]);
    k6 = f(t + h, tmp);
    StepResult r;
    for (int i = 0; i < 6; ++i)
        r.y1[i] = y[i] + h * (b1 * k1[i] + b3 * k3[i] + b4 * k4[i] +
                              b5 * k5[i] + b6 * k6[i]);
    r.k7 = f(t + h, r.y1);

    double s = 0.0;
    for (int i = 0; i < 6; ++i) {
        const double ei = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] +
                               e5 * k5[i] + e6 * k6[i] + e7 * r.k7[i]);
        const double sc = atol + rtol * std::fmax(std::fabs(y[i]), std::fabs(r.y1[i]));
        s += (ei / sc) * (ei / sc);
    }
    r.err = std::sqrt(s / 6.0);

    DenseStep& d = r.dense;
    d.t0 = t;
    d.h = h;
    for (int i = 0; i < 6; ++i) {
        d.r1[i] = y[i];
        d.r2[i] = r.y1[i] - y[i];
        d.r3[i] = h * k1[i] - d.r2[i];
        d.r4[i] = d.r2[i] - h * r.k7[i] - d.r3[i];
        d.r5[i] = h * (d1 * k1[i] + d3 * k3[i] + d4 * k4[i] + d5 * k5[i] +
                       d6 * k6[i] + d7 * r.k7[i]);
    }
    return r;
}

// ------------------------------------------------------------ event driver
struct Event {
    int id;          // index into the event function list
    double t;        // located time
    int dir;         // +1 rising (g goes - to +), -1 falling
};

struct Options {
    double rtol = 1e-10, atol = 1e-9;
    double h0 = 10.0, hmax = 1e30;
    int samples = 4;          // dense-output probes per step for bracketing
    double event_tol = 1e-9;  // s, Brent tolerance on event time
    double fixed_h = 0.0;     // > 0: fixed step, no error control
};

struct Stats {
    long steps = 0, rejected = 0, fevals = 0, gevals = 0;
};

// Integrate y' = f from t0 to tf, locating zero crossings of every event
// function. Each accepted step is probed at `samples` equally spaced dense
// points; every sign change between neighbouring probes is refined by Brent
// on the interpolant (no extra RHS calls). With samples = 1 only the step
// end points are compared, which is what a plain "check g at each step"
// locator does.
inline State integrate(const Rhs& f, double t0, const State& y0, double tf,
                       const std::vector<EventFn>& gs, const Options& o,
                       std::vector<Event>* events, Stats* st = nullptr) {
    Stats local;
    Stats& S = st ? *st : local;
    const Rhs fc = [&](double t, const State& y) { ++S.fevals; return f(t, y); };
    double t = t0;
    State y = y0, k1 = fc(t, y);
    double h = o.fixed_h > 0 ? o.fixed_h : o.h0;
    std::vector<double> gprev(gs.size());
    for (size_t j = 0; j < gs.size(); ++j) { gprev[j] = gs[j](t, y); ++S.gevals; }

    while (t < tf) {
        h = std::fmin(h, o.hmax);
        // land exactly on tf rather than leaving a round-off sliver
        if (t + h > tf || tf - (t + h) < 1e-12 * std::fabs(tf)) h = tf - t;
        StepResult r = dopri_step(fc, t, y, k1, h, o.rtol, o.atol);
        if (o.fixed_h <= 0 && r.err > 1.0) {
            ++S.rejected;
            h *= std::fmax(0.2, 0.9 * std::pow(r.err, -0.2));
            continue;
        }
        ++S.steps;
        if (events && !gs.empty()) {
            const int m = std::max(1, o.samples);
            for (size_t j = 0; j < gs.size(); ++j) {
                double ta = t, ga = gprev[j];
                for (int k = 1; k <= m; ++k) {
                    const double tb = (k == m) ? t + h : t + h * k / m;
                    const State yb = (k == m) ? r.y1 : r.dense(tb);
                    const double gb = gs[j](tb, yb);
                    ++S.gevals;
                    if ((ga < 0.0 && gb >= 0.0) || (ga > 0.0 && gb <= 0.0)) {
                        auto gfun = [&](double tt) {
                            ++S.gevals;
                            return gs[j](tt, r.dense(tt));
                        };
                        const double te = brent(gfun, ta, tb, ga, gb, o.event_tol);
                        events->push_back({int(j), te, ga < 0.0 ? +1 : -1});
                    }
                    ta = tb;
                    ga = gb;
                }
                gprev[j] = ga;
            }
        }
        t += h;
        y = r.y1;
        k1 = r.k7;
        if (o.fixed_h <= 0) {
            const double fac = r.err > 0 ? 0.9 * std::pow(r.err, -0.2) : 10.0;
            h *= std::fmin(10.0, std::fmax(0.2, fac));
        }
    }
    if (events)
        std::sort(events->begin(), events->end(),
                  [](const Event& a, const Event& b) { return a.t < b.t; });
    return y;
}

// ------------------------------------------------------------------ dynamics
inline State two_body(double, const State& y) {
    const double r2 = y[0] * y[0] + y[1] * y[1] + y[2] * y[2];
    const double r3 = r2 * std::sqrt(r2);
    return {y[3], y[4], y[5], -kMuEarth * y[0] / r3, -kMuEarth * y[1] / r3,
            -kMuEarth * y[2] / r3};
}

inline State two_body_j2(double t, const State& y) {
    State d = two_body(t, y);
    const double r2 = y[0] * y[0] + y[1] * y[1] + y[2] * y[2];
    const double r = std::sqrt(r2);
    const double z2 = y[2] * y[2] / r2;
    const double k = 1.5 * kJ2 * kMuEarth * kReEarth * kReEarth / (r2 * r2 * r);
    d[3] += k * y[0] * (5.0 * z2 - 1.0);
    d[4] += k * y[1] * (5.0 * z2 - 1.0);
    d[5] += k * y[2] * (5.0 * z2 - 3.0);
    return d;
}

// ------------------------------------------------------------- shadow models
struct Vec3 { double x, y, z; };
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
inline Vec3 sub(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 pos(const State& y) { return {y[0], y[1], y[2]}; }

// Cylindrical shadow: g = perpendicular distance from the Sun line minus R
// on the night side, |r| - R on the day side. Continuous because the two
// agree where r.s = 0. g < 0 means in shadow.
inline double g_cylinder(const Vec3& r, const Vec3& sun_hat) {
    const double rs = dot(r, sun_hat);
    const double rr = dot(r, r);
    if (rs >= 0.0) return std::sqrt(rr) - kReEarth;
    return std::sqrt(std::fmax(rr - rs * rs, 0.0)) - kReEarth;
}

// Conical shadow from apparent angles seen at the spacecraft:
//   theta   = angle between Earth centre and Sun centre
//   a_e     = asin(Re/|r|),  a_s = asin(Rs/|r_sun - r|)
// penumbra when theta < a_e + a_s, umbra when theta < a_e - a_s.
// Angles in radians; theta via atan2 so it stays accurate near 0 and pi.
struct ConeAngles { double theta, ae, as; };
inline ConeAngles cone_angles(const Vec3& r, const Vec3& r_sun) {
    const Vec3 d = sub(r_sun, r);
    const Vec3 m = {-r.x, -r.y, -r.z};
    const double theta = std::atan2(norm(cross(m, d)), dot(m, d));
    return {theta, std::asin(kReEarth / norm(r)), std::asin(kRSun / norm(d))};
}
inline double g_penumbra(const Vec3& r, const Vec3& r_sun) {
    const ConeAngles c = cone_angles(r, r_sun);
    return c.theta - (c.ae + c.as);
}
inline double g_umbra(const Vec3& r, const Vec3& r_sun) {
    const ConeAngles c = cone_angles(r, r_sun);
    return c.theta - (c.ae - c.as);
}

// Fraction of the solar disc visible (1 sunlit, 0 umbra): area of the Sun's
// disc not covered by Earth's disc, both treated as flat discs of angular
// radii as and ae at separation theta.
inline double sun_fraction(const Vec3& r, const Vec3& r_sun) {
    const ConeAngles c = cone_angles(r, r_sun);
    const double a = c.as, b = c.ae, x = c.theta;
    if (x >= a + b) return 1.0;
    if (x <= b - a) return 0.0;               // umbra (b > a here)
    if (x <= a - b) return 1.0 - (b * b) / (a * a);  // annular (not in LEO)
    const double ca = (x * x + a * a - b * b) / (2 * x * a);
    const double cb = (x * x + b * b - a * a) / (2 * x * b);
    const double overlap = a * a * std::acos(ca) + b * b * std::acos(cb) -
                           0.5 * std::sqrt((-x + a + b) * (x + a - b) *
                                           (x - a + b) * (x + a + b));
    return 1.0 - overlap / (kPi * a * a);
}

// ------------------------------------------------------------ Sun ephemeris
// Low-precision geocentric Sun, Astronomical Almanac (about 0.01 deg in
// longitude, 1900-2100), mean equator and equinox of date, km.
inline Vec3 sun_position(double jd_utc) {
    const double n = jd_utc - 2451545.0;
    const double deg = kPi / 180.0;
    const double L = (280.460 + 0.9856474 * n) * deg;
    const double g = (357.528 + 0.9856003 * n) * deg;
    const double lam = L + (1.915 * std::sin(g) + 0.020 * std::sin(2 * g)) * deg;
    const double eps = (23.439 - 0.0000004 * n) * deg;
    const double R = (1.00014 - 0.01671 * std::cos(g) - 0.00014 * std::cos(2 * g)) * kAU;
    return {R * std::cos(lam), R * std::cos(eps) * std::sin(lam),
            R * std::sin(eps) * std::sin(lam)};
}

// Julian date from a Gregorian calendar UTC date (Fliegel-Van Flandern style).
inline double julian_date(int Y, int M, int D, double hours) {
    const int a = (14 - M) / 12, y = Y + 4800 - a, m = M + 12 * a - 3;
    const long jdn = D + (153 * m + 2) / 5 + 365L * y + y / 4 - y / 100 + y / 400 - 32045;
    return double(jdn) - 0.5 + hours / 24.0;
}

// -------------------------------------------------------------- orbit setup
// Keplerian elements to inertial state (angles in rad).
inline State kepler_to_state(double a, double e, double i, double raan,
                             double argp, double nu) {
    const double p = a * (1 - e * e);
    const double r = p / (1 + e * std::cos(nu));
    const double xp = r * std::cos(nu), yp = r * std::sin(nu);
    const double vx = -std::sqrt(kMuEarth / p) * std::sin(nu);
    const double vy = std::sqrt(kMuEarth / p) * (e + std::cos(nu));
    const double cO = std::cos(raan), sO = std::sin(raan), cw = std::cos(argp),
                 sw = std::sin(argp), ci = std::cos(i), si = std::sin(i);
    const double P[3] = {cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si};
    const double Q[3] = {-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si};
    return {xp * P[0] + yp * Q[0], xp * P[1] + yp * Q[1], xp * P[2] + yp * Q[2],
            vx * P[0] + vy * Q[0], vx * P[1] + vy * Q[1], vx * P[2] + vy * Q[2]};
}

// Exact two-body state for an elliptic orbit at time t (Kepler's equation by
// Newton), used as the truth for order checks.
inline State kepler_exact(double a, double e, double i, double raan,
                          double argp, double M0, double t) {
    const double n = std::sqrt(kMuEarth / (a * a * a));
    const double M = M0 + n * t;
    double E = M;
    for (int k = 0; k < 50; ++k) {
        const double dE = (E - e * std::sin(E) - M) / (1 - e * std::cos(E));
        E -= dE;
        if (std::fabs(dE) < 1e-15) break;
    }
    const double nu = 2.0 * std::atan2(std::sqrt(1 + e) * std::sin(E / 2),
                                       std::sqrt(1 - e) * std::cos(E / 2));
    return kepler_to_state(a, e, i, raan, argp, nu);
}

}  // namespace ecl
