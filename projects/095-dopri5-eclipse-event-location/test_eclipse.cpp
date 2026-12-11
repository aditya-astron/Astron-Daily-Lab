// Astron Built this AP
// Project 095 | Numerical Methods | Eclipse event location with a Dormand-Prince 5(4) integrator and dense output
// Author: Aditya (aditya-astron)
// Date: 2026-12-11 IST
//
// Verification of the integrator, the dense output, the event locator and
// the shadow geometry against closed forms and independent references.
#include <cstdio>

#include "eclipse.hpp"

using namespace ecl;

static int failures = 0;
static void check(bool ok, const char* name, double value, double limit) {
    std::printf("[%s] %-62s %.3e (limit %.1e)\n", ok ? "PASS" : "FAIL", name,
                value, limit);
    if (!ok) ++failures;
}

static double pos_err(const State& a, const State& b) {
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                     (a[2] - b[2]) * (a[2] - b[2]));
}

// Circular equatorial orbit of radius r, phase 0 on +x at t = 0, with the
// Sun at angle beta above the orbit plane: the textbook beta-angle setup.
struct Circ {
    double r, n;
    State at(double t) const {
        const double v = std::sqrt(kMuEarth / r), u = n * t;
        return {r * std::cos(u), r * std::sin(u), 0, -v * std::sin(u), v * std::cos(u), 0};
    }
};
static Circ circ(double alt) {
    const double r = kReEarth + alt;
    return {r, std::sqrt(kMuEarth / (r * r * r))};
}

int main() {
    const double deg = kPi / 180.0;

    // 1. Tableau consistency: row sums equal c_i, weights sum to 1, the
    //    embedded difference sums to 0, and the dense extension reproduces
    //    the 5th-order solution at theta = 1 (checked numerically in 3).
    {
        using namespace dp;
        const double rows[] = {a21 - c2, a31 + a32 - c3, a41 + a42 + a43 - c4,
                               a51 + a52 + a53 + a54 - c5,
                               a61 + a62 + a63 + a64 + a65 - 1.0,
                               b1 + b3 + b4 + b5 + b6 - 1.0,
                               e1 + e3 + e4 + e5 + e6 + e7,
                               d1 + d3 + d4 + d5 + d6 + d7};
        double worst = 0;
        for (double v : rows) worst = std::fmax(worst, std::fabs(v));
        check(worst < 1e-14, "Butcher row sums, sum b = 1, sum e = sum d = 0", worst, 1e-14);
    }

    // 2. Global order on an e = 0.3 orbit: one period at fixed step h = T/N.
    const double a = 9000.0, e = 0.3, inc = 40 * deg, raan = 30 * deg, argp = 60 * deg;
    const double T = 2 * kPi * std::sqrt(a * a * a / kMuEarth);
    {
        const State y0 = kepler_exact(a, e, inc, raan, argp, 0.0, 0.0);
        const State yT = kepler_exact(a, e, inc, raan, argp, 0.0, T);
        double err[3];
        const int Ns[3] = {200, 400, 800};
        for (int k = 0; k < 3; ++k) {
            Options o;
            o.fixed_h = T / Ns[k];
            err[k] = pos_err(integrate(two_body, 0, y0, T, {}, o, nullptr), yT);
            std::printf("       N = %4d  h = %7.3f s  |dr| = %.3e km\n", Ns[k], T / Ns[k], err[k]);
        }
        const double p1 = std::log2(err[0] / err[1]), p2 = std::log2(err[1] / err[2]);
        check(std::fabs(p1 - 5) < 0.3 && std::fabs(p2 - 5) < 0.3,
              "fixed-step global order (log2 error ratios, expect 5)",
              std::fmax(std::fabs(p1 - 5), std::fabs(p2 - 5)), 0.3);
    }

    // 3. Dense output: one step from an exact state near perigee, worst error
    //    over interior points. Local error of the continuous extension is
    //    O(h^5), so halving h should cut it by ~32. End point must equal y1.
    {
        const State y0 = kepler_exact(a, e, inc, raan, argp, 0.0, 0.0);
        double worst[3], endgap = 0;
        const double hs[3] = {120.0, 60.0, 30.0};
        for (int k = 0; k < 3; ++k) {
            StepResult r = dopri_step(two_body, 0.0, y0, two_body(0, y0), hs[k], 1, 1);
            worst[k] = 0;
            for (int j = 1; j < 50; ++j) {
                const double t = hs[k] * j / 50.0;
                worst[k] = std::fmax(worst[k], pos_err(r.dense(t),
                                     kepler_exact(a, e, inc, raan, argp, 0.0, t)));
            }
            endgap = std::fmax(endgap, pos_err(r.dense(hs[k]), r.y1));
            std::printf("       h = %5.1f s  max interior |dr| = %.3e km\n", hs[k], worst[k]);
        }
        const double p1 = std::log2(worst[0] / worst[1]), p2 = std::log2(worst[1] / worst[2]);
        check(std::fabs(p1 - 5) < 0.4 && std::fabs(p2 - 5) < 0.4,
              "dense output local order (expect 5)",
              std::fmax(std::fabs(p1 - 5), std::fabs(p2 - 5)), 0.4);
        check(endgap < 1e-12, "dense output at theta = 1 equals y1 (km)", endgap, 1e-12);
    }

    // 4. Adaptive accuracy: 10 periods at rtol 1e-12 against exact Kepler.
    {
        const State y0 = kepler_exact(a, e, inc, raan, argp, 0.0, 0.0);
        Options o;
        o.rtol = 1e-12;
        o.atol = 1e-12;
        Stats s;
        const State y = integrate(two_body, 0, y0, 10 * T, {}, o, nullptr, &s);
        const double d = pos_err(y, kepler_exact(a, e, inc, raan, argp, 0.0, 10 * T));
        std::printf("       %ld steps, %ld rejected, %ld RHS calls\n", s.steps, s.rejected, s.fevals);
        check(d < 1e-4, "adaptive, 10 periods e = 0.3, rtol 1e-12: |dr| (km)", d, 1e-4);
    }

    // 5. Brent on cos x = x.
    {
        auto f = [](double x) { return std::cos(x) - x; };
        const double x = brent(f, 0, 1, f(0), f(1), 1e-15);
        check(std::fabs(x - 0.7390851332151607) < 1e-15, "Brent: Dottie number",
              std::fabs(x - 0.7390851332151607), 1e-15);
    }

    // 6. Cylindrical shadow vs the closed form for a circular orbit:
    //    shadow half-angle alpha = acos( sqrt(1 - (Re/r)^2) / cos(beta) ),
    //    entry at u = pi - alpha, exit at u = pi + alpha.
    const Circ c = circ(550.0);
    const double P = 2 * kPi / c.n;
    {
        double worst = 0;
        for (double bdeg : {0.0, 30.0, 60.0, 66.0}) {
            const double b = bdeg * deg;
            const Vec3 s = {std::cos(b), 0, std::sin(b)};
            const double alpha = std::acos(std::sqrt(1 - kReEarth * kReEarth / (c.r * c.r)) / std::cos(b));
            std::vector<Event> ev;
            Options o;
            o.rtol = 1e-12;
            o.atol = 1e-10;
            integrate(two_body, 0, c.at(0), 2 * P,
                      {[&](double, const State& y) { return g_cylinder(pos(y), s); }}, o, &ev);
            if (ev.size() != 4) { check(false, "cylinder: 4 events over 2 orbits", ev.size(), 4); continue; }
            for (int k = 0; k < 2; ++k) {
                worst = std::fmax(worst, std::fabs(ev[2 * k].t - ((kPi - alpha) / c.n + k * P)));
                worst = std::fmax(worst, std::fabs(ev[2 * k + 1].t - ((kPi + alpha) / c.n + k * P)));
                if (ev[2 * k].dir != -1 || ev[2 * k + 1].dir != +1) worst = 1e9;
            }
            std::printf("       beta %4.1f deg: shadow %8.3f s (closed form %8.3f s)\n", bdeg,
                        ev[1].t - ev[0].t, 2 * alpha / c.n);
        }
        check(worst < 1e-6, "cylinder entry/exit vs closed form, 550 km (s)", worst, 1e-6);
    }

    // 7. Conical shadow: integrated events vs Brent on the exact circular
    //    trajectory (no integrator in the reference). Also the geometric
    //    ordering penumbra < cylinder < umbra and the visible-disc fraction
    //    hitting 1 and 0 on the two cones.
    {
        const double b = 20 * deg;
        const Vec3 sh = {std::cos(b), 0, std::sin(b)};
        const Vec3 rs = {kAU * sh.x, kAU * sh.y, kAU * sh.z};
        std::vector<EventFn> gs = {
            [&](double, const State& y) { return g_penumbra(pos(y), rs); },
            [&](double, const State& y) { return g_umbra(pos(y), rs); },
            [&](double, const State& y) { return g_cylinder(pos(y), sh); }};
        std::vector<Event> ev;
        Options o;
        o.rtol = 1e-12;
        o.atol = 1e-10;
        o.event_tol = 1e-10;
        integrate(two_body, 0, c.at(0), P, gs, o, &ev);
        double worst = 0, frac_err = 0;
        bool order_ok = ev.size() == 6;
        double tev[3][2] = {};
        for (const Event& E : ev) {
            auto gex = [&](double t) { return gs[E.id](t, c.at(t)); };
            const double t0 = E.t - 5, t1 = E.t + 5;
            const double tr = brent(gex, t0, t1, gex(t0), gex(t1), 1e-12);
            worst = std::fmax(worst, std::fabs(E.t - tr));
            tev[E.id][E.dir > 0] = E.t;
        }
        order_ok = order_ok && tev[0][0] < tev[2][0] && tev[2][0] < tev[1][0] &&
                   tev[1][1] < tev[2][1] && tev[2][1] < tev[0][1];
        frac_err = std::fmax(std::fabs(sun_fraction(pos(c.at(tev[0][0])), rs) - 1.0),
                             sun_fraction(pos(c.at(tev[1][0])), rs));
        std::printf("       beta 20 deg: penumbra %.3f s, umbra %.3f s, cylinder %.3f s, "
                    "entry ramp %.3f s\n", tev[0][1] - tev[0][0], tev[1][1] - tev[1][0],
                    tev[2][1] - tev[2][0], tev[1][0] - tev[0][0]);
        check(worst < 1e-6, "conical events vs exact-trajectory Brent (s)", worst, 1e-6);
        check(order_ok, "6 events, penumbra outside cylinder outside umbra", order_ok ? 0 : 1, 0);
        check(frac_err < 1e-6, "visible Sun fraction = 1 / 0 on penumbra / umbra cones",
              frac_err, 1e-6);
        // fraction is monotone through the entry ramp
        double prev = 1.1;
        bool mono = true;
        for (int k = 0; k <= 100; ++k) {
            const double t = tev[0][0] + (tev[1][0] - tev[0][0]) * k / 100.0;
            const double f = sun_fraction(pos(c.at(t)), rs);
            if (f > prev + 1e-12) mono = false;
            prev = f;
        }
        check(mono, "visible Sun fraction monotone across the entry ramp", mono ? 0 : 1, 0);
    }

    // 8. Grazing shadow: beta chosen so the cylinder chord lasts 20 s. With
    //    only end-of-step sign checks the adaptive integrator steps straight
    //    over it; dense-output probing finds both crossings.
    {
        const double k = std::sqrt(1 - kReEarth * kReEarth / (c.r * c.r));
        const double alpha = 10.0 * c.n;
        const double b = std::acos(k / std::cos(alpha));
        const Vec3 s = {std::cos(b), 0, std::sin(b)};
        const EventFn g = [&](double, const State& y) { return g_cylinder(pos(y), s); };
        Options o;
        o.rtol = 1e-9;
        o.atol = 1e-6;
        std::vector<Event> e1, e8;
        Stats s1, s8;
        o.samples = 1;
        integrate(two_body, 0, c.at(0), P, {g}, o, &e1, &s1);
        o.samples = 8;
        integrate(two_body, 0, c.at(0), P, {g}, o, &e8, &s8);
        const double mean_h = P / s1.steps;
        std::printf("       beta %.4f deg, mean step %.1f s: %zu events (1 probe), "
                    "%zu events (8 probes)\n", b / deg, mean_h, e1.size(), e8.size());
        check(e1.empty() && mean_h > 20.0, "end-point sign check misses the 20 s grazing shadow",
              double(e1.size()), 0);
        const double dur = e8.size() == 2 ? e8[1].t - e8[0].t : 0;
        // At grazing incidence dg/dt is small, so the ~mm trajectory error of
        // rtol 1e-9 shows up as sub-millisecond timing error.
        check(e8.size() == 2 && std::fabs(dur - 20.0) < 1e-3,
              "8 dense probes find it, duration error (s)", std::fabs(dur - 20.0), 1e-3);
    }

    // 9. Sun ephemeris: J2000 epoch, 2026 March equinox (Mar 20 14:46 UTC),
    //    June solstice (Jun 21 08:24 UTC) and perihelion (Jan 3 17:15 UTC,
    //    0.983302 AU), all from published almanac values.
    {
        const double j2000 = julian_date(2000, 1, 1, 12.0);
        check(j2000 == 2451545.0, "julian_date(2000-01-01 12:00) = 2451545.0",
              std::fabs(j2000 - 2451545.0), 0);
        auto dec = [&](double jd) {
            const Vec3 s = sun_position(jd);
            return std::asin(s.z / norm(s)) / deg;
        };
        const double d_eq = dec(julian_date(2026, 3, 20, 14 + 46 / 60.0));
        const double d_so = dec(julian_date(2026, 6, 21, 8 + 24 / 60.0));
        const double r_ph = norm(sun_position(julian_date(2026, 1, 3, 17.25))) / kAU;
        check(std::fabs(d_eq) < 0.02, "Sun declination at 2026 March equinox (deg)", std::fabs(d_eq), 0.02);
        check(std::fabs(d_so - 23.436) < 0.02, "Sun declination at 2026 June solstice - 23.436 (deg)",
              std::fabs(d_so - 23.436), 0.02);
        check(std::fabs(r_ph - 0.983302) < 1e-4, "Sun distance at 2026 perihelion (AU)",
              std::fabs(r_ph - 0.983302), 1e-4);
    }

    // 10. J2 sanity: SSO inclination gives the mean RAAN rate of 360 deg per
    //     tropical year (checked by averaging the osculating node over a day).
    {
        const double r = kReEarth + 700.0;
        const double Od = 2 * kPi / (365.2422 * 86400.0);
        const double ci = -2 * std::pow(r, 3.5) * Od / (3 * kJ2 * kReEarth * kReEarth * std::sqrt(kMuEarth));
        const double i = std::acos(ci);
        const State y0 = kepler_to_state(r, 0, i, 0, 0, 0);
        Options o;
        o.rtol = 1e-12;
        o.atol = 1e-10;
        auto node = [](const State& y) {
            const Vec3 h = cross(pos(y), {y[3], y[4], y[5]});
            return std::atan2(h.x, -h.y);
        };
        // average the node over one orbit at the start and after 10 days
        auto mean_node = [&](const State& ys, double t0) {
            double s = 0;
            State yy = ys;
            const double Pn = 2 * kPi * std::sqrt(r * r * r / kMuEarth);
            for (int k = 0; k < 64; ++k) {
                s += node(yy);
                yy = integrate(two_body_j2, t0 + Pn * k / 64, yy, t0 + Pn * (k + 1) / 64, {}, o, nullptr);
            }
            return s / 64;
        };
        const double n0 = mean_node(y0, 0);
        const State y10 = integrate(two_body_j2, 0, y0, 10 * 86400.0, {}, o, nullptr);
        const double n10 = mean_node(y10, 10 * 86400.0);
        const double rate = (n10 - n0) / (10 * 86400.0);
        std::printf("       i = %.4f deg, RAAN rate %.6f deg/day (target %.6f)\n", i / deg,
                    rate / deg * 86400, Od / deg * 86400);
        check(std::fabs(rate / Od - 1) < 0.01, "J2 SSO node rate vs secular theory (relative)",
              std::fabs(rate / Od - 1), 0.01);
    }

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASSED", failures,
                failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
