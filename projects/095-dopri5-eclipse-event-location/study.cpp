// Astron Built this AP
// Project 095 | Numerical Methods | Eclipse event location with a Dormand-Prince 5(4) integrator and dense output
// Author: Aditya (aditya-astron)
// Date: 2026-12-11 IST
//
// Study:
//   A. Event-time accuracy and cost: sampled sign checks with linear
//      interpolation vs DOPRI5 dense output + Brent, against an exact
//      reference on a circular orbit.
//   B. Grazing shadows near the critical beta angle: what an end-of-step
//      sign check misses.
//   C. One day of eclipses for a 550 km, 10:30 LTAN sun-synchronous orbit
//      with J2 and a moving Sun, starting 2026-12-11 00:00 UTC.
//   D. A year of a 700 km dawn-dusk orbit: the eclipse season, and how many
//      eclipses each locator finds.
#include <cstdio>

#include "eclipse.hpp"

using namespace ecl;
static const double deg = kPi / 180.0;

static void utc_string(double jd, char* buf) {
    // Julian date to calendar (Meeus, ch. 7), output YYYY-MM-DD hh:mm:ss.s
    const double z = std::floor(jd + 0.5), f = jd + 0.5 - z;
    double A = z;
    if (z >= 2299161) {
        const double al = std::floor((z - 1867216.25) / 36524.25);
        A = z + 1 + al - std::floor(al / 4);
    }
    const double B = A + 1524, C = std::floor((B - 122.1) / 365.25),
                 D = std::floor(365.25 * C), E = std::floor((B - D) / 30.6001);
    const int day = int(B - D - std::floor(30.6001 * E));
    const int mon = E < 14 ? int(E) - 1 : int(E) - 13;
    const int yr = mon > 2 ? int(C) - 4716 : int(C) - 4715;
    double s = f * 86400.0;
    const int hh = int(s / 3600);
    s -= hh * 3600;
    const int mm = int(s / 60);
    s -= mm * 60;
    std::snprintf(buf, 64, "%04d-%02d-%02d %02d:%02d:%04.1f", yr, mon, day, hh, mm, s);
}

// Circular orbit in the xy plane, Sun at beta above the plane, 1 AU away.
struct Circ {
    double r, n;
    State at(double t) const {
        const double v = std::sqrt(kMuEarth / r), u = n * t;
        return {r * std::cos(u), r * std::sin(u), 0, -v * std::sin(u), v * std::cos(u), 0};
    }
};

static double sso_inclination(double r) {
    const double Od = 2 * kPi / (365.2422 * 86400.0);
    return std::acos(-2 * std::pow(r, 3.5) * Od /
                     (3 * kJ2 * kReEarth * kReEarth * std::sqrt(kMuEarth)));
}

int main() {
    const double r550 = kReEarth + 550.0;
    const Circ c = {r550, std::sqrt(kMuEarth / (r550 * r550 * r550))};
    const double P = 2 * kPi / c.n;

    // ------------------------------------------------------------------ A
    {
        std::printf("A. Event timing on a 550 km circular orbit, beta = 20 deg, one orbit\n");
        std::printf("   events: penumbra in/out, umbra in/out; reference = Brent on the\n");
        std::printf("   exact trajectory to 1e-12 s\n\n");
        const double b = 20 * deg;
        const Vec3 rs = {kAU * std::cos(b), 0, kAU * std::sin(b)};
        std::vector<EventFn> gs = {
            [&](double, const State& y) { return g_penumbra(pos(y), rs); },
            [&](double, const State& y) { return g_umbra(pos(y), rs); }};
        // reference
        std::vector<double> ref;
        for (int j = 0; j < 2; ++j) {
            auto g = [&](double t) { return gs[j](t, c.at(t)); };
            double ta = 0, ga = g(0);
            for (int k = 1; k <= 6000; ++k) {
                const double tb = P * k / 6000, gb = g(tb);
                if ((ga < 0) != (gb < 0)) ref.push_back(brent(g, ta, tb, ga, gb, 1e-12));
                ta = tb;
                ga = gb;
            }
        }
        std::sort(ref.begin(), ref.end());
        std::printf("   %-38s %14s %12s\n", "method", "max |dt| (s)", "RHS calls");
        // Sampled exact trajectory + linear interpolation of g: isolates the
        // locator error. A propagator with fixed output steps does this.
        for (double dt : {60.0, 10.0, 1.0}) {
            std::vector<double> got;
            for (int j = 0; j < 2; ++j) {
                double ta = 0, ga = gs[j](0, c.at(0));
                for (double tb = dt; tb <= P + 1e-9; tb += dt) {
                    const double gb = gs[j](tb, c.at(tb));
                    if ((ga < 0) != (gb < 0)) got.push_back(ta + (tb - ta) * ga / (ga - gb));
                    ta = tb;
                    ga = gb;
                }
            }
            std::sort(got.begin(), got.end());
            double w = 0;
            for (size_t k = 0; k < ref.size(); ++k) w = std::fmax(w, std::fabs(got[k] - ref[k]));
            char name[64];
            std::snprintf(name, sizeof name, "exact samples every %g s, linear g", dt);
            std::printf("   %-38s %14.3e %12s\n", name, w, "(exact)");
        }
        for (double rtol : {1e-6, 1e-8, 1e-10, 1e-12}) {
            Options o;
            o.rtol = rtol;
            o.atol = rtol * 1e-1;
            o.event_tol = 1e-10;
            std::vector<Event> ev;
            Stats s;
            integrate(two_body, 0, c.at(0), P, gs, o, &ev, &s);
            double w = 0;
            for (size_t k = 0; k < ref.size(); ++k) w = std::fmax(w, std::fabs(ev[k].t - ref[k]));
            char name[64];
            std::snprintf(name, sizeof name, "DOPRI5 rtol %.0e, dense + Brent", rtol);
            std::printf("   %-38s %14.3e %12ld\n", name, w, s.fevals);
        }
        std::printf("   umbra %.3f s, penumbra ramps %.3f s / %.3f s\n\n", ref[2] - ref[1],
                    ref[1] - ref[0], ref[3] - ref[2]);
    }

    // ------------------------------------------------------------------ B
    {
        std::printf("B. Grazing shadows near the critical beta = asin(Re/r) = %.4f deg (550 km)\n",
                    std::asin(kReEarth / r550) / deg);
        std::printf("   cylindrical shadow, DOPRI5 rtol 1e-9, one orbit\n\n");
        std::printf("   %10s %12s %10s %14s %14s %12s\n", "beta deg", "shadow s",
                    "mean h s", "found 1 probe", "found 4 probe", "dur err s");
        const double k = std::sqrt(1 - kReEarth * kReEarth / (r550 * r550));
        for (double dur : {600.0, 300.0, 120.0, 60.0, 30.0, 10.0, 2.0}) {
            const double alpha = 0.5 * dur * c.n;
            const double b = std::acos(k / std::cos(alpha));
            const Vec3 sh = {std::cos(b), 0, std::sin(b)};
            const EventFn g = [&](double, const State& y) { return g_cylinder(pos(y), sh); };
            Options o;
            o.rtol = 1e-9;
            o.atol = 1e-6;
            std::vector<Event> e1, e4;
            Stats s1;
            o.samples = 1;
            integrate(two_body, 0, c.at(0), P, {g}, o, &e1, &s1);
            o.samples = 4;
            integrate(two_body, 0, c.at(0), P, {g}, o, &e4);
            const double err = e4.size() == 2 ? std::fabs(e4[1].t - e4[0].t - dur) : NAN;
            std::printf("   %10.4f %12.1f %10.1f %14zu %14zu %12.1e\n", b / deg, dur,
                        P / s1.steps, e1.size() / 2, e4.size() / 2, err);
        }
        std::printf("\n");
    }

    // ------------------------------------------------------------------ C
    {
        const double jd0 = julian_date(2026, 12, 11, 0.0);
        const double r = r550, i = sso_inclination(r);
        const Vec3 s0 = sun_position(jd0);
        const double ra_sun = std::atan2(s0.y, s0.x);
        // descending node at 10:30 local time -> ascending node at 22:30
        const double raan = ra_sun + (22.5 - 12.0) * 15 * deg;
        const State y0 = kepler_to_state(r, 0, i, raan, 0, 0);
        std::printf("C. 550 km SSO, i = %.3f deg, LTAN 22:30 (LTDN 10:30), J2 + moving Sun\n", i / deg);
        std::printf("   start 2026-12-11 00:00 UTC at the ascending node, 24 h, rtol 1e-11\n");
        {
            const Vec3 h0 = cross(pos(y0), {y0[3], y0[4], y0[5]});
            const double beta = std::asin(dot(h0, s0) / (norm(h0) * norm(s0)));
            const double cyl = 2 * std::acos(std::sqrt(1 - kReEarth * kReEarth / (r * r)) /
                                             std::cos(beta)) / std::sqrt(kMuEarth / (r * r * r));
            std::printf("   beta at epoch %.3f deg; closed-form cylindrical shadow %.2f s\n\n",
                        beta / deg, cyl);
        }
        auto sun = [&](double t) { return sun_position(jd0 + t / 86400.0); };
        std::vector<EventFn> gs = {
            [&](double t, const State& y) { return g_penumbra(pos(y), sun(t)); },
            [&](double t, const State& y) { return g_umbra(pos(y), sun(t)); }};
        Options o;
        o.rtol = 1e-11;
        o.atol = 1e-9;
        std::vector<Event> ev;
        Stats st;
        integrate(two_body_j2, 0, y0, 86400.0, gs, o, &ev, &st);
        std::printf("   %-23s %10s %9s %9s\n", "penumbra entry (UTC)", "umbra s", "ramp in", "ramp out");
        double tot = 0;
        int n = 0;
        for (size_t k = 0; k + 3 < ev.size(); ++k) {
            if (!(ev[k].id == 0 && ev[k].dir < 0)) continue;
            const Event &ui = ev[k + 1], &uo = ev[k + 2], &po = ev[k + 3];
            if (ui.id != 1 || uo.id != 1 || po.id != 0) continue;
            char buf[64];
            utc_string(jd0 + ev[k].t / 86400.0, buf);
            std::printf("   %-23s %10.2f %9.2f %9.2f\n", buf, uo.t - ui.t, ui.t - ev[k].t, po.t - uo.t);
            tot += uo.t - ui.t;
            ++n;
            k += 3;
        }
        std::printf("   %d complete eclipses, mean umbra %.2f s, %ld steps, %ld RHS calls\n\n",
                    n, tot / n, st.steps, st.fevals);
    }

    // ------------------------------------------------------------------ D
    {
        const double jd0 = julian_date(2026, 1, 1, 0.0);
        const double r = kReEarth + 700.0, i = sso_inclination(r);
        const Vec3 s0 = sun_position(jd0);
        const double ra_sun = std::atan2(s0.y, s0.x);
        const double raan = ra_sun + (18.0 - 12.0) * 15 * deg;   // LTAN 18:00
        const State y0 = kepler_to_state(r, 0, i, raan, 0, 0);
        std::printf("D. 700 km dawn-dusk SSO (LTAN 18:00), i = %.3f deg, J2 + moving Sun,\n", i / deg);
        std::printf("   2026-01-01 to 2027-01-01, rtol 1e-10; eclipses counted by penumbra entry\n\n");
        auto sun = [&](double t) { return sun_position(jd0 + t / 86400.0); };
        std::vector<EventFn> gs = {
            [&](double t, const State& y) { return g_penumbra(pos(y), sun(t)); },
            [&](double t, const State& y) { return g_umbra(pos(y), sun(t)); }};
        const double tf = 365.0 * 86400.0;
        std::vector<Event> e4, e1;
        Stats s4, s1;
        Options o;
        o.rtol = 1e-10;
        o.atol = 1e-8;
        o.samples = 4;
        const State yf = integrate(two_body_j2, 0, y0, tf, gs, o, &e4, &s4);
        o.samples = 1;
        integrate(two_body_j2, 0, y0, tf, gs, o, &e1, &s1);

        // per-day maxima from the 4-probe run
        std::vector<double> umax(366, 0.0), pmax(366, 0.0);
        double pen_in = -1, umb_in = -1;
        for (const Event& E : e4) {
            const int d = int(E.t / 86400.0);
            if (E.id == 0 && E.dir < 0) pen_in = E.t;
            if (E.id == 1 && E.dir < 0) umb_in = E.t;
            if (E.id == 1 && E.dir > 0 && umb_in >= 0) umax[d] = std::fmax(umax[d], E.t - umb_in);
            if (E.id == 0 && E.dir > 0 && pen_in >= 0) pmax[d] = std::fmax(pmax[d], E.t - pen_in);
        }
        auto count = [](const std::vector<Event>& ev, int id) {
            int n = 0;
            for (const Event& E : ev) n += (E.id == id && E.dir < 0);
            return n;
        };
        int first_p = -1, last_p = -1, first_u = -1, last_u = -1, dmax = 0;
        for (int d = 0; d < 365; ++d) {
            if (pmax[d] > 0) { if (first_p < 0) first_p = d; last_p = d; }
            if (umax[d] > 0) { if (first_u < 0) first_u = d; last_u = d; }
            if (umax[d] > umax[dmax]) dmax = d;
        }
        char b1[64], b2[64], b3[64], b4[64], b5[64];
        utc_string(jd0 + first_p, b1);
        utc_string(jd0 + last_p, b2);
        utc_string(jd0 + first_u, b3);
        utc_string(jd0 + last_u, b4);
        utc_string(jd0 + dmax, b5);
        std::printf("   penumbra days   %.10s .. %.10s\n", b1, b2);
        std::printf("   umbra days      %.10s .. %.10s\n", b3, b4);
        std::printf("   longest umbra   %.1f s on %.10s (penumbra %.1f s)\n", umax[dmax], b5, pmax[dmax]);
        std::printf("   weekly max umbra / penumbra (s), season only:\n");
        for (int d = first_p - first_p % 7; d <= last_p; d += 7) {
            double u = 0, p = 0;
            for (int k = d; k < d + 7 && k < 365; ++k) { u = std::fmax(u, umax[k]); p = std::fmax(p, pmax[k]); }
            char b[64];
            utc_string(jd0 + d, b);
            std::printf("     week of %.10s  %7.1f  %7.1f\n", b, u, p);
        }
        {
            // shortest passes at the season edges, against the step size
            double pmin = 1e9, umin = 1e9, pi_ = -1, ui_ = -1;
            for (const Event& E : e4) {
                if (E.dir < 0) (E.id == 0 ? pi_ : ui_) = E.t;
                else if (E.id == 0 && pi_ >= 0) pmin = std::fmin(pmin, E.t - pi_);
                else if (E.id == 1 && ui_ >= 0) umin = std::fmin(umin, E.t - ui_);
            }
            std::printf("   shortest penumbra pass %.1f s, shortest umbra pass %.1f s, mean step %.1f s\n",
                        pmin, umin, tf / s4.steps);
        }
        std::printf("   eclipses found        penumbra  umbra   steps     RHS calls\n");
        std::printf("   4 dense probes/step   %8d %6d %8ld %12ld\n", count(e4, 0), count(e4, 1), s4.steps, s4.fevals);
        std::printf("   end-of-step check     %8d %6d %8ld %12ld\n", count(e1, 0), count(e1, 1), s1.steps, s1.fevals);
        // LTAN drift: osculating node vs Sun right ascension at the end
        const Vec3 h = cross(pos(yf), {yf[3], yf[4], yf[5]});
        const Vec3 sf = sun(tf);
        double dl = std::atan2(h.x, -h.y) - std::atan2(sf.y, sf.x) - 90 * deg;
        dl = std::remainder(dl, 2 * kPi);
        std::printf("   LTAN after one year: 18:00 %+.1f min (osculating-vs-mean a sets the\n"
                    "   node rate; the station-keeping a real mission does is not modelled)\n",
                    dl / deg * 4.0);
    }
    return 0;
}
