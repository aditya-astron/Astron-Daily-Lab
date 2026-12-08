// Astron Built this AP
// Project 087 | Thermal analysis / Analog habitat systems | Lunar regolith thermal model and habitat cover sizing
// Author: Aditya (aditya-astron)
// Date: 2026-12-08 IST
//
// Study: the natural regolith thermal environment at the equator and other
// latitudes, the "thermal pumping" that warms the subsurface, and how much
// regolith cover a buried habitat shell at 20 C needs and what it loses.
#include <cstdio>

#include "regolith.hpp"

using namespace regolith;

constexpr double kDz0 = 2e-3, kGrowth = 1.05;
constexpr int kSteps = 1440;      // 29.5 min steps over a lunation
constexpr double kHab = 293.15;   // habitat shell temperature, K

static double deg(double d) { return d * kPi / 180.0; }

struct Natural { Column col; PeriodStats s; };

static Natural natural(const Properties& p, double lat_deg, double L = 2.5) {
    Column col(p, make_grid(kDz0, kGrowth, L));
    col.solar = solar_at_latitude(p, deg(lat_deg));
    col.q_bottom = 0.018;
    col.T.assign(col.n(), 250.0);
    auto r = spin_up(col, kLunation, kSteps, 1e-7);
    return {col, r.stats};
}

static double interp(const Column& c, const std::vector<double>& v, double z) {
    for (size_t i = 0; i + 1 < c.n(); ++i)
        if (z <= c.z[i + 1]) {
            double f = (z - c.z[i]) / (c.z[i + 1] - c.z[i]);
            return v[i] + f * (v[i + 1] - v[i]);
        }
    return v.back();
}

// Depth where the peak-to-peak swing first drops below dT (log-linear in z).
static double swing_depth(const Column& c, const PeriodStats& s, double dT) {
    for (size_t i = 0; i + 1 < c.n(); ++i) {
        double a = s.Tmax[i] - s.Tmin[i], b = s.Tmax[i + 1] - s.Tmin[i + 1];
        if (b < dT) return c.z[i] + (std::log(a) - std::log(dT)) / (std::log(a) - std::log(b)) * (c.z[i + 1] - c.z[i]);
    }
    return NAN;
}

static void natural_equator() {
    Properties p;
    auto n = natural(p, 0.0);
    const auto& s = n.s;
    std::printf("1. Equatorial regolith, periodic state (q_geo = 18 mW/m^2, %zu nodes to 2.5 m)\n", n.col.n());
    std::printf("   noon %.2f K (radiative equilibrium %.2f K), pre-dawn %.2f K\n", s.Tmax[0],
                std::pow((1 - p.A0) * kSolar / (p.emissivity * kSigma), 0.25), s.Tmin[0]);
    std::printf("   surface: absorbed %.3f W/m^2, emitted %.3f W/m^2\n", s.absorbed, s.emitted);
    std::printf("   %8s %9s %9s %9s %9s\n", "z [m]", "Tmin", "Tmax", "swing", "Tmean");
    for (double z : {0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.00, 2.50}) {
        double lo = interp(n.col, s.Tmin, z), hi = interp(n.col, s.Tmax, z);
        std::printf("   %8.2f %9.2f %9.2f %9.3f %9.2f\n", z, lo, hi, hi - lo, interp(n.col, s.Tmean, z));
    }
    std::printf("   swing below 10 K at %.3f m, 1 K at %.3f m, 0.1 K at %.3f m\n", swing_depth(n.col, s, 10),
                swing_depth(n.col, s, 1), swing_depth(n.col, s, 0.1));

    // Thermal pumping: the identity <G(T)> = <G(Ts)> + q R(z) puts the deep
    // temperature at Ginv(<G(Ts)>), above <Ts> because G is convex.
    auto R = n.col.resistance();
    double Ts = s.Tmean[0], Tpump = p.Ginv(s.Gmean[0]);
    double Tdeep = s.Tmean.back(), Tid = p.Ginv(s.Gmean[0] + n.col.q_bottom * R.back());
    std::printf("   mean surface %.2f K; Ginv(<G(Ts)>) = %.2f K -> pumping offset %+.2f K\n", Ts, Tpump, Tpump - Ts);
    std::printf("   T(2.5 m) %.3f K vs identity %.3f K; geothermal rise over 2.5 m %.2f K\n", Tdeep, Tid,
                Tid - Tpump);

    Properties lin = p;
    lin.chi = 0.0;
    auto nl = natural(lin, 0.0);
    std::printf("   same column with chi = 0: mean surface %.2f K, T(2.5 m) %.2f K (offset %+.2f K)\n\n",
                nl.s.Tmean[0], nl.s.Tmean.back(), nl.s.Tmean.back() - nl.s.Tmean[0]);
}

static void latitudes() {
    Properties p;
    std::printf("2. Latitude sweep (zero obliquity)\n");
    std::printf("   %6s %9s %9s %9s %9s %11s\n", "lat", "Tmax", "Tmin", "<Ts>", "T(1 m)", "1 K depth");
    for (double lat : {0.0, 30.0, 60.0, 75.0, 85.0}) {
        auto n = natural(p, lat);
        std::printf("   %6.0f %9.2f %9.2f %9.2f %9.2f %9.3f m\n", lat, n.s.Tmax[0], n.s.Tmin[0], n.s.Tmean[0],
                    interp(n.col, n.s.Tmean, 1.0), swing_depth(n.col, n.s, 1.0));
    }
    std::printf("\n");
}

struct Cover { double q_mean, q_pp, q_est, T_surf_mean; };

// Habitat shell held at kHab under cover depth d; q is heat leaving the shell.
static Cover habitat(const Properties& p, double d, double Gs_natural) {
    Column col(p, make_grid(std::min(kDz0, d / 20), kGrowth, d));
    col.solar = solar_at_latitude(p, 0.0);
    col.bottom = Column::Bottom::Dirichlet;
    col.T_bottom = kHab;
    col.T.assign(col.n(), 260.0);
    col.T.back() = kHab;
    auto r = spin_up(col, kLunation, kSteps, 1e-7);
    double R = col.resistance().back();
    return {-r.stats.q_bottom_down, r.stats.q_bottom_max - r.stats.q_bottom_min,
            (p.G(kHab) - Gs_natural) / R, r.stats.Tmean[0]};
}

static void cover_sweep(const char* label, const Properties& p) {
    auto n = natural(p, 0.0);
    std::printf("   %s (natural <Ts> = %.2f K)\n", label, n.s.Tmean[0]);
    std::printf("   %7s %12s %14s %14s %12s %12s\n", "d [m]", "q [W/m^2]", "estimate", "swing [W/m^2]",
                "R [m^2K/W]", "<Ts> [K]");
    for (double d : {0.10, 0.25, 0.50, 1.00, 2.00}) {
        auto c = habitat(p, d, n.s.Gmean[0]);
        double Reff = (kHab - n.s.Tmean[0]) / c.q_mean;
        std::printf("   %7.2f %12.4f %14.4f %14.4f %12.1f %12.2f\n", d, c.q_mean, c.q_est, c.q_pp, Reff,
                    c.T_surf_mean);
    }
}

int main() {
    natural_equator();
    latitudes();
    std::printf("3. Buried habitat shell at %.2f K, equator: heat loss through the cover\n", kHab);
    std::printf("   estimate = (G(T_hab) - <G(Ts)>_natural) / integral(dz/kc), no habitat solve\n");
    std::printf("   R = (T_hab - <Ts>_natural) / q, the cover's effective thermal resistance\n");
    cover_sweep("natural regolith (Hayne density profile)", Properties());
    Properties packed = Properties::uniform(1800.0, 3.4e-3, 2.7);
    cover_sweep("compacted cover, uniform 1800 kg/m^3, kc = 3.4 mW/m/K", packed);
    Properties sintered = Properties::uniform(1800.0, 3.4e-2, 2.7);
    cover_sweep("10x conductive cover (bagged/sintered, kc = 34 mW/m/K)", sintered);
    return 0;
}
