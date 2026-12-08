// Astron Built this AP
// Project 087 | Thermal analysis / Analog habitat systems | Lunar regolith thermal model and habitat cover sizing
// Author: Aditya (aditya-astron)
// Date: 2026-12-08 IST
//
// Verification of the regolith column solver against closed forms, exact
// discrete identities and refinement.
#include <cstdio>
#include <cstdlib>

#include "regolith.hpp"

using namespace regolith;

static int failures = 0;
#define CHECK(cond, ...)                                       \
    do {                                                       \
        bool ok_ = (cond);                                     \
        std::printf("[%s] ", ok_ ? "PASS" : "FAIL");           \
        std::printf(__VA_ARGS__);                              \
        std::printf("\n");                                     \
        if (!ok_) ++failures;                                  \
    } while (0)

// Hand values: material functions and noon radiative equilibrium.
static void test_material() {
    Properties p;
    double worst = 0;
    for (double T = 40; T <= 420; T += 10) {
        double h = 1e-3;
        double dH = (p.enthalpy(T + h) - p.enthalpy(T - h)) / (2 * h);
        worst = std::max(worst, std::fabs(dH - p.cp(T)) / p.cp(T));
        worst = std::max(worst, std::fabs(p.Ginv(p.G(T)) - T) / T);
    }
    CHECK(worst < 1e-9, "dH/dT = cp and Ginv(G(T)) = T over 40-420 K (worst rel %.1e)", worst);
    // cp(300 K) by hand: -3.6125 + 822.93 + 212.544 - 333.18 + 72.165
    CHECK(std::fabs(p.cp(300) - 770.84) < 0.05, "cp(300 K) = %.2f J/kg/K (hand 770.84)", p.cp(300));
    CHECK(std::fabs(p.kc(0) - 7.4e-4) < 1e-15 && std::fabs(p.kc(10) - 3.4e-3) < 1e-12,
          "kc runs from k_s at the surface to k_d at depth");
    double Teq = std::pow(0.88 * kSolar / (0.95 * kSigma), 0.25);
    CHECK(std::fabs(Teq - 386.15) < 0.01, "noon radiative equilibrium = %.2f K (hand 386.15)", Teq);
}

// Constant properties with a sinusoidal surface temperature: the periodic
// solution is the damped wave T = Tm + A exp(-z/d) sin(w t - z/d), d = sqrt(2 kappa / w).
static double sinusoid_error(int per_delta, int steps) {
    const double rho = 1500, k = 0.01, cp = 600, Tm = 250, A = 100;
    Properties p = Properties::uniform(rho, k, 0.0);
    p.c[0] = cp; p.c[1] = p.c[2] = p.c[3] = p.c[4] = 0.0;
    const double P = kLunation, w = 2 * kPi / P, d = std::sqrt(2 * k / (rho * cp) / w);
    auto exact = [&](double z, double t) { return Tm + A * std::exp(-z / d) * std::sin(w * t - z / d); };
    Column col(p, make_grid(d / per_delta, 1.0, 12 * d));
    col.top = Column::Top::Dirichlet;
    col.T_top = [&](double t) { return exact(0, t); };
    col.q_bottom = 0.0;
    const double dt = P / steps;
    col.T_prev.resize(col.n());
    for (size_t i = 0; i < col.n(); ++i) { col.T[i] = exact(col.z[i], 0); col.T_prev[i] = exact(col.z[i], -dt); }
    col.have_prev = true;
    double err = 0;
    for (int k2 = 0; k2 < 3 * steps; ++k2) {
        col.step(dt);
        if (k2 >= 2 * steps)
            for (size_t i = 0; i < col.n(); ++i) err = std::max(err, std::fabs(col.T[i] - exact(col.z[i], col.t)));
    }
    return err;
}

static void test_sinusoid() {
    double e1 = sinusoid_error(8, 360), e2 = sinusoid_error(16, 720), e3 = sinusoid_error(32, 1440);
    CHECK(e3 < 0.05, "damped-wave solution: max error %.4f / %.4f / %.4f K", e1, e2, e3);
    CHECK(e1 / e2 > 3.5 && e2 / e3 > 3.5, "second order in dz and dt together (ratios %.2f, %.2f)", e1 / e2, e2 / e3);
}

// Steady state with the depth-varying kc(z) and radiative g(T): Kirchhoff gives
// G(T(z)) = G(T0) + Q integral_0^z dz / kc.
static double steady_error(double h) {
    Properties p;
    const double T0 = 250, Q = 0.5, L = 1.0;
    Column col(p, make_grid(h, 1.0, L));
    col.top = Column::Top::Dirichlet;
    col.T_top = [&](double) { return T0; };
    col.q_bottom = Q;
    col.steady = true;
    col.T.assign(col.n(), T0);
    col.step(1.0);
    double err = 0;
    for (size_t i = 0; i < col.n(); ++i) {
        const int M = 20000;  // Simpson
        double zi = col.z[i], s = 0;
        for (int j = 0; j <= M; ++j) {
            double wgt = (j == 0 || j == M) ? 1 : (j % 2 ? 4 : 2);
            s += wgt / p.kc(zi * j / M);
        }
        s *= zi / (3.0 * M);
        err = std::max(err, std::fabs(col.T[i] - p.Ginv(p.G(T0) + Q * s)));
    }
    return err;
}

static void test_steady() {
    double e1 = steady_error(0.01), e2 = steady_error(0.005), e3 = steady_error(0.0025);
    CHECK(e3 < 0.01, "steady Kirchhoff profile (Q = 0.5 W/m^2): max error %.4f / %.4f / %.4f K", e1, e2, e3);
    CHECK(e1 / e2 > 3.6 && e2 / e3 > 3.6, "second order in dz (ratios %.2f, %.2f)", e1 / e2, e2 / e3);
}

struct EqRun { PeriodStats s; Column col; int periods; };

static EqRun equator(double dz0, double r, int steps) {
    Properties p;
    Column col(p, make_grid(dz0, r, 2.5));
    col.solar = solar_at_latitude(p, 0.0);
    col.q_bottom = 0.018;
    col.T.assign(col.n(), 250.0);
    auto res = spin_up(col, kLunation, steps, 1e-7);
    return {res.stats, col, res.periods};
}

static void test_equator() {
    auto a = equator(2e-3, 1.05, 1440);
    const auto& s = a.s;
    const size_t N = a.col.n();
    double imbalance = s.absorbed - s.emitted + a.col.q_bottom;
    CHECK(std::fabs(imbalance) < 1e-5,
          "periodic surface balance: absorbed - emitted = -q_geo to %.1e W/m^2 (%d lunations)", imbalance, a.periods);
    auto tgt = identity_target(a.col, s);
    double worst = 0;
    for (size_t i = 0; i < N; ++i) worst = std::max(worst, std::fabs(tgt[i] - s.Gmean[i]));
    CHECK(worst < 1e-5, "<G_i> = <G_0> + q_geo R(z_i) at every node (worst %.1e K)", worst);
    double Teq = std::pow(0.88 * kSolar / (0.95 * kSigma), 0.25);
    CHECK(s.Tmax[0] < Teq && s.Tmax[0] > Teq - 4, "noon %.2f K sits just under radiative equilibrium %.2f K",
          s.Tmax[0], Teq);
    CHECK(s.Tmin[0] > 85 && s.Tmin[0] < 105, "pre-dawn minimum %.2f K", s.Tmin[0]);

    auto b = equator(1e-3, 1.025, 2880);
    double dmax = std::fabs(b.s.Tmax[0] - s.Tmax[0]), dmin = std::fabs(b.s.Tmin[0] - s.Tmin[0]);
    double ddeep = std::fabs(b.s.Tmean.back() - s.Tmean[N - 1]);
    CHECK(dmax < 0.1 && dmin < 0.1 && ddeep < 0.05,
          "halving dz and dt moves Tmax %.3f, Tmin %.3f, T(2.5 m) %.3f K", dmax, dmin, ddeep);
}

static void test_habitat_balance() {
    Properties p;
    Column col(p, make_grid(2e-3, 1.05, 0.5));
    col.solar = solar_at_latitude(p, 0.0);
    col.bottom = Column::Bottom::Dirichlet;
    col.T_bottom = 293.15;
    col.T.assign(col.n(), 260.0);
    col.T.back() = 293.15;
    auto res = spin_up(col, kLunation, 1440, 1e-7);
    double net_in = res.stats.absorbed - res.stats.emitted;
    CHECK(std::fabs(net_in - res.stats.q_bottom_down) < 1e-5,
          "habitat under 0.5 m: surface net %.6f = flux at shell %.6f W/m^2", net_in, res.stats.q_bottom_down);
    CHECK(res.stats.q_bottom_down < 0, "heat leaves the habitat (%.4f W/m^2 downward)", res.stats.q_bottom_down);
}

int main() {
    test_material();
    test_sinusoid();
    test_steady();
    test_equator();
    test_habitat_balance();
    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASSED", failures, failures == 1 ? "" : "s");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
