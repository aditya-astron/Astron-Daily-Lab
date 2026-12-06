// Astron Built this AP
// Project 082 | Spacecraft power systems | Partially shaded solar string and global MPPT
// Author: Aditya (aditya-astron)
// Date: 2026-12-06 IST
#include <cmath>
#include <cstdio>

#include "pv.h"

using namespace pv;

static int fails = 0;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) { ++fails; std::printf("FAIL %s:%d  ", __FILE__, __LINE__); \
                       std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static double rel(double a, double b) { return std::fabs(a - b) / std::fabs(b); }

static const double kVt = kBoltz * 301.15 / kQ;
static const Diode kBypass{2e-12, 1.1 * kVt};

static void test_lambertw() {
    CHECK(rel(lambertw(1.0), 0.56714329040978387300) < 2e-16, "W(1) = %.17g", lambertw(1.0));
    CHECK(rel(lambertw(std::exp(1.0)), 1.0) < 2e-16, "W(e)");
    CHECK(rel(lambertw(10.0), 1.7455280027406993831) < 2e-16, "W(10)");
    CHECK(rel(lambertw(1e-3), 9.9900149733853126e-4) < 2e-16, "W(1e-3) = %.17g", lambertw(1e-3));
    // Arguments far outside double range: check the defining identity in logs.
    // One ulp in u moves u + e^u by ulp(u) (1 + e^u), so that is the floor.
    for (double L : {-800.0, -40.0, 0.0, 35.0, 700.0, 3000.0, 1e5}) {
        double u = lambertw_log(L);
        double ulp = 2.2205e-16 * std::max(1.0, std::fabs(u));
        CHECK(std::fabs(u + std::exp(u) - L) <= 2 * ulp * (1 + std::exp(u)),
              "u + e^u = L at L = %g", L);
    }
    CHECK(std::fabs(lambertw_log(-800.0) + 800.0) < 1e-300, "W(e^-800) = e^-800 to first order");
}

static void test_cell_solvers() {
    for (double R : {500.0, 5000.0, 1e5}) {
        Cell c = extract({0.5196, 2.700, 2.411, 0.5029, R}).cell;
        double dI = 0, dV = 0;
        for (int i = 0; i <= 600; ++i) {
            double V = -4.0 + 7.0 * i / 600.0;
            dI = std::max(dI, std::fabs(c.current(V) - c.current_newton(V)));
            dV = std::max(dV, std::fabs(c.voltage(c.current(V)) - V));
        }
        CHECK(dI < 1e-13, "Lambert W vs bisection current, Rsh0 %g: %.2e A", R, dI);
        CHECK(dV < 1e-10, "V(I(V)) round trip, Rsh0 %g: %.2e V", R, dV);
    }
}

static void test_extraction() {
    // A known cell must come back from its own key points.
    Cell truth{0.5200, 5.0e-16, 0.0780, 0.0400, 3000.0};
    KeyPoints k = key_points(truth);
    Extraction e = extract(k);
    CHECK(e.residual < 1e-13, "residual %.2e", e.residual);
    CHECK(rel(e.cell.Iph, truth.Iph) < 1e-9, "Iph %.12g", e.cell.Iph);
    CHECK(rel(e.cell.I0, truth.I0) < 1e-7, "I0 %.6e", e.cell.I0);
    CHECK(rel(e.cell.a, truth.a) < 1e-8, "a %.12g", e.cell.a);
    CHECK(rel(e.cell.Rs, truth.Rs) < 1e-7, "Rs %.12g", e.cell.Rs);
    CHECK(rel(e.cell.Rsh, truth.Rsh) < 1e-7, "Rsh %.12g", e.cell.Rsh);

    // MPP is a true maximum and dP/dV vanishes there.
    MPP m = cell_mpp(truth);
    for (double d : {1e-4, -1e-4}) CHECK((m.V + d) * truth.current(m.V + d) < m.P, "MPP not a max");
    double slope = m.I + m.V * truth.dIdV(m.V, m.I);
    CHECK(std::fabs(slope) < 1e-12, "dP/dV at MPP %.2e", slope);

    // Hand check of the closed form at open circuit:
    // 0 = Iph - I0 (exp(Voc/a) - 1) - Voc/Rsh.
    double r = truth.Iph - truth.I0 * std::expm1(k.Voc / truth.a) - k.Voc / truth.Rsh;
    CHECK(std::fabs(r) < 1e-14, "Voc residual %.2e", r);
}

static void test_bypass_pair() {
    Cell c = extract({0.5196, 2.700, 2.411, 0.5029, 5000.0}).cell;
    Pair p{c.scaled(0.1), kBypass};
    double I = 0.5;
    double V = p.voltage(I);
    double kcl = p.cell.current(V) + kBypass.current(-V) - I;
    CHECK(std::fabs(kcl) < 1e-13, "pair KCL %.2e", kcl);
    // Diode carries I - Iph_shaded (~0.448 A): V = -n Vt ln(Id/Is), within the
    // shunt correction of a millivolt.
    double Vhand = -kBypass.a * std::log((I - 0.1 * c.Iph) / kBypass.Is);
    CHECK(std::fabs(V - Vhand) < 1e-3, "bypass clamp %.5f vs hand %.5f", V, Vhand);
    // Sunlit cell: the bypass diode leaks Is at most; pair = cell.
    Pair q{c, kBypass};
    CHECK(std::fabs(q.voltage(0.3) - c.voltage(0.3)) < 1e-9, "sunlit pair differs from cell");
}

static void test_string() {
    Cell c = extract({0.5196, 2.700, 2.411, 0.5029, 5000.0}).cell;
    MPP m = cell_mpp(c);
    String u{c, kBypass, {{16, 1.0}}};
    CHECK(rel(u.Voc(), 16 * c.voltage(0.0)) < 1e-12, "uniform Voc");
    CHECK(rel(u.global().P, 16 * m.P) < 1e-9, "uniform Pmp %.9g vs %.9g", u.global().P, 16 * m.P);
    CHECK(u.peaks().size() == 1, "uniform string must have one peak");

    String s{c, kBypass, {{13, 1.0}, {3, 0.4}}};
    for (double V : {5.0, 20.0, 35.0, 42.0}) CHECK(std::fabs(s.voltage(s.current(V)) - V) < 1e-9, "inverse at %g V", V);
    auto pk = s.peaks();
    CHECK(pk.size() == 2, "expected two peaks, got %zu", pk.size());
    if (pk.size() == 2) {
        // Low-V peak by hand: 13 cells near their own MPP, 3 bypassed at ~0.73 V.
        double Vb = -Pair{c.scaled(0.4), kBypass}.voltage(m.I);
        double hand = 13 * m.P - 3 * Vb * m.I;
        CHECK(rel(pk[0].P, hand) < 2e-3, "low peak %.4f vs hand %.4f", pk[0].P, hand);
        CHECK(pk[0].P > pk[1].P, "global should be the low-voltage peak");
        // No grid point anywhere beats the refined global peak.
        double best = 0, Im = s.Imax();
        for (int i = 0; i <= 20000; ++i) { double I = Im * i / 20000; best = std::max(best, I * s.voltage(I)); }
        CHECK(best <= pk[0].P * (1 + 1e-12), "dense grid found %.9f > %.9f", best, pk[0].P);

        Tracker po = perturb_observe(s, s.Voc() - 0.2, 0.2, 300);
        CHECK(std::fabs(po.P / pk[1].P - 1) < 5e-3, "P&O should settle on the high-V peak: %.4f", po.P);
        Tracker sc = scan_then_po(s, 1.0, 0.2, 300);
        CHECK(sc.P / pk[0].P > 0.995, "scan + P&O should reach the global peak: %.4f", sc.P);
    }
}

int main() {
    test_lambertw();
    test_cell_solvers();
    test_extraction();
    test_bypass_pair();
    test_string();
    if (fails) { std::printf("%d check(s) failed\n", fails); return 1; }
    std::printf("all checks passed\n");
    return 0;
}
