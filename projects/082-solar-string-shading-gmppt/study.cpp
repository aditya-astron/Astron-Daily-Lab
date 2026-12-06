// Astron Built this AP
// Project 082 | Spacecraft power systems | Partially shaded solar string and global MPPT
// Author: Aditya (aditya-astron)
// Date: 2026-12-06 IST
//
// Design study: extract a single-diode model of a triple-junction cell from
// its key points, build a 16-cell string with per-cell bypass diodes, and ask
// when a perturb-and-observe tracker started from Voc stops on the wrong peak.
#include <cmath>
#include <cstdio>
#include <vector>

#include "pv.h"

using namespace pv;

namespace {

constexpr double kT = 301.15;     // 28 C, standard AM0 test temperature
constexpr double kAM0 = 1366.1;   // W/m^2, ASTM E490
constexpr double kArea = 30.18e-4;
constexpr int kNs = 16;
const double kVt = kBoltz * kT / kQ;
const Diode kBypass{2e-12, 1.1 * kVt};  // silicon bypass diode, ~0.75 V at 0.5 A

// Representative BOL datasheet point for a 30 cm^2 GaInP/GaAs/Ge cell, plus a
// shunt slope of 5 kOhm read off the flat part of a measured curve.
const KeyPoints kSheet{0.5196, 2.700, 2.411, 0.5029, 5000.0};

String shaded(const Cell& c, int k, double G) {
    String s{c, kBypass, {}};
    if (k < kNs) s.groups.push_back({kNs - k, 1.0});
    if (k > 0) s.groups.push_back({k, G});
    return s;
}

// Largest G in [0.02, 0.999] for which lowWins(G) holds (it holds below the
// crossover), or -1 if the high-voltage peak wins everywhere.
template <class F>
double crossover(F lowWins) {
    double lo = 0.02, hi = 0.999;
    if (!lowWins(lo)) return -1.0;
    for (int it = 0; it < 30; ++it) {
        double G = 0.5 * (lo + hi);
        (lowWins(G) ? lo : hi) = G;
    }
    return 0.5 * (lo + hi);
}

}  // namespace

int main() {
    std::printf("== Cell model from key points (AM0, 28 C) ==\n");
    Extraction ex = extract(kSheet);
    const Cell c = ex.cell;
    KeyPoints back = key_points(c);
    MPP m = cell_mpp(c);
    std::printf("Newton iterations %d, max scaled residual %.1e\n", ex.iterations, ex.residual);
    std::printf("Iph %.6f A  I0 %.4e A  a %.5f V (n = %.3f per junction)  Rs %.4f ohm  Rsh %.1f ohm\n",
                c.Iph, c.I0, c.a, c.a / kVt / 3.0, c.Rs, c.Rsh);
    std::printf("            sheet       model\n");
    std::printf("Isc [A]   %8.4f  %10.6f\nVoc [V]   %8.4f  %10.6f\nVmp [V]   %8.4f  %10.6f\n"
                "Imp [A]   %8.4f  %10.6f\nRsh0 [ohm]%8.1f  %10.3f\n",
                kSheet.Isc, back.Isc, kSheet.Voc, back.Voc, kSheet.Vmp, back.Vmp,
                kSheet.Imp, back.Imp, kSheet.Rsh0, back.Rsh0);
    std::printf("Pmp %.4f W, FF %.4f, efficiency %.2f %%\n\n", m.P, m.P / (back.Isc * back.Voc),
                100.0 * m.P / (kAM0 * kArea));

    std::printf("== Lambert W against bisection on the implicit equation ==\n");
    double dI = 0.0, dV = 0.0;
    for (int i = 0; i <= 2000; ++i) {
        double V = -3.0 + 6.0 * i / 2000.0;
        dI = std::max(dI, std::fabs(c.current(V) - c.current_newton(V)));
        double I = c.current(V);
        dV = std::max(dV, std::fabs(c.voltage(I) - V));
    }
    std::printf("max |I_W - I_bisect| over -3..3 V: %.2e A, max |V(I(V)) - V|: %.2e V\n\n", dI, dV);

    std::printf("== The four datasheet points leave a one-parameter family ==\n");
    std::printf("%9s %9s %8s %9s %11s %12s %14s %13s\n", "Rsh0", "a [V]", "n/junc", "Rs [ohm]",
                "I0 [A]", "max dI [mA]", "Voc @10% [V]", "3/16 @40% [W]");
    for (double R : {500.0, 1000.0, 2000.0, 5000.0, 1e4, 1e5}) {
        KeyPoints k = kSheet; k.Rsh0 = R;
        Cell f = extract(k).cell;
        double d = 0.0;
        for (int i = 0; i <= 400; ++i) {
            double V = kSheet.Voc * i / 400.0;
            d = std::max(d, std::fabs(f.current(V) - c.current(V)));
        }
        std::printf("%9.0f %9.5f %8.3f %9.4f %11.3e %12.3f %14.4f %13.4f\n", R, f.a, f.a / kVt / 3.0,
                    f.Rs, f.I0, 1e3 * d, f.scaled(0.1).voltage(0.0), shaded(f, 3, 0.4).global().P);
    }
    std::printf("\n");

    std::printf("== %d-cell string, one bypass diode per cell ==\n", kNs);
    {
        String u = shaded(c, 0, 1.0);
        MPP g = u.global();
        std::printf("uniform: Voc %.4f V, MPP %.4f V %.5f A %.4f W, P/(Ns Pmp) - 1 = %.1e\n",
                    u.Voc(), g.V, g.I, g.P, g.P / (kNs * m.P) - 1.0);
    }
    {
        String s = shaded(c, 3, 0.4);
        std::printf("3 cells at 40 %% (boom shadow): Voc %.4f V\n", s.Voc());
        auto pk = s.peaks();
        for (const auto& p : pk) std::printf("  peak  V %8.4f  I %.5f  P %8.4f W\n", p.V, p.I, p.P);
        MPP g = s.global();
        Pair sp{c.scaled(0.4), kBypass};
        double Vs = sp.voltage(g.I);
        double Id = kBypass.current(-Vs);
        std::printf("  at the global MPP a shaded cell sits at %.4f V; its bypass diode carries "
                    "%.4f A and dissipates %.3f W\n", Vs, Id, -Vs * Id);
        Tracker po = perturb_observe(s, s.Voc() - 0.2, 0.2, 300);
        Tracker sc = scan_then_po(s, 1.0, 0.2, 300);
        std::printf("  P&O from Voc:        %.4f W at %.2f V (%.1f %% of global)\n", po.P, po.V,
                    100 * po.P / g.P);
        std::printf("  1 V scan, then P&O:  %.4f W at %.2f V (%.1f %% of global)\n\n", sc.P, sc.V,
                    100 * sc.P / g.P);
    }

    std::printf("== Power captured by P&O from Voc, %% of the global MPP ==\n");
    const std::vector<double> Gs = {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9};
    std::printf("%3s", "k");
    for (double G : Gs) std::printf(" %6.0f%%", 100 * G);
    std::printf("   G* exact  G* decoupled\n");
    for (int k = 1; k < kNs; k += 1) {
        std::printf("%3d", k);
        for (double G : Gs) {
            String s = shaded(c, k, G);
            double Pg = s.global().P;
            Tracker po = perturb_observe(s, s.Voc() - 0.2, 0.2, 300);
            std::printf(" %6.1f ", 100 * po.P / Pg);
        }
        // G* is where the two peaks are equal: below it the low-voltage peak
        // (shaded cells bypassed) is the global one and P&O from Voc misses it.
        auto lowWins = [&](double G) {
            auto pk = shaded(c, k, G).peaks(1500);
            return pk.size() > 1 && pk.front().P > pk.back().P;
        };
        // Decoupled estimate: low peak = (Ns - k) Pmp - k Vbypass Imp; high
        // peak = shaded cells at their own MPP current Ig with the sunlit
        // cells carrying Ig on their own curve.
        double Vb = -Pair{c.scaled(0.0), kBypass}.voltage(m.I);
        auto lowWinsEst = [&](double G) {
            MPP ms = cell_mpp(c.scaled(G));
            double Phigh = ms.I * (k * ms.V + (kNs - k) * c.voltage(ms.I));
            return (kNs - k) * m.P - k * Vb * m.I > Phigh;
        };
        double G1 = crossover(lowWins), G2 = crossover(lowWinsEst);
        if (G1 < 0) std::printf("   %8s", "< 0.02"); else std::printf("   %8.4f", G1);
        if (G2 < 0) std::printf("  %8s\n", "< 0.02"); else std::printf("  %8.4f\n", G2);
    }
    return 0;
}
