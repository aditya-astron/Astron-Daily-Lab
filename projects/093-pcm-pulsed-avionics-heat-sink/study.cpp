// Astron Built this AP
// Project 093 | Thermal analysis | Phase-change heat sink for a pulsed avionics load
// Author: Aditya (aditya-astron)
// Date: 2026-12-11 IST
//
// Sizing study: a 100 W, 15-minute pulse once per 95-minute orbit on top of a
// 5 W baseline. The base must stay at or below 32 C and the PCM must keep 15 %
// of its latent capacity unmelted at the end of the pulse. Find the lightest
// finned n-octadecane module that does it, compare with a plain aluminium
// block, and check the fin pitch the homogenised model assumes.
#include <cstdio>

#include "pcm.hpp"

using namespace pcm;

static const double T_LIMIT = 32.0;
static const double MELT_MAX = 0.85;  // latent reserve against load and property scatter

static Design baseline() {
    Design d;
    d.P_pulse = 100.0;
    d.C_base = 600.0;
    d.eps_area = 0.85 * 0.10;
    return d;
}

static OrbitStats run(Design d, const Pcm& p, const Metal& m, double tol = 1e-4) {
    Simulator s(d, p, m, 20.0);
    return s.periodic(tol);
}

static bool feasible(const OrbitStats& s, double phi) {
    return s.Tb_max <= T_LIMIT && (phi >= 1.0 || s.melt_max <= MELT_MAX);
}

// Thinnest slab meeting both constraints. Peak temperature and peak melt
// fraction both fall monotonically with thickness over the bracket, so
// bisection on thickness is enough.
static double min_thickness(Design d, const Pcm& p, const Metal& m, double lo, double hi) {
    d.thickness = hi;
    if (!feasible(run(d, p, m), d.phi)) return -1.0;
    while (hi - lo > 5e-5) {
        d.thickness = 0.5 * (lo + hi);
        (feasible(run(d, p, m), d.phi) ? hi : lo) = d.thickness;
    }
    return hi;
}

int main() {
    const Pcm p = octadecane();
    const Metal al = al6061();
    const Design base = baseline();

    std::printf("Load: %.0f W + %.0f W for %.0f s every %.0f s (orbit average %.2f W)\n",
                base.P_base, base.P_pulse, base.t_pulse, base.period, base.average_load());
    std::printf("Base limit %.1f C, PCM n-octadecane Tm %.1f C, L %.1f kJ/kg\n\n", T_LIMIT, p.Tm,
                p.L / 1e3);

    // --- 1. Neumann check (details in test_pcm) --------------------------
    {
        const Neumann nm(p, p.Tm + 20.0, p.Tm - 10.0);
        const double t = 3600.0, len = 0.2;
        std::printf("Neumann two-phase melt, Tw = Tm+20, Ti = Tm-10: lambda = %.6f, s(1 h) = %.4f mm\n",
                    nm.lambda, 1e3 * nm.front(t));
        for (int n : {200, 400, 800, 1600}) {
            Slab s(pure_medium(p), n, len, nm.Ti);
            const double dtmax = s.stable_dt(2.0 * p.ks / s.dx, 0.0);
            const int steps = static_cast<int>(std::ceil(t / (0.9 * dtmax)));
            const double dt = t / steps;
            for (int j = 0; j < steps; ++j)
                s.step(dt, (nm.Tw - s.T[0]) * 2.0 * s.k[0] / s.dx, 0.0);
            std::printf("  N = %4d  melted thickness %.4f mm  error %+.2e mm\n", n,
                        1e3 * s.melted_thickness(), 1e3 * (s.melted_thickness() - nm.front(t)));
        }
        std::printf("\n");
    }

    // --- 2. Plain aluminium block -----------------------------------------
    std::printf("Aluminium block only (phi = 1):\n");
    std::printf("  thickness   mass    Tb max   Tb min   Trad max  Trad min\n");
    for (double th : {0.003, 0.006, 0.012, 0.024}) {
        Design d = base;
        d.phi = 1.0;
        d.thickness = th;
        d.cells = 10;
        const OrbitStats s = run(d, p, al);
        std::printf("  %5.1f mm  %6.3f kg  %6.2f   %6.2f   %6.2f    %6.2f\n", 1e3 * th,
                    d.slab_mass(p, al), s.Tb_max, s.Tb_min, s.Tr_max, s.Tr_min);
    }
    Design dal = base;
    dal.phi = 1.0;
    dal.cells = 10;
    const double th_al = min_thickness(dal, p, al, 0.005, 0.08);
    dal.thickness = th_al;
    const double m_al = dal.slab_mass(p, al);
    std::printf("  needed for %.0f C: %.2f mm, %.3f kg\n\n", T_LIMIT, 1e3 * th_al, m_al);

    // --- 3. Fin fraction trade -------------------------------------------
    // The trade runs on 10 cells; the chosen design is re-run on 20 and 40.
    std::printf("Finned PCM module, thinnest slab meeting %.0f C and melt <= %.2f:\n", T_LIMIT, MELT_MAX);
    std::printf("  phi    k_eff   thickness   mass    PCM     melt swing   Tb min   latent swing\n");
    double best_mass = 1e9, best_phi = 0.0, best_th = 0.0;
    for (double phi : {0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30}) {
        Design d = base;
        d.phi = phi;
        d.cells = 10;
        const double th = min_thickness(d, p, al, 0.002, 0.04);
        if (th < 0.0) {
            std::printf("  %.3f  %5.2f   conduction-limited: no thickness up to 40 mm works\n", phi,
                        finned_medium(p, al, phi).ks);
            continue;
        }
        d.thickness = th;
        const OrbitStats s = run(d, p, al);
        const double m_pcm = d.area * th * (1.0 - phi) * p.rho;
        const double mass = d.slab_mass(p, al);
        std::printf("  %.3f  %5.2f   %6.2f mm  %6.3f kg  %5.3f kg  %4.2f-%4.2f   %6.2f   %5.1f kJ\n", phi,
                    finned_medium(p, al, phi).ks, 1e3 * th, mass, m_pcm, s.melt_min, s.melt_max,
                    s.Tb_min, (s.melt_max - s.melt_min) * m_pcm * p.L / 1e3);
        if (mass < best_mass) best_mass = mass, best_phi = phi, best_th = th;
    }
    std::printf("  lightest: phi = %.3f, %.2f mm, %.3f kg (%.1fx lighter than the %.3f kg block)\n\n",
                best_phi, 1e3 * best_th, best_mass, m_al / best_mass, m_al);

    // --- 4. Grid and energy checks at the chosen design -------------------
    {
        Design d = base;
        d.phi = best_phi;
        d.thickness = best_th;
        std::printf("Chosen design checks:\n");
        for (int n : {10, 20, 40}) {
            d.cells = n;
            Simulator s(d, p, al, 20.0);
            const OrbitStats st = s.periodic(1e-6);
            std::printf("  cells %2d  Tb max %.4f C  Tb min %.4f C  melt %.4f-%.4f  orbits %d  "
                        "energy closure %.1e\n",
                        n, st.Tb_max, st.Tb_min, st.melt_min, st.melt_max, st.orbits, st.energy_closure);
        }
        // First-cut hand estimate: during the pulse the radiator is still
        // rejecting about the orbit average, so latent storage must take
        // the rest of the pulse energy.
        const double E_hand = (base.P_base + base.P_pulse - base.average_load()) * base.t_pulse;
        std::printf("  hand estimate of latent duty (P_peak - P_avg) t_pulse = %.1f kJ -> %.3f kg PCM\n\n",
                    E_hand / 1e3, E_hand / p.L);
    }

    // --- 5. Fin pitch the parallel model needs ----------------------------
    // PCM between fins melts sideways from each fin wall. With the fin dT
    // above Tm and the PCM near Tm, the Neumann front melts a half-gap b in
    // t = b^2 / (4 lambda^2 al). Keeping that lag to a minute (1/15 of the
    // pulse) is what lets each cell track its fin, as the model assumes.
    {
        const double lag = 60.0;
        std::printf("Lateral melt lag across a half-gap b (fin dT above Tm, PCM at Tm):\n");
        std::printf("  dT     lambda    b melted in %.0f s\n", lag);
        for (double dT : {1.0, 2.0, 4.0}) {
            const Neumann nm(p, p.Tm + dT, p.Tm - 1e-9);
            std::printf("  %3.0f K  %.5f   %6.3f mm\n", dT, nm.lambda,
                        1e3 * 2.0 * nm.lambda * std::sqrt(nm.al * lag));
        }
        const Neumann n2(p, p.Tm + 2.0, p.Tm - 1e-9);
        const double b = 2.0 * n2.lambda * std::sqrt(n2.al * lag);
        // pitch = 2b + t_f and phi = t_f / pitch  ->  t_f = 2 b phi / (1 - phi)
        const double t_f = 2.0 * b * best_phi / (1.0 - best_phi);
        std::printf("  at dT = 2 K and phi = %.3f: pitch <= %.3f mm, fin/foil %.0f um\n", best_phi,
                    1e3 * (2.0 * b + t_f), 1e6 * t_f);
        const double b_hc = 1.6e-3;  // 3.2 mm (1/8 in) honeycomb cell
        std::printf("  a 3.2 mm honeycomb cell (half-gap %.1f mm) lags %.0f s at dT = 2 K\n",
                    1e3 * b_hc, b_hc * b_hc / (4.0 * n2.lambda * n2.lambda * n2.al));
    }
    return 0;
}
