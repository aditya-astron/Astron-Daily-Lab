// Astron Built this AP
// Project 093 | Thermal analysis | Phase-change heat sink for a pulsed avionics load
// Author: Aditya (aditya-astron)
// Date: 2026-12-11 IST
//
// Verification of the enthalpy solver and the box network against closed
// forms, an independent integrator and exact conservation.
#include <cstdio>
#include <cstdlib>

#include "pcm.hpp"

using namespace pcm;

static int failures = 0;

static void check(bool ok, const char* what, double value) {
    std::printf("[%s] %-62s %.6g\n", ok ? "PASS" : "FAIL", what, value);
    if (!ok) ++failures;
}

// Run a Dirichlet-face slab for time t and return it.
static Slab dirichlet_run(const Pcm& p, double Tw, double Ti, int n, double len, double t) {
    Slab s(pure_medium(p), n, len, Ti);
    const int steps = static_cast<int>(std::ceil(t / (0.9 * s.stable_dt(2.0 * p.ks / s.dx, 0.0))));
    const double dt = t / steps;
    for (int j = 0; j < steps; ++j) s.step(dt, (Tw - s.T[0]) * 2.0 * s.k[0] / s.dx, 0.0);
    return s;
}

int main() {
    const Pcm p = octadecane();
    const Metal al = al6061();

    // 1. Enthalpy/temperature inversion, including the finned and all-metal media.
    {
        double worst = 0.0;
        for (double phi : {0.0, 0.07, 1.0}) {
            const Medium m = finned_medium(p, al, phi);
            for (double T = -40.0; T <= 90.0; T += 0.37)
                worst = std::max(worst, std::fabs(m.temperature(m.enthalpy(T)) - T));
        }
        check(worst < 1e-12, "T(H(T)) = T for phi = 0, 0.07, 1 (max error, K)", worst);
        const Medium m = finned_medium(p, al, 0.1);
        const double k_hand = 0.1 * 167.0 + 0.9 * 0.358;
        check(std::fabs(m.ks - k_hand) < 1e-12, "parallel k_eff at phi = 0.1 vs hand 17.0222", m.ks);
    }

    // 2. One-phase Stefan numbers vs the tabulated lambda e^{l^2} erf(l) = St/sqrt(pi).
    {
        const double table[][2] = {{0.1, 0.2200}, {0.5, 0.4648}, {1.0, 0.6201}};
        double worst = 0.0;
        for (const auto& row : table)
            worst = std::max(worst, std::fabs(Neumann::solve(row[0], 0.0, 1.0) - row[1]));
        check(worst < 6e-5, "one-phase lambda for St 0.1/0.5/1.0 vs table (max dev)", worst);
    }

    // 3. Two-phase Neumann solution satisfies the Stefan condition when
    //    differentiated numerically (independent of the lambda equation).
    {
        const Neumann nm(p, p.Tm + 20.0, p.Tm - 10.0);
        const double t = 3600.0, s = nm.front(t), h = 1e-7;
        const double gl = (nm.temperature(s - h, t) - nm.temperature(s - 2 * h, t)) / h;
        const double gs = (nm.temperature(s + 2 * h, t) - nm.temperature(s + h, t)) / h;
        const double lhs = p.rho * p.L * nm.lambda * std::sqrt(nm.al / t);
        const double rhs = -p.kl * gl + p.ks * gs;
        check(std::fabs(lhs - rhs) / lhs < 2e-4, "Stefan condition rho L ds/dt = flux jump (rel)",
              std::fabs(lhs - rhs) / lhs);
        check(std::fabs(nm.temperature(s * (1 - 1e-12), t) - p.Tm) < 1e-6 &&
                  std::fabs(nm.temperature(s * (1 + 1e-12), t) - p.Tm) < 1e-6,
              "both phases at Tm at the front", nm.temperature(s, t));
    }

    // 4. Enthalpy solver vs Neumann: melted thickness and profile, first order.
    {
        const Neumann nm(p, p.Tm + 20.0, p.Tm - 10.0);
        const double t = 3600.0, len = 0.2;
        double prev = 0.0, prof = 0.0;
        bool halving = true;
        for (int n : {200, 400, 800, 1600}) {
            const Slab s = dirichlet_run(p, nm.Tw, nm.Ti, n, len, t);
            const double e = std::fabs(s.melted_thickness() - nm.front(t));
            if (prev > 0.0) halving = halving && e < 0.65 * prev;
            prev = e;
            if (n == 1600) {
                for (int i = 0; i < n; ++i) {
                    const double x = (i + 0.5) * s.dx;
                    if (std::fabs(x - nm.front(t)) > 3 * s.dx)  // skip the cells holding the front
                        prof = std::max(prof, std::fabs(s.T[i] - nm.temperature(x, t)));
                }
            }
        }
        check(halving, "melted-thickness error falls ~2x per refinement", 0.0);
        check(prev < 3e-5, "melted thickness at N = 1600 vs Neumann (m)", prev);
        check(prof < 0.05, "temperature profile away from front, N = 1600 (K)", prof);
    }

    // 5. No phase change: constant flux into a semi-infinite solid,
    //    T(0,t) = Ti + 2 q sqrt(t / (pi k rho c)).
    {
        Pcm solid = p;
        solid.Tm = 1e4;
        const double q = 2000.0, t = 600.0, Ti = 0.0;
        Slab s(pure_medium(solid), 800, 0.1, Ti);
        const double dt0 = s.stable_dt(0.0, 0.0);
        const int steps = static_cast<int>(std::ceil(t / (0.9 * dt0)));
        const double dt = t / steps;
        double Ein = 0.0;
        const double E0 = s.energy();
        for (int j = 0; j < steps; ++j) {
            s.step(dt, q, 0.0);
            Ein += q * dt;
        }
        const double Ts = s.T[0] + q * 0.5 * s.dx / s.k[0];
        const double exact = Ti + 2.0 * q * std::sqrt(t / (M_PI * solid.ks * solid.rho * solid.cs));
        check(std::fabs(Ts - exact) < 0.02, "constant-flux surface temperature vs erfc solution (K)",
              std::fabs(Ts - exact));
        // H is stored relative to the (far) melt point, so round-off is ~1e-16
        // of 1.6e10 J/m^3 per cell rather than of the stored change.
        check(std::fabs(s.energy() - E0 - Ein) / Ein < 1e-10, "slab energy = integrated face flux (rel)",
              std::fabs(s.energy() - E0 - Ein) / Ein);
    }

    // 6. Load averaging gives exact pulse energy for any step size.
    {
        Design d;
        double worst = 0.0;
        for (int n : {7, 1000, 4567}) {
            const double dt = d.period / n;
            double E = 0.0;
            for (int j = 0; j < n; ++j) E += d.load(3 * d.period + j * dt, dt) * dt;
            worst = std::max(worst, std::fabs(E / d.period - d.average_load()));
        }
        check(worst < 1e-10, "orbit-averaged load exact for 7/1000/4567 steps (W)", worst);
    }

    // 7. One-cell aluminium slab is exactly a three-node network; compare the
    //    simulator with an independent RK4 integration of that network.
    {
        Design d;
        d.P_pulse = 100.0;
        d.C_base = 600.0;
        d.eps_area = 0.085;
        d.phi = 1.0;
        d.thickness = 0.01;
        d.cells = 1;
        OrbitStats st[2];
        for (int k = 0; k < 2; ++k) {
            Simulator sim(d, p, al, 20.0, k == 0 ? 0.9 : 0.225);
            st[k] = sim.periodic(1e-9);
        }

        const double Cs = d.area * d.thickness * al.rho * al.c;
        const double R1 = (d.R_contact + 0.5 * d.thickness / al.k) / d.area;
        const double R2 = 0.5 * d.thickness / (al.k * d.area) + 1.0 / d.G_link;
        // Load held over each step (steps never straddle a switch).
        auto rhs = [&](double P, const double* y, double* f) {
            const double q1 = (y[0] - y[1]) / R1, q2 = (y[1] - y[2]) / R2;
            f[0] = (P - q1) / d.C_base;
            f[1] = (q1 - q2) / Cs;
            f[2] = (q2 + d.Q_abs - SIGMA * d.eps_area * std::pow(y[2] + KELVIN, 4)) / d.C_rad;
        };
        double y[3] = {20.0, 20.0, 20.0}, k1[3], k2[3], k3[3], k4[3], yt[3];
        const double h = 0.25;  // divides both the pulse and the orbit
        double peak = 0.0;
        const int orbits = 60, per = static_cast<int>(d.period / h);
        for (int o = 0; o < orbits; ++o) {
            peak = -1e9;
            for (int j = 0; j < per; ++j) {
                const double P = d.P_base + (j * h < d.t_pulse ? d.P_pulse : 0.0);
                rhs(P, y, k1);
                for (int i = 0; i < 3; ++i) yt[i] = y[i] + 0.5 * h * k1[i];
                rhs(P, yt, k2);
                for (int i = 0; i < 3; ++i) yt[i] = y[i] + 0.5 * h * k2[i];
                rhs(P, yt, k3);
                for (int i = 0; i < 3; ++i) yt[i] = y[i] + h * k3[i];
                rhs(P, yt, k4);
                for (int i = 0; i < 3; ++i) y[i] += h / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
                peak = std::max(peak, y[0]);
            }
        }
        // Explicit Euler is first order in time: quartering the step should
        // cut the error about 4x.
        const double e0 = std::fabs(st[0].Tb_max - peak), e1 = std::fabs(st[1].Tb_max - peak);
        check(e0 < 0.03, "one-cell network peak vs RK4, step at 0.9 of limit (K)", e0);
        check(e1 < 0.3 * e0, "same at 0.225 of limit, first-order drop (K)", e1);
        check(std::fabs(st[0].energy_closure) < 1e-10, "periodic orbit energy closure (rel)",
              std::fabs(st[0].energy_closure));
    }

    // 8. Finned PCM design: energy closure and grid convergence of the peak.
    {
        Design d;
        d.P_pulse = 100.0;
        d.C_base = 600.0;
        d.eps_area = 0.085;
        d.phi = 0.05;
        d.thickness = 0.0075;
        double Tb[2];
        int idx = 0;
        for (int n : {10, 20}) {
            d.cells = n;
            Simulator sim(d, p, al, 20.0);
            const OrbitStats st = sim.periodic(1e-6);
            Tb[idx++] = st.Tb_max;
            check(std::fabs(st.energy_closure) < 1e-9, "finned PCM periodic energy closure (rel)",
                  std::fabs(st.energy_closure));
        }
        check(std::fabs(Tb[0] - Tb[1]) < 0.05, "peak base temperature, 10 vs 20 cells (K)",
              std::fabs(Tb[0] - Tb[1]));
        check(Tb[1] < 32.0 && Tb[1] > p.Tm, "peak held between Tm and the 32 C limit", Tb[1]);
    }

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASSED", failures,
                failures == 1 ? "" : "s");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
