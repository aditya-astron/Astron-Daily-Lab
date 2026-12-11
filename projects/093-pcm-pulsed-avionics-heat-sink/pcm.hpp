// Astron Built this AP
// Project 093 | Thermal analysis | Phase-change heat sink for a pulsed avionics load
// Author: Aditya (aditya-astron)
// Date: 2026-12-11 IST
//
// Enthalpy-method conduction through a finned PCM slab, the Neumann two-phase
// Stefan solution used to verify it, and the lumped base/radiator network the
// slab sits in.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

namespace pcm {

constexpr double SIGMA = 5.670374419e-8;
constexpr double KELVIN = 273.15;

struct Pcm {
    double Tm;      // melt temperature, C
    double L;       // latent heat, J/kg
    double rho;     // density, kg/m^3 (held constant: solid value)
    double cs, cl;  // specific heats, J/kg/K
    double ks, kl;  // conductivities, W/m/K
};

struct Metal {
    double rho, c, k;
};

// n-octadecane, Humphries and Griggs, NASA TP-1074 (1977).
inline Pcm octadecane() { return {28.2, 243.5e3, 814.0, 1934.0, 2196.0, 0.358, 0.152}; }
inline Metal al6061() { return {2700.0, 896.0, 167.0}; }

// Homogenised medium per unit volume. Enthalpy is zero for solid at Tm:
//   H = Cs (T - Tm)              T < Tm
//   H in [0, Lv]                 T = Tm, liquid fraction f = H / Lv
//   H = Lv + Cl (T - Tm)         T > Tm
// k is interpolated linearly in f through the mushy cell.
struct Medium {
    double Tm, Cs, Cl, Lv, ks, kl;

    double temperature(double H) const {
        if (H < 0.0) return Tm + H / Cs;
        if (H > Lv) return Tm + (H - Lv) / Cl;
        return Tm;
    }
    double liquid_fraction(double H) const {
        if (Lv <= 0.0) return H > 0.0 ? 1.0 : 0.0;
        return std::clamp(H / Lv, 0.0, 1.0);
    }
    double conductivity(double H) const { return ks + liquid_fraction(H) * (kl - ks); }
    double enthalpy(double T) const {
        return T < Tm ? Cs * (T - Tm) : Lv + Cl * (T - Tm);
    }
};

// Fins of volume fraction phi run across the slab (along x), so along the heat
// path the phases act in parallel: k = phi k_m + (1-phi) k_p. Valid when the
// fin pitch is small enough that each PCM cell sits near its fin temperature
// (lateral Biot << 1); see README for the pitch this implies.
inline Medium finned_medium(const Pcm& p, const Metal& m, double phi) {
    const double a = phi * m.rho * m.c, b = 1.0 - phi;
    return {p.Tm,
            a + b * p.rho * p.cs,
            a + b * p.rho * p.cl,
            b * p.rho * p.L,
            phi * m.k + b * p.ks,
            phi * m.k + b * p.kl};
}

inline Medium pure_medium(const Pcm& p) { return finned_medium(p, {0, 0, 0}, 0.0); }

// 1-D finite-volume slab, explicit in enthalpy. Explicit is fine here: the
// mushy cells have infinite apparent capacity, so the sensible capacities set
// the step, and every step conserves energy to round-off.
struct Slab {
    Medium m;
    int n;
    double dx;
    std::vector<double> H, T, k;
    std::vector<double> flux;  // interior face fluxes, scratch

    Slab(const Medium& med, int cells, double length, double T0)
        : m(med), n(cells), dx(length / cells), H(cells, med.enthalpy(T0)),
          T(cells), k(cells), flux(cells + 1) {
        refresh();
    }

    void refresh() {
        for (int i = 0; i < n; ++i) {
            T[i] = m.temperature(H[i]);
            k[i] = m.conductivity(H[i]);
        }
    }

    // Conductance per area from a boundary at x = 0 (or x = L) to the first
    // (last) cell centre, in series with an external resistance R (m^2 K/W).
    double left_conductance(double R) const { return 1.0 / (R + 0.5 * dx / k[0]); }
    double right_conductance(double R) const { return 1.0 / (R + 0.5 * dx / k[n - 1]); }

    // Largest stable step with boundary conductances gL, gR (per area).
    double stable_dt(double gL, double gR) const {
        const double kmax = std::max(m.ks, m.kl), cmin = std::min(m.Cs, m.Cl);
        const double gi = 2.0 * kmax / dx;  // two interior faces, harmonic mean <= kmax
        const double gb = std::max({gL, gR, 0.0}) + kmax / dx;
        return cmin * dx / std::max(gi, gb);
    }

    // Advance with prescribed boundary fluxes per area: qin enters at x = 0,
    // qout leaves at x = L.
    void step(double dt, double qin, double qout) {
        flux[0] = qin;
        flux[n] = qout;
        for (int i = 1; i < n; ++i) {
            const double kf = 2.0 * k[i - 1] * k[i] / (k[i - 1] + k[i]);
            flux[i] = kf * (T[i - 1] - T[i]) / dx;
        }
        const double r = dt / dx;
        for (int i = 0; i < n; ++i) H[i] += r * (flux[i] - flux[i + 1]);
        refresh();
    }

    double energy() const {  // J per area, relative to solid at Tm
        double s = 0.0;
        for (double h : H) s += h;
        return s * dx;
    }
    double melted_thickness() const {
        double s = 0.0;
        for (double h : H) s += m.liquid_fraction(h);
        return s * dx;
    }
};

// ---------------------------------------------------------------- Neumann --
// Two-phase melting of a half-space initially solid at Ti < Tm with the face
// held at Tw > Tm. Front s(t) = 2 lambda sqrt(al t), lambda from
//   Stl / (e^{l^2} erf l) - Sts / (nu e^{nu^2 l^2} erfc(nu l)) = l sqrt(pi)
// with Stl = cl (Tw - Tm)/L, Sts = cs (Tm - Ti)/L, nu = sqrt(al/as).
struct Neumann {
    double Tw, Ti, Tm, al, as, lambda;

    Neumann(const Pcm& p, double Tw_, double Ti_) : Tw(Tw_), Ti(Ti_), Tm(p.Tm) {
        al = p.kl / (p.rho * p.cl);
        as = p.ks / (p.rho * p.cs);
        const double Stl = p.cl * (Tw - Tm) / p.L, Sts = p.cs * (Tm - Ti) / p.L;
        lambda = solve(Stl, Sts, std::sqrt(al / as));
    }

    static double residual(double l, double Stl, double Sts, double nu) {
        return Stl / (std::exp(l * l) * std::erf(l)) -
               Sts / (nu * std::exp(nu * nu * l * l) * std::erfc(nu * l)) -
               l * std::sqrt(M_PI);
    }
    // Residual falls monotonically from +inf at l -> 0, so bisection is safe.
    static double solve(double Stl, double Sts, double nu) {
        double lo = 1e-12, hi = 1.0;
        while (residual(hi, Stl, Sts, nu) > 0.0) hi *= 2.0;
        for (int it = 0; it < 200 && hi - lo > 1e-15; ++it) {
            const double mid = 0.5 * (lo + hi);
            (residual(mid, Stl, Sts, nu) > 0.0 ? lo : hi) = mid;
        }
        return 0.5 * (lo + hi);
    }

    double front(double t) const { return 2.0 * lambda * std::sqrt(al * t); }
    double temperature(double x, double t) const {
        if (x < front(t))
            return Tw - (Tw - Tm) * std::erf(x / (2.0 * std::sqrt(al * t))) / std::erf(lambda);
        const double nu = std::sqrt(al / as);
        return Ti + (Tm - Ti) * std::erfc(x / (2.0 * std::sqrt(as * t))) / std::erfc(nu * lambda);
    }
};

// ---------------------------------------------------------- Box network ----
// Electronics/base plate node -> contact -> finned PCM slab -> link ->
// radiator node -> space. Load is a duty-cycled pulse once per orbit.
struct Design {
    // load
    double P_base = 5.0;     // W, continuous
    double P_pulse = 50.0;   // W, added during the pulse
    double t_pulse = 900.0;  // s per orbit
    double period = 5700.0;  // s
    // nodes and links
    double area = 0.04;      // m^2 slab footprint (200 x 200 mm)
    double C_base = 1350.0;  // J/K electronics + base plate
    double R_contact = 5e-4; // m^2 K/W base to slab (interface filler)
    double G_link = 1.5;     // W/K slab top to radiator
    double C_rad = 360.0;    // J/K radiator panel
    double eps_area = 0.85 * 0.075;  // emissivity x radiator area, m^2
    double Q_abs = 10.0;     // W, orbit-average absorbed environment load
    // slab
    double thickness = 0.02; // m
    double phi = 0.1;        // fin volume fraction
    int cells = 20;

    // Exact average of the load over [t, t+dt], so pulse energy is exact for
    // any step size.
    double load(double t, double dt) const {
        const double a = std::fmod(t, period), b = a + dt;
        double on = std::max(0.0, std::min(b, t_pulse) - a);
        if (b > period) on += std::min(b - period, t_pulse);
        return P_base + P_pulse * on / dt;
    }
    double average_load() const { return P_base + P_pulse * t_pulse / period; }
    double slab_mass(const Pcm& p, const Metal& m) const {
        return area * thickness * (phi * m.rho + (1.0 - phi) * p.rho);
    }
};

struct OrbitStats {
    double Tb_max, Tb_min, Tr_max, Tr_min;
    double melt_max, melt_min;     // melted fraction of PCM volume
    double energy_closure;         // (in - out - dU) / in over the orbit
    double drift;                  // |Tb(start) - Tb(start of previous orbit)|
    int orbits;
};

struct Simulator {
    Design d;
    Medium med;
    Slab slab;
    double Tb, Tr, dt;
    int steps_per_orbit;

    // cfl scales the step below the explicit stability limit.
    Simulator(const Design& des, const Pcm& p, const Metal& m, double T0, double cfl = 0.9)
        : d(des), med(finned_medium(p, m, des.phi)), slab(med, des.cells, des.thickness, T0),
          Tb(T0), Tr(T0) {
        // Worst-case conductances for the step limit.
        const double kmax = std::max(med.ks, med.kl);
        const double gL = 1.0 / (d.R_contact + 0.5 * slab.dx / kmax);
        const double gR = 1.0 / (d.area / d.G_link + 0.5 * slab.dx / kmax);
        double lim = slab.stable_dt(gL, gR);
        lim = std::min(lim, d.C_base / (gL * d.area));
        const double Trmax = 150.0 + KELVIN;  // generous bound for the T^4 term
        lim = std::min(lim, d.C_rad / (gR * d.area + 4.0 * SIGMA * d.eps_area * std::pow(Trmax, 3)));
        steps_per_orbit = static_cast<int>(std::ceil(d.period / (cfl * lim)));
        dt = d.period / steps_per_orbit;
    }

    double internal_energy() const {
        return d.C_base * Tb + d.C_rad * Tr + slab.energy() * d.area;
    }
    double melt_fraction() const {
        double s = 0.0;
        for (double h : slab.H) s += med.liquid_fraction(h);
        return s / slab.n;
    }

    // One orbit; returns its statistics.
    OrbitStats orbit(double t0) {
        OrbitStats s{-1e9, 1e9, -1e9, 1e9, 0.0, 1.0, 0.0, 0.0, 0};
        const double U0 = internal_energy();
        double Ein = 0.0, Eout = 0.0;
        for (int j = 0; j < steps_per_orbit; ++j) {
            const double t = t0 + j * dt;
            const double P = d.load(t, dt);
            const double qin = (Tb - slab.T[0]) * slab.left_conductance(d.R_contact);
            const double qout =
                (slab.T[slab.n - 1] - Tr) * slab.right_conductance(d.area / d.G_link);
            const double Qrad = SIGMA * d.eps_area * std::pow(Tr + KELVIN, 4);
            Tb += dt / d.C_base * (P - qin * d.area);
            Tr += dt / d.C_rad * (qout * d.area + d.Q_abs - Qrad);
            slab.step(dt, qin, qout);
            Ein += (P + d.Q_abs) * dt;
            Eout += Qrad * dt;
            s.Tb_max = std::max(s.Tb_max, Tb);
            s.Tb_min = std::min(s.Tb_min, Tb);
            s.Tr_max = std::max(s.Tr_max, Tr);
            s.Tr_min = std::min(s.Tr_min, Tr);
            const double f = melt_fraction();
            s.melt_max = std::max(s.melt_max, f);
            s.melt_min = std::min(s.melt_min, f);
        }
        s.energy_closure = (Ein - Eout - (internal_energy() - U0)) / Ein;
        return s;
    }

    // Repeat orbits until the start-of-orbit base temperature and the peak
    // both repeat to tol.
    OrbitStats periodic(double tol = 1e-5, int max_orbits = 400) {
        OrbitStats prev{}, cur{};
        double Tb_start = Tb;
        for (int k = 0; k < max_orbits; ++k) {
            cur = orbit(k * d.period);
            cur.drift = std::fabs(Tb - Tb_start);
            cur.orbits = k + 1;
            if (k > 0 && cur.drift < tol && std::fabs(cur.Tb_max - prev.Tb_max) < tol) break;
            Tb_start = Tb;
            prev = cur;
        }
        return cur;
    }
};

}  // namespace pcm
