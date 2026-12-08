// Astron Built this AP
// Project 087 | Thermal analysis / Analog habitat systems | Lunar regolith thermal model and habitat cover sizing
// Author: Aditya (aditya-astron)
// Date: 2026-12-08 IST
//
// One-dimensional heat conduction in lunar regolith with the Hayne et al.
// (2017, JGR Planets 122) property model:
//   rho(z) = rho_d - (rho_d - rho_s) exp(-z/H)
//   kc(z)  = k_d - (k_d - k_s) (rho_d - rho(z)) / (rho_d - rho_s)
//   k(z,T) = kc(z) [1 + chi (T/350)^3]          (radiative transfer in pores)
//   cp(T)  = c0 + c1 T + c2 T^2 + c3 T^3 + c4 T^4
//
// Because k separates into kc(z) g(T), the Kirchhoff variable
//   G(T) = integral g dT = T + chi T^4 / (4 * 350^3)
// makes the flux linear: q = -kc(z) dG/dz. The finite-volume flux is written
// directly in G, and the stored energy uses the exact enthalpy
// H(T) = integral cp dT, so the discrete scheme conserves energy exactly and
// the periodic state obeys an exact identity on the time-mean of G
// (see periodic_identity below). Time stepping is BDF2 with a Newton solve
// of the tridiagonal system each step.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

namespace regolith {

constexpr double kSigma = 5.670374419e-8;     // W m^-2 K^-4
constexpr double kPi = 3.14159265358979323846;
constexpr double kSolar = 1361.0;             // W m^-2 at 1 AU
constexpr double kLunation = 29.530589 * 86400.0;  // synodic period, s

struct Properties {
    double rho_s = 1100.0, rho_d = 1800.0;    // kg m^-3, surface and depth
    double H = 0.06;                          // m, density e-folding scale
    double k_s = 7.4e-4, k_d = 3.4e-3;        // W m^-1 K^-1, contact conductivity
    double chi = 2.7;                         // radiative conductivity parameter
    // Hemingway et al. (1981) fit as tabulated by Hayne et al. (2017).
    double c[5] = {-3.6125, 2.7431, 2.3616e-3, -1.2340e-5, 8.9093e-9};
    double emissivity = 0.95;
    double A0 = 0.12, a_alb = 0.06, b_alb = 0.25;   // albedo vs incidence angle

    double rho(double z) const { return rho_d - (rho_d - rho_s) * std::exp(-z / H); }
    double kc(double z) const {
        if (rho_d == rho_s) return k_d;
        return k_d - (k_d - k_s) * (rho_d - rho(z)) / (rho_d - rho_s);
    }
    // Exact integral of rho from a to b (mass per unit area).
    double mass(double a, double b) const {
        return rho_d * (b - a) - (rho_d - rho_s) * H * (std::exp(-a / H) - std::exp(-b / H));
    }
    double cp(double T) const { return c[0] + T * (c[1] + T * (c[2] + T * (c[3] + T * c[4]))); }
    double enthalpy(double T) const {
        return T * (c[0] + T * (c[1] / 2 + T * (c[2] / 3 + T * (c[3] / 4 + T * c[4] / 5))));
    }
    double g(double T) const { double x = T / 350.0; return 1.0 + chi * x * x * x; }
    double G(double T) const { return T + chi * T * T * T * T / (4.0 * 350.0 * 350.0 * 350.0); }
    double Ginv(double y) const {
        double T = y;  // G(T) >= T, so T = y is an upper bound; Newton is monotone from above
        for (int it = 0; it < 60; ++it) {
            double dT = (G(T) - y) / g(T);
            T -= dT;
            if (std::fabs(dT) < 1e-13 * T) break;
        }
        return T;
    }
    double albedo(double inc) const {
        return A0 + a_alb * std::pow(inc / (kPi / 4), 3) + b_alb * std::pow(inc / (kPi / 2), 8);
    }
    // Absorbed solar flux for incidence angle with cos(inc) = mu.
    double absorbed(double mu) const {
        if (mu <= 0.0) return 0.0;
        return kSolar * (1.0 - albedo(std::acos(std::min(mu, 1.0)))) * mu;
    }

    // Uniform material (no density profile): used for verification and for
    // a compacted cover.
    static Properties uniform(double rho, double k, double chi) {
        Properties p;
        p.rho_s = p.rho_d = rho;
        p.k_s = p.k_d = k;
        p.chi = chi;
        return p;
    }
};

// Geometric grid: first spacing dz0, growth factor r, down to depth L.
inline std::vector<double> make_grid(double dz0, double r, double L) {
    std::vector<double> z{0.0};
    double dz = dz0;
    while (z.back() + dz < L * (1 - 1e-12)) { z.push_back(z.back() + dz); dz *= r; }
    if (L - z.back() < 0.5 * dz / r && z.size() > 1) z.back() = L; else z.push_back(L);
    return z;
}

struct Column {
    enum class Top { Radiative, Dirichlet };
    enum class Bottom { Flux, Dirichlet };

    Properties p;
    std::vector<double> z;          // node depths, z[0] = 0
    std::vector<double> m;          // control-volume mass per area, kg m^-2
    std::vector<double> K;          // interface conductance kc(z_mid)/h, size n-1
    Top top = Top::Radiative;
    Bottom bottom = Bottom::Flux;
    double q_bottom = 0.018;        // W m^-2 upward geothermal flux (Flux bottom)
    double T_bottom = 293.15;       // K (Dirichlet bottom)
    std::function<double(double)> solar;    // absorbed flux vs time
    std::function<double(double)> T_top;    // Dirichlet top vs time
    bool steady = false;            // drop the storage term (steady solve)

    std::vector<double> T, T_prev;  // current and previous time level
    double t = 0.0;
    bool have_prev = false;         // BDF2 needs two levels

    Column(const Properties& props, std::vector<double> nodes) : p(props), z(std::move(nodes)) {
        const size_t n = z.size();
        m.assign(n, 0.0);
        K.assign(n - 1, 0.0);
        for (size_t i = 0; i + 1 < n; ++i) {
            double h = z[i + 1] - z[i], zm = 0.5 * (z[i] + z[i + 1]);
            K[i] = p.kc(zm) / h;
            m[i] += p.mass(z[i], zm);
            m[i + 1] += p.mass(zm, z[i + 1]);
        }
        T.assign(n, 250.0);
    }

    size_t n() const { return z.size(); }

    double surface_source(double time, double T0) const {
        return solar(time) - p.emissivity * kSigma * T0 * T0 * T0 * T0;
    }

    // Downward conductive flux across interface i (between nodes i and i+1).
    double flux(size_t i, const std::vector<double>& Tv) const {
        return K[i] * (p.G(Tv[i]) - p.G(Tv[i + 1]));
    }

    // Sum of 1/K from the surface to each node: Kirchhoff "resistance" R(z_i).
    std::vector<double> resistance() const {
        std::vector<double> R(n(), 0.0);
        for (size_t i = 0; i + 1 < n(); ++i) R[i + 1] = R[i] + 1.0 / K[i];
        return R;
    }

    // Advance one step of size dt (BDF2 once a previous level exists).
    void step(double dt) {
        const size_t N = n();
        const double tn = t + dt;
        const bool bdf2 = have_prev && !steady;
        std::vector<double> Tn = T, Tnm1 = have_prev ? T_prev : T;
        std::vector<double> Hn(N), Hnm1(N);
        for (size_t i = 0; i < N; ++i) { Hn[i] = p.enthalpy(Tn[i]); Hnm1[i] = p.enthalpy(Tnm1[i]); }

        const bool top_fixed = top == Top::Dirichlet, bot_fixed = bottom == Bottom::Dirichlet;
        if (top_fixed) T[0] = T_top(tn);
        if (bot_fixed) T[N - 1] = T_bottom;

        std::vector<double> a(N), b(N), c(N), r(N), Gv(N), gv(N);
        for (int iter = 0; iter < 50; ++iter) {
            for (size_t i = 0; i < N; ++i) { Gv[i] = p.G(T[i]); gv[i] = p.g(T[i]); }
            for (size_t i = 0; i < N; ++i) {
                double store = 0.0, dstore = 0.0;
                if (!steady) {
                    if (bdf2) {
                        store = m[i] * (1.5 * p.enthalpy(T[i]) - 2.0 * Hn[i] + 0.5 * Hnm1[i]) / dt;
                        dstore = 1.5 * m[i] * p.cp(T[i]) / dt;
                    } else {
                        store = m[i] * (p.enthalpy(T[i]) - Hn[i]) / dt;
                        dstore = m[i] * p.cp(T[i]) / dt;
                    }
                }
                double inflow = 0.0, diag = dstore;
                a[i] = c[i] = 0.0;
                if (i > 0) { inflow += K[i - 1] * (Gv[i - 1] - Gv[i]); diag += K[i - 1] * gv[i]; a[i] = -K[i - 1] * gv[i - 1]; }
                if (i + 1 < N) { inflow += K[i] * (Gv[i + 1] - Gv[i]); diag += K[i] * gv[i]; c[i] = -K[i] * gv[i + 1]; }
                if (i == 0 && !top_fixed) {
                    inflow += surface_source(tn, T[0]);
                    diag += 4.0 * p.emissivity * kSigma * T[0] * T[0] * T[0];
                }
                if (i == N - 1 && !bot_fixed) inflow += q_bottom;
                r[i] = store - inflow;
                b[i] = diag;
            }
            if (top_fixed) { b[0] = 1; c[0] = 0; r[0] = 0; }
            if (bot_fixed) { b[N - 1] = 1; a[N - 1] = 0; r[N - 1] = 0; }
            // Thomas algorithm for J dT = -r
            std::vector<double> cp_(N), dp(N);
            cp_[0] = c[0] / b[0]; dp[0] = -r[0] / b[0];
            for (size_t i = 1; i < N; ++i) {
                double den = b[i] - a[i] * cp_[i - 1];
                cp_[i] = c[i] / den;
                dp[i] = (-r[i] - a[i] * dp[i - 1]) / den;
            }
            double dmax = 0.0;
            for (size_t k = N; k-- > 0;) {
                double d = dp[k] - (k + 1 < N ? cp_[k] * dp[k + 1] : 0.0);
                dp[k] = d;
                T[k] += d;
                dmax = std::max(dmax, std::fabs(d));
            }
            if (dmax < 1e-11) break;
            if (iter == 49) throw std::runtime_error("Newton did not converge");
        }
        T_prev = Tn;
        have_prev = true;
        t = tn;
    }
};

// Statistics accumulated over one period (means over the step levels t^{n+1}).
struct PeriodStats {
    std::vector<double> Tmin, Tmax, Tmean, Gmean;
    double absorbed = 0, emitted = 0;    // mean surface fluxes, W m^-2
    double q_bottom_down = 0;            // mean downward flux into the bottom node
    double q_bottom_min = 1e30, q_bottom_max = -1e30;
    std::vector<double> T_start, T_end;
};

inline PeriodStats run_period(Column& col, double period, int steps) {
    const size_t N = col.n();
    PeriodStats s;
    s.Tmin.assign(N, 1e30); s.Tmax.assign(N, -1e30); s.Tmean.assign(N, 0); s.Gmean.assign(N, 0);
    s.T_start = col.T;
    const double dt = period / steps;
    for (int k = 0; k < steps; ++k) {
        col.step(dt);
        for (size_t i = 0; i < N; ++i) {
            s.Tmin[i] = std::min(s.Tmin[i], col.T[i]);
            s.Tmax[i] = std::max(s.Tmax[i], col.T[i]);
            s.Tmean[i] += col.T[i] / steps;
            s.Gmean[i] += col.p.G(col.T[i]) / steps;
        }
        if (col.top == Column::Top::Radiative) {
            double T0 = col.T[0];
            s.absorbed += col.solar(col.t) / steps;
            s.emitted += col.p.emissivity * kSigma * T0 * T0 * T0 * T0 / steps;
        }
        double qb = col.flux(N - 2, col.T);
        s.q_bottom_down += qb / steps;
        s.q_bottom_min = std::min(s.q_bottom_min, qb);
        s.q_bottom_max = std::max(s.q_bottom_max, qb);
    }
    s.T_end = col.T;
    return s;
}

// In a periodic state every node's energy returns to its start, so the mean
// conductive flux is the same across every interface. With q = K (G_i - G_i+1)
// that gives the exact identity <G_i> = <G_0> - q_mean * R(z_i).
// For a flux bottom, q_mean = -q_geo; for a Dirichlet bottom,
// q_mean = (<G_0> - G(T_b)) / R(z_N).
inline std::vector<double> identity_target(const Column& col, const PeriodStats& s) {
    auto R = col.resistance();
    double q = col.bottom == Column::Bottom::Flux
                   ? -col.q_bottom
                   : (s.Gmean[0] - col.p.G(col.T_bottom)) / R.back();
    std::vector<double> tgt(col.n());
    for (size_t i = 0; i < col.n(); ++i) tgt[i] = s.Gmean[0] - q * R[i];
    return tgt;
}

struct SpinUpResult { PeriodStats stats; int periods; double last_change; };

// Drive the column to its periodic state. The deep layers have time constants
// of hundreds of lunations, so after each period the profile is nudged so the
// per-node mean of G satisfies the identity above. At the fixed point the
// nudge is zero, so it changes the convergence rate and not the answer.
inline SpinUpResult spin_up(Column& col, double period, int steps, double tol = 1e-6,
                            int max_periods = 3000) {
    PeriodStats s;
    for (int k = 1; k <= max_periods; ++k) {
        s = run_period(col, period, steps);
        double change = 0.0;
        for (size_t i = 0; i < col.n(); ++i)
            change = std::max(change, std::fabs(s.T_end[i] - s.T_start[i]));
        auto tgt = identity_target(col, s);
        double nudge_max = 0.0;
        for (size_t i = 1; i < col.n(); ++i) {
            if (col.bottom == Column::Bottom::Dirichlet && i == col.n() - 1) continue;
            double dT = (tgt[i] - s.Gmean[i]) / col.p.g(s.Tmean[i]);
            nudge_max = std::max(nudge_max, std::fabs(dT));
            col.T[i] += dT;
            col.T_prev[i] += dT;
        }
        if (change < tol && nudge_max < tol) return {s, k, change};
    }
    throw std::runtime_error("periodic state not reached");
}

// Equatorial-plane geometry with zero obliquity (the Moon's is 1.5 deg):
// cos(incidence) = cos(lat) cos(hour angle), local noon at t = 0.
inline std::function<double(double)> solar_at_latitude(const Properties& p, double lat_rad,
                                                       double period = kLunation) {
    return [p, lat_rad, period](double t) {
        return p.absorbed(std::cos(lat_rad) * std::cos(2 * kPi * t / period));
    };
}

}  // namespace regolith
