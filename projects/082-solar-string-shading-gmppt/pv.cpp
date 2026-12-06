// Astron Built this AP
// Project 082 | Spacecraft power systems | Partially shaded solar string and global MPPT
// Author: Aditya (aditya-astron)
// Date: 2026-12-06 IST
//
// Single-diode model
//     I = Iph - I0 [exp((V + I Rs)/a) - 1] - (V + I Rs)/Rsh
// solved explicitly with Lambert W (Jain and Kapoor 2004):
//     I(V) = (Rsh (Iph + I0) - V)/(Rs + Rsh) - (a/Rs) W(theta)
//     theta = Rs Rsh I0 / (a (Rs + Rsh)) exp(Rsh (Rs (Iph + I0) + V) / (a (Rs + Rsh)))
//     V(I) = Rsh (Iph + I0 - I) - I Rs - a W(psi)
//     psi   = (I0 Rsh / a) exp(Rsh (Iph + I0 - I) / a)
// psi reaches exp(1e4) for a kilo-ohm shunt, so W is always taken from ln of
// its argument. In V(I) the two leading terms are ~Rsh Iph (kV) and cancel to
// a few volts; using a W = Rsh (Iph + I0 - I) + a ln(I0 Rsh / a) - a ln W
// removes that cancellation:
//     V(I) = a (ln W - ln(I0 Rsh / a)) - I Rs
#include "pv.h"

#include <algorithm>
#include <stdexcept>

namespace pv {

double lambertw_log(double L) {
    // g(u) = u + e^u - L is increasing and convex, so Newton from any start
    // lands right of the root after one step and then decreases monotonically.
    double u = (L > 1.0) ? std::log(L - std::log(L)) : L - std::exp(std::min(L, 1.0));
    for (int it = 0; it < 100; ++it) {
        double e = std::exp(u);
        double du = (u + e - L) / (1.0 + e);
        u -= du;
        if (std::fabs(du) <= 2e-16 * std::max(1.0, std::fabs(u))) break;
    }
    return u;
}

double Cell::current(double V) const {
    double den = Rs + Rsh;
    double L = std::log(Rs * Rsh * I0 / (a * den)) + Rsh * (Rs * (Iph + I0) + V) / (a * den);
    return (Rsh * (Iph + I0) - V) / den - (a / Rs) * lambertw_exp(L);
}

double Cell::voltage(double I) const {
    double c = std::log(I0 * Rsh / a);
    double L = c + Rsh * (Iph + I0 - I) / a;
    return a * (lambertw_log(L) - c) - I * Rs;
}

double Cell::current_newton(double V) const {
    // Plain bisection on the implicit equation: slow, but shares no code with
    // the Lambert W path, which is what a cross-check needs.
    auto F = [&](double I) {
        double Vd = V + I * Rs;
        return Iph - I0 * std::expm1(Vd / a) - Vd / Rsh - I;
    };
    double lo = -1e3, hi = Iph + I0 + std::fabs(V) / Rsh + 1.0;
    for (int it = 0; it < 400 && hi - lo > 1e-17 * std::max(1.0, std::fabs(hi)); ++it) {
        double m = 0.5 * (lo + hi);
        (F(m) > 0 ? lo : hi) = m;
    }
    return 0.5 * (lo + hi);
}

double Cell::dIdV(double V, double I) const {
    double g = I0 / a * std::exp((V + I * Rs) / a) + 1.0 / Rsh;
    return -g / (1.0 + g * Rs);
}

MPP cell_mpp(const Cell& c) {
    // dP/dV = I + V dI/dV is strictly decreasing on [0, Voc].
    auto dP = [&](double V) { double I = c.current(V); return I + V * c.dIdV(V, I); };
    double lo = 0.0, hi = c.voltage(0.0);
    for (int it = 0; it < 200 && hi - lo > 1e-15 * hi; ++it) {
        double m = 0.5 * (lo + hi);
        (dP(m) > 0 ? lo : hi) = m;
    }
    double V = 0.5 * (lo + hi), I = c.current(V);
    return {V, I, V * I};
}

KeyPoints key_points(const Cell& c) {
    MPP m = cell_mpp(c);
    double Isc = c.current(0.0);
    return {Isc, c.voltage(0.0), m.V, m.I, -1.0 / c.dIdV(0.0, Isc)};
}

namespace {

// Short circuit, open circuit and the MPP are linear in (Iph, I0) once
// (a, Rs, Rsh) are fixed; the first two give them, the rest are residuals.
struct Trial { Cell cell; double r[3]; };

Trial trial(const KeyPoints& k, double a, double Rs, double Rsh) {
    double eoc = std::expm1(k.Voc / a), esc = std::expm1(k.Isc * Rs / a);
    double I0 = (k.Isc * (1.0 + Rs / Rsh) - k.Voc / Rsh) / (eoc - esc);
    double Iph = k.Voc / Rsh + I0 * eoc;
    Trial t{{Iph, I0, a, Rs, Rsh}, {}};
    double Vd = k.Vmp + k.Imp * Rs;
    t.r[0] = (Iph - I0 * std::expm1(Vd / a) - Vd / Rsh - k.Imp) / k.Isc;
    double g = I0 / a * std::exp(Vd / a) + 1.0 / Rsh;
    t.r[1] = g * k.Vmp / (1.0 + g * Rs) / k.Imp - 1.0;  // dP/dV = 0 at the MPP
    double gs = I0 / a * std::exp(k.Isc * Rs / a) + 1.0 / Rsh;
    t.r[2] = gs * k.Rsh0 / (1.0 + gs * Rs) - 1.0;       // slope at short circuit
    return t;
}

double norm(const double* r) { return std::max({std::fabs(r[0]), std::fabs(r[1]), std::fabs(r[2])}); }

bool solve3(double A[3][3], double b[3], double x[3]) {
    double M[3][4];
    for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) M[i][j] = A[i][j]; M[i][3] = b[i]; }
    for (int c = 0; c < 3; ++c) {
        int p = c;
        for (int i = c + 1; i < 3; ++i) if (std::fabs(M[i][c]) > std::fabs(M[p][c])) p = i;
        if (M[p][c] == 0.0) return false;
        for (int j = 0; j < 4; ++j) std::swap(M[c][j], M[p][j]);
        for (int i = c + 1; i < 3; ++i) {
            double f = M[i][c] / M[c][c];
            for (int j = c; j < 4; ++j) M[i][j] -= f * M[c][j];
        }
    }
    for (int i = 2; i >= 0; --i) {
        double s = M[i][3];
        for (int j = i + 1; j < 3; ++j) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return true;
}

}  // namespace

Extraction extract(const KeyPoints& k) {
    // Unknowns in logs keep a, Rs, Rsh positive. Start from the Rs = 0,
    // Rsh = inf diode through the MPP: Imp = Isc (1 - exp((Vmp - Voc)/a)).
    double x[3] = {std::log((k.Vmp - k.Voc) / std::log(1.0 - k.Imp / k.Isc)),
                   std::log(0.1 * (k.Voc - k.Vmp) / k.Imp), std::log(k.Rsh0)};
    auto eval = [&](const double* y) { return trial(k, std::exp(y[0]), std::exp(y[1]), std::exp(y[2])); };
    Trial t = eval(x);
    int it = 0;
    for (; it < 100 && norm(t.r) > 1e-14; ++it) {
        double J[3][3];
        for (int j = 0; j < 3; ++j) {
            double h = 1e-6, xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
            xp[j] += h; xm[j] -= h;
            Trial p = eval(xp), m = eval(xm);
            for (int i = 0; i < 3; ++i) J[i][j] = (p.r[i] - m.r[i]) / (2 * h);
        }
        double b[3] = {-t.r[0], -t.r[1], -t.r[2]}, dx[3];
        if (!solve3(J, b, dx)) throw std::runtime_error("extract: singular Jacobian");
        double s = 1.0;
        for (; s > 1e-6; s *= 0.5) {
            double y[3] = {x[0] + s * dx[0], x[1] + s * dx[1], x[2] + s * dx[2]};
            Trial ty = eval(y);
            if (std::isfinite(norm(ty.r)) && ty.cell.I0 > 0 && norm(ty.r) < norm(t.r)) {
                std::copy(y, y + 3, x); t = ty; break;
            }
        }
        if (s <= 1e-6) break;
    }
    return {t.cell, it, norm(t.r)};
}

double Diode::current(double V) const { return Is * std::expm1(V / a); }
double Diode::dIdV(double V) const { return Is / a * std::exp(V / a); }

double Pair::voltage(double I) const {
    // h(V) = I_cell(V) + I_bypass(-V) - I is strictly decreasing; bracketed
    // Newton. The bypass diode is reverse biased by the cell's own voltage.
    auto h = [&](double V) { return cell.current(V) + bypass.current(-V) - I; };
    double lo = -5.0, hi = cell.voltage(0.0) + 0.5;
    double V = std::clamp(cell.voltage(I), lo, hi);
    for (int it = 0; it < 200; ++it) {
        double f = h(V);
        if (f == 0.0) return V;
        (f > 0 ? lo : hi) = V;
        double Ic = cell.current(V);
        double d = cell.dIdV(V, Ic) - bypass.dIdV(-V);
        double Vn = V - f / d;
        if (!(Vn > lo && Vn < hi)) Vn = 0.5 * (lo + hi);
        if (std::fabs(Vn - V) < 1e-14 * std::max(1.0, std::fabs(V)) || hi - lo < 1e-15) return Vn;
        V = Vn;
    }
    return V;
}

int String::cells() const {
    int n = 0;
    for (const auto& g : groups) n += g.count;
    return n;
}

double String::voltage(double I) const {
    double V = 0.0;
    for (const auto& g : groups) V += g.count * Pair{base.scaled(g.G), bypass}.voltage(I);
    return V;
}

double String::Imax() const {
    double G = 0.0;
    for (const auto& g : groups) G = std::max(G, g.G);
    return 1.01 * base.Iph * G + 1e-3;
}

double String::current(double V) const {
    double lo = 0.0, hi = Imax();
    for (int it = 0; it < 80 && hi - lo > 1e-14; ++it) {
        double m = 0.5 * (lo + hi);
        (voltage(m) > V ? lo : hi) = m;
    }
    return 0.5 * (lo + hi);
}

namespace {
template <class F>
double golden_max(F f, double lo, double hi, double tol) {
    const double r = 0.5 * (std::sqrt(5.0) - 1.0);
    double x1 = hi - r * (hi - lo), x2 = lo + r * (hi - lo);
    double f1 = f(x1), f2 = f(x2);
    while (hi - lo > tol) {
        if (f1 < f2) { lo = x1; x1 = x2; f1 = f2; x2 = lo + r * (hi - lo); f2 = f(x2); }
        else         { hi = x2; x2 = x1; f2 = f1; x1 = hi - r * (hi - lo); f1 = f(x1); }
    }
    return 0.5 * (lo + hi);
}
}  // namespace

std::vector<MPP> String::peaks(int grid) const {
    // P is a function of I; V(I) is monotone, so peaks in I are peaks in V.
    double Im = Imax();
    std::vector<double> I(grid + 1), P(grid + 1);
    for (int i = 0; i <= grid; ++i) { I[i] = Im * i / grid; P[i] = I[i] * voltage(I[i]); }
    std::vector<MPP> out;
    auto Pf = [&](double x) { return x * voltage(x); };
    for (int i = 1; i < grid; ++i) {
        if (P[i] > 0 && P[i] >= P[i - 1] && P[i] > P[i + 1]) {
            double Ix = golden_max(Pf, I[i - 1], I[i + 1], 1e-11);
            double Vx = voltage(Ix);
            out.push_back({Vx, Ix, Vx * Ix});
        }
    }
    std::sort(out.begin(), out.end(), [](const MPP& p, const MPP& q) { return p.V < q.V; });
    return out;
}

MPP String::global() const {
    auto p = peaks();
    return *std::max_element(p.begin(), p.end(), [](const MPP& x, const MPP& y) { return x.P < y.P; });
}

Tracker perturb_observe(const String& s, double V0, double dV, int steps) {
    // Classic hill climb on the converter's voltage reference. It settles into
    // a three-level oscillation around whichever peak it reaches first; the
    // reported power is the mean over the last 60 steps.
    double V = V0, P = V * s.current(V), dir = -1.0, sum = 0.0, vsum = 0.0;
    const int tail = 60;
    for (int k = 0; k < steps; ++k) {
        V += dir * dV;
        double Pn = V * s.current(V);
        if (Pn < P) dir = -dir;
        P = Pn;
        if (k >= steps - tail) { sum += P; vsum += V; }
    }
    return {sum / tail, vsum / tail, steps};
}

Tracker scan_then_po(const String& s, double dVscan, double dV, int steps) {
    double Voc = s.Voc(), best = -1.0, Vb = Voc;
    int n = 0;
    for (double V = dVscan; V < Voc; V += dVscan, ++n) {
        double P = V * s.current(V);
        if (P > best) { best = P; Vb = V; }
    }
    Tracker t = perturb_observe(s, Vb, dV, steps);
    t.steps += n;
    return t;
}

}  // namespace pv
