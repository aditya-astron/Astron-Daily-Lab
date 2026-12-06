// Astron Built this AP
// Project 082 | Spacecraft power systems | Partially shaded solar string and global MPPT
// Author: Aditya (aditya-astron)
// Date: 2026-12-06 IST
#pragma once
#include <cmath>
#include <vector>

namespace pv {

constexpr double kBoltz = 1.380649e-23;
constexpr double kQ = 1.602176634e-19;

// Principal Lambert W in the log domain. lambertw_log(L) = ln W(exp(L)) solves
// u + exp(u) = L, so arguments like exp(3000) are never formed and ln W keeps
// full relative accuracy when W itself is huge.
double lambertw_log(double L);
inline double lambertw_exp(double L) { return std::exp(lambertw_log(L)); }
inline double lambertw(double x);  // x > 0

// Single-diode cell. a = n k T / q is the modified ideality (whole stack).
struct Cell {
    double Iph, I0, a, Rs, Rsh;

    double current(double V) const;        // explicit, Lambert W
    double voltage(double I) const;        // explicit, Lambert W
    double current_newton(double V) const; // implicit solve, for cross-checks
    double dIdV(double V, double I) const; // slope of the I-V curve at (V, I)
    Cell scaled(double G) const { return {Iph * G, I0, a, Rs, Rsh}; }
};

struct MPP { double V, I, P; };
MPP cell_mpp(const Cell& c);

// The five quantities read off a measured curve.
struct KeyPoints { double Isc, Voc, Vmp, Imp, Rsh0; };
KeyPoints key_points(const Cell& c);

struct Extraction { Cell cell; int iterations; double residual; };
Extraction extract(const KeyPoints& k);

struct Diode {
    double Is, a;
    double current(double V) const;
    double dIdV(double V) const;
};

// Cell with an antiparallel bypass diode.
struct Pair {
    Cell cell;
    Diode bypass;
    double voltage(double I) const;
};

struct Group { int count; double G; };

// Series string of cell/bypass pairs grouped by illumination.
struct String {
    Cell base;
    Diode bypass;
    std::vector<Group> groups;

    int cells() const;
    double voltage(double I) const;   // monotone decreasing in I
    double current(double V) const;   // inverse of voltage()
    double Imax() const;              // current at which V_string <= 0
    double Voc() const { return voltage(0.0); }
    std::vector<MPP> peaks(int grid = 4000) const;  // local maxima of P, sorted by V
    MPP global() const;
};

struct Tracker { double P, V; int steps; };
Tracker perturb_observe(const String& s, double V0, double dV, int steps);
Tracker scan_then_po(const String& s, double dVscan, double dV, int steps);

inline double lambertw(double x) { return lambertw_exp(std::log(x)); }

}  // namespace pv
