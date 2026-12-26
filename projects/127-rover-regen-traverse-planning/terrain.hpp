// Astron Built this AP
// Project 127 | Algorithmic problem solving | Energy-optimal lunar rover traverse with regenerative braking
// Author: Aditya (aditya-astron)
// Date: 2026-12-26 IST
//
// Synthetic highland terrain: a massif with a distant saddle, a mesa,
// simple craters (depth/diameter 0.2, rim 0.04 D, ejecta falling as (R/r)^3)
// and a few metres of multi-octave value noise.
#pragma once

#include "traverse.hpp"

namespace trav {

struct Crater { double x, y, R; };

inline double crater_profile(double r, double R) {
    const double depth = 0.4 * R, rim = 0.08 * R;   // d/D = 0.2, rim = 0.04 D
    if (r < R) return depth * ((r / R) * (r / R) - 1.0) + rim;
    double q = R / r;
    return rim * q * q * q;
}

inline std::vector<double> make_terrain(int n, double cell, uint64_t seed, std::vector<Crater>* out_craters = nullptr) {
    SplitMix rng(seed);
    const double L = (n - 1) * cell;
    std::vector<double> h(n * n, 0.0);

    // Massif along x = 0.5 L: 320 m crest with 17 deg flanks, cut by a saddle
    // that drops to 100 m about 1.25 km north of the direct line. A 120 m mesa
    // with ~16 deg sides carries the start point.
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            double x = i * cell, y = j * cell;
            double across = (x - 0.5 * L) / 550.0;
            double along = (y - 0.5 * L) / 380.0;
            double crest = 320.0 - 220.0 * std::exp(-along * along);
            double mx = (x - 0.06 * L) / 260.0, my = (y - 0.20 * L) / 260.0;
            h[j * n + i] = crest * std::exp(-0.5 * across * across)
                         + 120.0 * std::exp(-0.5 * (mx * mx + my * my))
                         + 0.006 * y;   // gentle regional tilt
        }

    std::vector<Crater> cr;
    for (int k = 0; k < 45; ++k) {
        double R = 40.0 * std::pow(10.0, rng.uniform(0.0, 1.0));   // 40-400 m, log-uniform
        cr.push_back({rng.uniform(0.0, L), rng.uniform(0.0, L), R});
    }
    for (const Crater& c : cr)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                double r = std::hypot(i * cell - c.x, j * cell - c.y);
                if (r < 6.0 * c.R) h[j * n + i] += crater_profile(r, c.R);
            }

    // Value noise, 3 octaves, ~2.5 m total amplitude.
    double amp = 1.5;
    for (int oct = 0, period = 16; oct < 3; ++oct, period /= 2, amp *= 0.5) {
        int m = n / period + 2;
        std::vector<double> lattice(m * m);
        for (double& v : lattice) v = rng.uniform(-1.0, 1.0);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                double fx = double(i) / period, fy = double(j) / period;
                int x0 = int(fx), y0 = int(fy);
                double tx = fx - x0, ty = fy - y0;
                tx = tx * tx * (3 - 2 * tx); ty = ty * ty * (3 - 2 * ty);
                double a = lattice[y0 * m + x0], b = lattice[y0 * m + x0 + 1];
                double c = lattice[(y0 + 1) * m + x0], d = lattice[(y0 + 1) * m + x0 + 1];
                h[j * n + i] += amp * ((a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty);
            }
    }
    if (out_craters) *out_craters = cr;
    return h;
}

}  // namespace trav
