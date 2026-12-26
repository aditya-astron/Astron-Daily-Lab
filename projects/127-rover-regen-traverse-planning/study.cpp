// Astron Built this AP
// Project 127 | Algorithmic problem solving | Energy-optimal lunar rover traverse with regenerative braking
// Author: Aditya (aditya-astron)
// Date: 2026-12-26 IST
//
// Plans a 3.8 km traverse from a mesa over a massif on synthetic lunar terrain and compares
// shortest-distance, no-regen and regen-aware routes, the three search
// algorithms, and the effect of a finite battery.
#include "terrain.hpp"

#include <chrono>
#include <cstdio>

using namespace trav;

static constexpr double kWh = 3600.0;

struct PathStats { double len3 = 0, climb = 0, descent = 0, max_slope = 0; };

static PathStats stats(const Graph& G, const std::vector<int>& p) {
    PathStats s;
    for (size_t i = 0; i + 1 < p.size(); ++i)
        for (const Edge& e : G.adj[p[i]])
            if (e.to == p[i + 1]) {
                double dh = G.h[e.to] - G.h[p[i]];
                s.len3 += e.len3;
                (dh > 0 ? s.climb : s.descent) += std::fabs(dh);
                s.max_slope = std::max(s.max_slope, std::atan2(std::fabs(dh), e.dxy) * 180.0 / kPi);
            }
    return s;
}

static double path_energy(const Graph& G, const std::vector<int>& p) {
    double E = 0;
    for (size_t i = 0; i + 1 < p.size(); ++i)
        for (const Edge& e : G.adj[p[i]])
            if (e.to == p[i + 1]) { E += e.cost; break; }
    return E;
}

// Smallest starting charge (with the pack able to hold it) that reaches t.
static double min_start_charge(const Graph& G, int s, int t, double B) {
    double lo = 0.0, hi = B;
    if (max_arrival_soc(G, s, t, hi, B).soc == -kInf) return kInf;
    for (int it = 0; it < 50; ++it) {
        double mid = 0.5 * (lo + hi);
        (max_arrival_soc(G, s, t, mid, B).soc > -kInf ? hi : lo) = mid;
    }
    return hi;
}

// Lowest charge reached along a path started from b0 with unlimited capacity.
static double prefix_min(const Graph& G, const std::vector<int>& p) {
    double b = 0, m = 0;
    for (size_t i = 0; i + 1 < p.size(); ++i)
        for (const Edge& e : G.adj[p[i]])
            if (e.to == p[i + 1]) { b -= e.cost; m = std::min(m, b); break; }
    return -m;
}

template <class F>
static double time_ms(F&& f, int reps = 5) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

int main() {
    Rover rv;
    const int n = 201;
    const double cell = 25.0;
    std::vector<double> h = make_terrain(n, cell, 127);
    Graph G = build_grid(h, n, n, cell, rv);
    const int s = G.id(12, 40), t = G.id(152, 60);

    long edges = 0, blocked = 0;
    for (auto& a : G.adj) edges += a.size();
    for (int v = 0; v < G.n(); ++v) {
        int x = v % n, y = v / n;
        int nb = (x > 0) + (x < n - 1) + (y > 0) + (y < n - 1);
        nb += (x > 0 && y > 0) + (x > 0 && y < n - 1) + (x < n - 1 && y > 0) + (x < n - 1 && y < n - 1);
        blocked += nb - long(G.adj[v].size());
    }

    std::printf("Rover: %.0f kg, g %.3f, crr %.2f, eta_d %.2f, eta_r %.2f, max slope %.0f deg\n",
                rv.mass, rv.g, rv.crr, rv.eta_d, rv.eta_r, rv.max_slope_deg);
    std::printf("Grid: %d x %d at %.0f m (%.1f km square), %ld directed edges, %ld blocked by slope\n",
                n, n, cell, (n - 1) * cell / 1000.0, edges, blocked);
    std::printf("Start (%.0f, %.0f) h %.1f m   Goal (%.0f, %.0f) h %.1f m   straight line %.0f m\n\n",
                G.px(s), G.py(s), G.h[s], G.px(t), G.py(t), G.h[t],
                std::hypot(G.px(s) - G.px(t), G.py(s) - G.py(t)));

    // Hand check: 100 m at +10 deg and -10 deg, and the flat rate.
    {
        double d = 100.0, dh = d * std::tan(10.0 * kPi / 180.0);
        double up = segment_energy(rv, d, dh), dn = segment_energy(rv, d, -dh), fl = segment_energy(rv, d, 0);
        std::printf("Segment check (100 m horizontal): flat %.1f J, +10 deg %.1f J, -10 deg %.1f J\n", fl, up, dn);
        std::printf("  hand: flat m g crr d / eta_d = %.1f J; up m g (crr d + dh)/eta_d = %.1f J;"
                    " down eta_r m g (crr d - dh) = %.1f J\n",
                    rv.mass * rv.g * rv.crr * d / rv.eta_d, rv.mass * rv.g * (rv.crr * d + dh) / rv.eta_d,
                    rv.eta_r * rv.mass * rv.g * (rv.crr * d - dh));
        std::printf("  regen starts below -atan(crr) = %.2f deg\n\n", -std::atan(rv.crr) * 180.0 / kPi);
    }

    // Routes.
    Result shortest = search(G, rv, s, t, 1, true);
    Rover noregen = rv; noregen.eta_r = 0.0;
    Graph G0 = build_grid(h, n, n, cell, noregen);
    Result nr = search(G0, noregen, s, t, 0, false);
    Result best = search(G, rv, s, t, 0, true);

    std::printf("%-26s %8s %7s %7s %7s %9s %9s\n", "route", "len m", "climb", "desc", "max deg", "E Wh", "noregen");
    auto row = [&](const char* name, const std::vector<int>& p) {
        PathStats st = stats(G, p);
        std::printf("%-26s %8.0f %7.1f %7.1f %7.1f %9.2f %9.2f\n", name, st.len3, st.climb, st.descent,
                    st.max_slope, path_energy(G, p) / kWh, path_energy(G0, p) / kWh);
    };
    row("shortest distance", shortest.path);
    row("min energy, no regen", nr.path);
    row("min energy, regen-aware", best.path);
    std::printf("  regen-aware vs shortest: %.1f %% less energy; vs no-regen plan driven with regen: %.1f %% less\n",
                100.0 * (1 - best.energy / path_energy(G, shortest.path)),
                100.0 * (1 - best.energy / path_energy(G, nr.path)));
    std::printf("  identity E = sum(reduced) + eta_r m g (h_t - h_s): offset %.2f Wh\n\n",
                rv.eta_r * rv.mass * rv.g * (G.h[t] - G.h[s]) / kWh);

    // Search algorithms on the regen graph.
    Result dj = search(G, rv, s, t, 0, false);
    Result bf = bellman_ford(G, s, t);
    double t_dj = time_ms([&] { search(G, rv, s, t, 0, false); });
    double t_as = time_ms([&] { search(G, rv, s, t, 0, true); });
    double t_bf = time_ms([&] { bellman_ford(G, s, t); }, 2);
    std::printf("Search                 energy Wh    work                 ms\n");
    std::printf("Bellman-Ford (signed)  %10.4f   %9ld relaxations  %7.1f\n", bf.energy / kWh, bf.expanded, t_bf);
    std::printf("Dijkstra (reduced)     %10.4f   %9ld pops         %7.1f\n", dj.energy / kWh, dj.expanded, t_dj);
    std::printf("A* (reduced)           %10.4f   %9ld pops         %7.1f\n", best.energy / kWh, best.expanded, t_as);
    std::printf("  |BF - Dijkstra| = %.2e J, |Dijkstra - A*| = %.2e J\n\n",
                std::fabs(bf.energy - dj.energy), std::fabs(dj.energy - best.energy));

    // Pack sizing. A route's charge minimum sets the pack, not its net energy.
    std::printf("Pack sizing                    net Wh   peak need Wh   min full pack Wh\n");
    auto min_pack_for = [&](const std::vector<int>& p) {
        double lo = 0, hi = 1000 * kWh;
        for (int it = 0; it < 60; ++it) {
            double mid = 0.5 * (lo + hi);
            (replay_soc(G, p, mid, mid) > -kInf ? hi : lo) = mid;
        }
        return hi;
    };
    auto prow = [&](const char* name, const std::vector<int>& p) {
        std::printf("%-30s %8.2f %14.2f %13.2f\n", name, path_energy(G, p) / kWh, prefix_min(G, p) / kWh,
                    min_pack_for(p) / kWh);
    };
    prow("shortest distance", shortest.path);
    prow("min energy, no regen", nr.path);
    prow("min energy, regen-aware", best.path);
    {
        double B = 1000 * kWh;
        double bmin = min_start_charge(G, s, t, B);
        double lo = 0, hi = B;   // smallest pack that works when it starts full
        for (int it = 0; it < 60; ++it) {
            double mid = 0.5 * (lo + hi);
            (max_arrival_soc(G, s, t, mid, mid).soc > -kInf ? hi : lo) = mid;
        }
        SocResult sr = max_arrival_soc(G, s, t, hi, hi);
        std::printf("label-correcting, any route:   min start charge %.2f Wh (large pack), min full pack %.2f Wh\n",
                    bmin / kWh, hi / kWh);
        std::printf("  its route: %.0f m, net %.2f Wh\n", stats(G, sr.path).len3, path_energy(G, sr.path) / kWh);
        double Bs[] = {90, 100, 150};
        for (double Bwh : Bs) {
            double Bj = Bwh * kWh;
            double full = max_arrival_soc(G, s, t, Bj, Bj).soc;
            std::printf("  B %3.0f Wh full: arrive %.2f Wh, %.2f Wh of regen clipped vs an unbounded pack\n",
                        Bwh, full / kWh, (Bj - best.energy - full) / kWh);
        }
        std::printf("\n");
    }

    // Where does regen efficiency flip the route from the saddle to the crest?
    std::printf("eta_r sweep    len m   climb m   E Wh   crosses massif at y m (h m)\n");
    for (int k = 0; k <= 8; ++k) {
        Rover r2 = rv; r2.eta_r = 0.1 * k;
        Graph Gk = build_grid(h, n, n, cell, r2);
        Result rk = search(Gk, r2, s, t, 0, true);
        PathStats st = stats(Gk, rk.path);
        int cross = rk.path.front();
        for (int v : rk.path) if (std::fabs(Gk.px(v) - 2500.0) < 1.0) { cross = v; break; }
        std::printf("  %.1f        %6.0f   %6.1f   %6.2f   %6.0f (%.0f)\n", r2.eta_r, st.len3, st.climb,
                    rk.energy / kWh, Gk.py(cross), Gk.h[cross]);
    }
    {
        double lo = 0.0, hi = 0.8;   // bisect on which side of the massif the route crosses
        auto crest_side = [&](double e) {
            Rover r2 = rv; r2.eta_r = e;
            Graph Gk = build_grid(h, n, n, cell, r2);
            Result rk = search(Gk, r2, s, t, 0, true);
            for (int v : rk.path) if (std::fabs(Gk.px(v) - 2500.0) < 1.0) return Gk.h[v] > 200.0;
            return false;
        };
        for (int it = 0; it < 30; ++it) {
            double mid = 0.5 * (lo + hi);
            (crest_side(mid) ? hi : lo) = mid;
        }
        std::printf("  crest route wins for eta_r > %.4f\n\n", hi);
    }

    // Write the three routes and the height field for plotting.
    FILE* f = std::fopen("routes.csv", "w");
    if (f) {
        std::fprintf(f, "route,x_m,y_m,h_m\n");
        auto dump = [&](const char* name, const std::vector<int>& p) {
            for (int v : p) std::fprintf(f, "%s,%.1f,%.1f,%.2f\n", name, G.px(v), G.py(v), G.h[v]);
        };
        dump("shortest", shortest.path);
        dump("noregen", nr.path);
        dump("regen", best.path);
        std::fclose(f);
    }
    return 0;
}
