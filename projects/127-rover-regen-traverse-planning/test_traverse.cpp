// Astron Built this AP
// Project 127 | Algorithmic problem solving | Energy-optimal lunar rover traverse with regenerative braking
// Author: Aditya (aditya-astron)
// Date: 2026-12-26 IST
//
// Verification: hand-computed segment energies, the reduced-cost and heuristic
// bounds on every edge, Dijkstra = A* = Bellman-Ford on random terrain, and
// the battery label-correcting search against exhaustive path and walk
// enumeration on small grids.
#include "terrain.hpp"

#include <cstdio>
#include <functional>

using namespace trav;

static int failures = 0;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) { ++failures; std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
                       std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static std::vector<double> random_heights(SplitMix& rng, int n, double amp) {
    std::vector<double> h(n);
    for (double& v : h) v = rng.uniform(0.0, amp);
    return h;
}

static Rover random_rover(SplitMix& rng) {
    Rover r;
    r.mass = rng.uniform(50, 800);
    r.crr = rng.uniform(0.02, 0.3);
    r.eta_d = rng.uniform(0.5, 1.0);
    r.eta_r = rng.uniform(0.0, 1.0);
    r.max_slope_deg = rng.uniform(12, 35);
    return r;
}

static void test_segment() {
    Rover r;   // 250 kg, 1.625, 0.15, 0.8, 0.45, 20 deg
    const double mg = 250.0 * 1.625;
    CHECK(std::fabs(segment_energy(r, 100, 0) - mg * 15.0 / 0.8) < 1e-9, "flat");
    CHECK(std::fabs(segment_energy(r, 100, 10) - mg * 25.0 / 0.8) < 1e-9, "climb");
    // -10 m over 100 m: wheel work m g (15 - 10) > 0, still motoring.
    CHECK(std::fabs(segment_energy(r, 100, -10) - mg * 5.0 / 0.8) < 1e-9, "mild descent");
    // -30 m over 100 m: wheel work m g (15 - 30) < 0, recover 0.45 of it.
    CHECK(std::fabs(segment_energy(r, 100, -30) + 0.45 * mg * 15.0) < 1e-9, "steep descent");
    // Break-even descent: zero energy at tan(theta) = crr.
    CHECK(std::fabs(segment_energy(r, 100, -15)) < 1e-9, "break-even");
    CHECK(std::isinf(segment_energy(r, 100, 100 * std::tan(20.01 * kPi / 180))), "slope limit up");
    CHECK(std::isinf(segment_energy(r, 100, -100 * std::tan(20.01 * kPi / 180))), "slope limit down");
    CHECK(std::isfinite(segment_energy(r, 100, 100 * std::tan(19.99 * kPi / 180))), "just under limit");
}

// c' = c + P(v) - P(u) >= eta_r m g crr dxy >= 0 on every edge, which gives
// both Dijkstra validity and A* heuristic consistency.
static void test_reduced_costs() {
    SplitMix rng(1);
    double worst = kInf;
    long edges = 0, negative = 0;
    for (int trial = 0; trial < 200; ++trial) {
        Rover r = random_rover(rng);
        int nx = 12, ny = 9;
        Graph G = build_grid(random_heights(rng, nx * ny, rng.uniform(1, 30)), nx, ny, 10.0, r);
        for (int u = 0; u < G.n(); ++u)
            for (const Edge& e : G.adj[u]) {
                double red = e.cost + potential(G, r, e.to) - potential(G, r, u);
                double lb = r.eta_r * r.mass * r.g * r.crr * e.dxy;
                worst = std::min(worst, red - lb);
                negative += e.cost < 0;
                ++edges;
            }
    }
    CHECK(worst >= -1e-9, "reduced cost below heuristic bound by %g J", -worst);
    CHECK(negative > edges / 20, "too few regen edges to be a real test (%ld of %ld)", negative, edges);
    std::printf("reduced costs: %ld edges (%ld negative), min(c' - eta_r m g crr dxy) = %.3g J\n",
                edges, negative, worst);
}

static void test_search_agreement() {
    SplitMix rng(2);
    double maxdiff = 0, maxid = 0, maxdist = 0;
    long pops_dj = 0, pops_as = 0, cases = 0;
    for (int trial = 0; trial < 400; ++trial) {
        Rover r = random_rover(rng);
        int nx = 30, ny = 30;
        std::vector<double> h = make_terrain(nx, 30.0, rng.next());
        for (double& v : h) v += rng.uniform(-6, 6);
        Graph G = build_grid(h, nx, ny, 30.0, r);
        int s = int(rng.uniform() * G.n()), t = int(rng.uniform() * G.n());
        Result dj = search(G, r, s, t, 0, false);
        Result as = search(G, r, s, t, 0, true);
        Result bf = bellman_ford(G, s, t);
        bool reach = std::isfinite(bf.energy);
        CHECK(reach == std::isfinite(dj.energy) && reach == std::isfinite(as.energy), "reachability");
        if (!reach) continue;
        ++cases;
        double scale = r.mass * r.g;
        maxdiff = std::max({maxdiff, std::fabs(dj.energy - bf.energy) / scale, std::fabs(as.energy - bf.energy) / scale});
        // E = sum(reduced) + eta_r m g (h_t - h_s)
        double red = 0;
        for (size_t i = 0; i + 1 < as.path.size(); ++i)
            for (const Edge& e : G.adj[as.path[i]])
                if (e.to == as.path[i + 1]) { red += e.cost + potential(G, r, e.to) - potential(G, r, as.path[i]); break; }
        maxid = std::max(maxid, std::fabs(red + r.eta_r * r.mass * r.g * (G.h[t] - G.h[s]) - as.energy) / scale);
        pops_dj += dj.expanded;
        pops_as += as.expanded;
        CHECK(as.expanded <= dj.expanded, "A* expanded more than Dijkstra");
        Result d1 = search(G, r, s, t, 1, false), d2 = search(G, r, s, t, 1, true);
        maxdist = std::max(maxdist, std::fabs(d1.energy - d2.energy));
    }
    CHECK(maxdiff < 1e-9, "Dijkstra/A* vs Bellman-Ford differ by %g m", maxdiff);
    CHECK(maxid < 1e-9, "potential identity off by %g m", maxid);
    CHECK(maxdist < 1e-6, "distance A* vs Dijkstra differ by %g J", maxdist);
    std::printf("search: %ld cases, max |E - E_BF|/(m g) = %.2g m, identity %.2g m, A* pops %.0f %% of Dijkstra\n",
                cases, maxdiff, maxid, 100.0 * pops_as / pops_dj);
}

// Exhaustive best arrival charge over all walks of at most maxlen edges.
static double brute_soc(const Graph& G, int s, int t, double b0, double B, int maxlen, bool simple) {
    double best = -kInf;
    std::vector<char> on(G.n(), 0);
    std::function<void(int, double, int)> dfs = [&](int u, double b, int depth) {
        if (u == t) best = std::max(best, b);
        if (depth == maxlen) return;
        on[u] = 1;
        for (const Edge& e : G.adj[u]) {
            if (simple && on[e.to]) continue;
            double nb = b - e.cost;
            if (nb < 0) continue;
            dfs(e.to, std::min(B, nb), depth + 1);
        }
        on[u] = 0;
    };
    dfs(s, std::min(b0, B), 0);
    return best;
}

static void test_battery() {
    SplitMix rng(3);
    int compared = 0, infeasible = 0, clipped_wins = 0, walks = 0;
    double maxdiff = 0;
    for (int trial = 0; trial < 1000; ++trial) {
        Rover r = random_rover(rng);
        r.eta_r = rng.uniform(0.3, 1.0);
        r.max_slope_deg = 35;
        bool walk_test = trial % 4 == 0;
        int nx = walk_test ? 3 : 4, ny = 3;
        Graph G = build_grid(random_heights(rng, nx * ny, 12.0), nx, ny, 10.0, r);
        int s = int(rng.uniform() * G.n()), t = int(rng.uniform() * G.n());
        if (s == t) continue;
        double scale = r.mass * r.g * 10.0;   // energy of 10 m of lift
        // Half the cases start full with a small pack, where clipping bites.
        double B = rng.uniform(0.3, 3.0) * scale, b0 = rng.uniform(0.0, 1.0) * B;
        if (trial % 2) { B = rng.uniform(0.2, 1.0) * scale; b0 = B; }
        SocResult lc = max_arrival_soc(G, s, t, b0, B);
        double bs = brute_soc(G, s, t, b0, B, G.n() - 1, true);
        if (walk_test) {
            // Closed walks never raise the arrival charge.
            double bw = brute_soc(G, s, t, b0, B, 9, false);
            CHECK(std::fabs(bw - bs) < 1e-9 * scale || (bw == -kInf && bs == -kInf), "walk beats simple path");
            ++walks;
        }
        CHECK((lc.soc == -kInf) == (bs == -kInf), "feasibility mismatch");
        if (bs == -kInf) { ++infeasible; continue; }
        ++compared;
        maxdiff = std::max(maxdiff, std::fabs(lc.soc - bs) / scale);
        CHECK(std::fabs(replay_soc(G, lc.path, b0, B) - lc.soc) < 1e-9 * scale, "returned path does not replay");
        // Count cases where the capacity limit changes the answer from b0 - E*.
        Result as = search(G, r, s, t, 0, true);
        if (replay_soc(G, as.path, b0, B) < lc.soc - 1e-9 * scale) ++clipped_wins;
    }
    CHECK(maxdiff < 1e-9, "label-correcting vs brute force differ by %g", maxdiff);
    CHECK(clipped_wins > 10, "battery limit never changed the route (%d)", clipped_wins);
    std::printf("battery: %d feasible + %d infeasible cases vs brute force (max diff %.2g of 10 m lift), "
                "%d where the min-energy path is not the best-charge path, %d walk checks\n",
                compared, infeasible, maxdiff, clipped_wins, walks);

    // With an unbounded pack and enough charge the answer is b0 - E*.
    Rover r;
    Graph G = build_grid(make_terrain(61, 40.0, 9), 61, 61, 40.0, r);
    int s = G.id(3, 5), t = G.id(57, 50);
    Result best = search(G, r, s, t, 0, true);
    double b0 = 1e9;
    SocResult lc = max_arrival_soc(G, s, t, b0, kInf);
    CHECK(std::fabs((b0 - lc.soc) - best.energy) < 1e-4, "unbounded pack: %g vs %g", b0 - lc.soc, best.energy);
}

int main() {
    test_segment();
    test_reduced_costs();
    test_search_agreement();
    test_battery();
    if (failures) { std::printf("%d check(s) failed\n", failures); return 1; }
    std::printf("all checks passed\n");
    return 0;
}
