// Astron Built this AP
// Project 127 | Algorithmic problem solving | Energy-optimal lunar rover traverse with regenerative braking
// Author: Aditya (aditya-astron)
// Date: 2026-12-26 IST
//
// Grid traverse planner for a battery-electric rover that recovers energy on
// descents. Edge energies can be negative, so plain Dijkstra is not valid.
// Shifting every edge by the potential P(h) = -eta_r m g h makes all reduced
// costs non-negative, which restores Dijkstra and an admissible A*. A
// label-correcting search handles the finite battery, where a full pack
// throws regen away and an empty one forbids the edge.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <queue>
#include <vector>

namespace trav {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kPi = 3.14159265358979323846;

struct Rover {
    double mass = 250.0;      // kg
    double g = 1.625;         // lunar surface gravity, m/s^2
    double crr = 0.15;        // rolling resistance in loose regolith
    double eta_d = 0.80;      // battery -> wheel efficiency when driving
    double eta_r = 0.45;      // wheel -> battery efficiency when braking
    double max_slope_deg = 20.0;
};

// Battery energy for one straight segment of horizontal length dxy and rise dh.
// Wheel work W = m g (crr dxy + dh): rolling resistance acts on the normal load
// m g cos(theta) over the slope length dxy / cos(theta), so it scales with dxy.
// W >= 0 is drawn at W / eta_d; W < 0 is recovered at eta_r |W|.
// Returns +inf when the segment is steeper than the rover can drive.
inline double segment_energy(const Rover& r, double dxy, double dh) {
    if (std::atan2(std::fabs(dh), dxy) > r.max_slope_deg * kPi / 180.0) return kInf;
    double w = r.mass * r.g * (r.crr * dxy + dh);
    return w >= 0.0 ? w / r.eta_d : r.eta_r * w;
}

struct Edge {
    int to;
    double cost;   // battery energy, J (may be negative)
    double dxy;    // horizontal length, m
    double len3;   // slope length, m
};

struct Graph {
    int nx = 0, ny = 0;
    double cell = 1.0;
    std::vector<double> h;                 // node elevation, m
    std::vector<std::vector<Edge>> adj;
    int n() const { return nx * ny; }
    int id(int x, int y) const { return y * nx + x; }
    double px(int v) const { return (v % nx) * cell; }
    double py(int v) const { return (v / nx) * cell; }
};

// 8-connected grid graph over a height field (row-major, ny rows of nx).
inline Graph build_grid(const std::vector<double>& h, int nx, int ny, double cell, const Rover& r) {
    Graph G;
    G.nx = nx; G.ny = ny; G.cell = cell; G.h = h;
    G.adj.assign(nx * ny, {});
    static const int dx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static const int dy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x)
            for (int k = 0; k < 8; ++k) {
                int X = x + dx[k], Y = y + dy[k];
                if (X < 0 || Y < 0 || X >= nx || Y >= ny) continue;
                int u = G.id(x, y), v = G.id(X, Y);
                double dxy = cell * std::hypot(dx[k], dy[k]);
                double dh = h[v] - h[u];
                double c = segment_energy(r, dxy, dh);
                if (!std::isfinite(c)) continue;
                G.adj[u].push_back({v, c, dxy, std::hypot(dxy, dh)});
            }
    return G;
}

// Reduced cost c' = c + P(v) - P(u), P = -eta_r m g h. Non-negative for every
// edge (proof in README); path energy = sum c' + eta_r m g (h_goal - h_start).
inline double potential(const Graph& G, const Rover& r, int v) {
    return -r.eta_r * r.mass * r.g * G.h[v];
}

struct Result {
    double energy = kInf;        // J along the returned path (unclipped sum)
    std::vector<int> path;       // start .. goal
    long expanded = 0;           // nodes popped (Dijkstra/A*) or relaxations (BF)
};

inline std::vector<int> unwind(const std::vector<int>& parent, int s, int t) {
    std::vector<int> p;
    if (parent[t] < 0 && t != s) return p;
    for (int v = t; v != -1; v = parent[v]) { p.push_back(v); if (v == s) break; }
    std::reverse(p.begin(), p.end());
    return p;
}

// weight: 0 = energy (reduced costs), 1 = 3D distance.
// use_heuristic: A* with h(v) = eta_r m g crr * horizontal distance to goal
// (or straight-line distance for weight 1). Both are consistent.
inline Result search(const Graph& G, const Rover& r, int s, int t, int weight, bool use_heuristic) {
    const int n = G.n();
    std::vector<double> dist(n, kInf);
    std::vector<int> parent(n, -1);
    std::vector<char> closed(n, 0);
    const double kh = weight == 0 ? r.eta_r * r.mass * r.g * r.crr : 1.0;
    auto heur = [&](int v) {
        if (!use_heuristic) return 0.0;
        return kh * std::hypot(G.px(v) - G.px(t), G.py(v) - G.py(t));
    };
    using QE = std::pair<double, int>;
    std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
    dist[s] = 0.0;
    pq.push({heur(s), s});
    Result res;
    while (!pq.empty()) {
        auto [f, u] = pq.top(); pq.pop();
        if (closed[u]) continue;
        closed[u] = 1;
        ++res.expanded;
        if (u == t) break;
        for (const Edge& e : G.adj[u]) {
            double w = weight == 0 ? e.cost + potential(G, r, e.to) - potential(G, r, u) : e.len3;
            double nd = dist[u] + w;
            if (nd < dist[e.to]) {
                dist[e.to] = nd;
                parent[e.to] = u;
                pq.push({nd + heur(e.to), e.to});
            }
        }
    }
    if (!std::isfinite(dist[t])) return res;
    res.path = unwind(parent, s, t);
    res.energy = 0.0;
    for (size_t i = 0; i + 1 < res.path.size(); ++i)
        for (const Edge& e : G.adj[res.path[i]])
            if (e.to == res.path[i + 1]) { res.energy += e.cost; break; }
    return res;
}

// Reference: SPFA Bellman-Ford directly on the raw (signed) energies.
// No negative cycles exist because every closed walk has zero net climb.
inline Result bellman_ford(const Graph& G, int s, int t) {
    const int n = G.n();
    std::vector<double> dist(n, kInf);
    std::vector<int> parent(n, -1);
    std::vector<char> inq(n, 0);
    std::deque<int> q;
    dist[s] = 0.0; q.push_back(s); inq[s] = 1;
    Result res;
    while (!q.empty()) {
        int u = q.front(); q.pop_front(); inq[u] = 0;
        for (const Edge& e : G.adj[u]) {
            ++res.expanded;
            double nd = dist[u] + e.cost;
            if (nd < dist[e.to] - 1e-9) {
                dist[e.to] = nd;
                parent[e.to] = u;
                if (!inq[e.to]) { q.push_back(e.to); inq[e.to] = 1; }
            }
        }
    }
    res.energy = dist[t];
    if (std::isfinite(dist[t])) res.path = unwind(parent, s, t);
    return res;
}

// State of charge after driving a path from b0 with capacity B:
// b <- min(B, b - c), infeasible (-inf) if b - c < 0 at any edge.
inline double replay_soc(const Graph& G, const std::vector<int>& path, double b0, double B) {
    double b = b0;
    for (size_t i = 0; i + 1 < path.size(); ++i) {
        double c = kInf;
        for (const Edge& e : G.adj[path[i]])
            if (e.to == path[i + 1]) { c = e.cost; break; }
        if (b - c < 0.0) return -kInf;
        b = std::min(B, b - c);
    }
    return b;
}

struct SocResult {
    double soc = -kInf;          // best arrival charge, J
    std::vector<int> path;
    long relaxations = 0;
};

// Maximum arrival charge under capacity B. The edge map b -> min(B, b - c) is
// monotone, so keeping the highest charge per node is sufficient; cycles never
// help (a cycle's unclipped sum is >= 0 and clipping only lowers it), so the
// label-correcting loop converges.
inline SocResult max_arrival_soc(const Graph& G, int s, int t, double b0, double B) {
    const int n = G.n();
    std::vector<double> soc(n, -kInf);
    std::vector<int> parent(n, -1);
    std::vector<char> inq(n, 0);
    std::deque<int> q;
    soc[s] = std::min(b0, B); q.push_back(s); inq[s] = 1;
    SocResult res;
    while (!q.empty()) {
        int u = q.front(); q.pop_front(); inq[u] = 0;
        for (const Edge& e : G.adj[u]) {
            ++res.relaxations;
            double b = soc[u] - e.cost;
            if (b < 0.0) continue;
            b = std::min(B, b);
            if (b > soc[e.to] + 1e-9) {
                soc[e.to] = b;
                parent[e.to] = u;
                if (!inq[e.to]) { q.push_back(e.to); inq[e.to] = 1; }
            }
        }
    }
    res.soc = soc[t];
    if (soc[t] > -kInf) res.path = unwind(parent, s, t);
    return res;
}

// Deterministic generator independent of the standard library's distributions.
struct SplitMix {
    uint64_t s;
    explicit SplitMix(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double uniform(double a, double b) { return a + (b - a) * uniform(); }
};

}  // namespace trav
