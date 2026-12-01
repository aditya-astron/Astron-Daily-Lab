// Astron Built this AP
// Project 074 | Attitude control | SGCMG pyramid: momentum envelope, singularity classification and steering
// Author: Aditya (aditya-astron)
// Date: 2026-12-01 IST
//
// Prints the full study: kinematics checks, momentum envelope, singular-state
// classification, null-motion fibres at elliptic vs hyperbolic points, and
// closed-loop slews under three steering laws.
#include <cstdio>
#include <random>

#include "fiber.hpp"
#include "sim.hpp"

using namespace cmg;

static double deg(double r) { return r * 180 / kPi; }

// Independent check of the envelope: brute-force grid over all four gimbals,
// then Newton polish with gradient A^T u and Hessian diag(-u.h_i).
static double envelope_brute(const Pyramid& p, V3 u, int n = 72) {
  double best = -1e9;
  V4 bd{};
  std::vector<std::array<double, 2>> cs(n);
  for (int k = 0; k < n; ++k) cs[k] = {std::cos(2 * kPi * k / n), std::sin(2 * kPi * k / n)};
  // per-gimbal projections of u on the rotor basis, so each grid point is 4 adds
  double a0[4], a1[4];
  for (int i = 0; i < 4; ++i) { a0[i] = dot(u, p.rotor(i, 0)); a1[i] = dot(u, p.rotor(i, kPi / 2)); }
  for (int i0 = 0; i0 < n; ++i0)
    for (int i1 = 0; i1 < n; ++i1)
      for (int i2 = 0; i2 < n; ++i2)
        for (int i3 = 0; i3 < n; ++i3) {
          int id[4] = {i0, i1, i2, i3};
          double f = 0;
          for (int i = 0; i < 4; ++i) f += a0[i] * cs[id[i]][0] + a1[i] * cs[id[i]][1];
          if (f > best) { best = f; for (int i = 0; i < 4; ++i) bd[i] = 2 * kPi * id[i] / n; }
        }
  for (int it = 0; it < 20; ++it) {
    J34 a = p.jacobian(bd);
    for (int i = 0; i < 4; ++i) {
      double hess = -dot(u, p.rotor(i, bd[i]));
      if (std::fabs(hess) > 1e-9) bd[i] -= dot(a[i], u) / hess;  // u along g_i: rotor i is idle
    }
  }
  return dot(u, p.momentum(bd));
}

int main() {
  const double beta = std::atan2(4.0, 3.0);  // 53.13 deg, the 3-4-5 pyramid
  Pyramid p(beta);
  std::printf("SGCMG pyramid, beta = atan(4/3) = 53.13 deg (s = %.4f, c = %.4f), momenta in units of h0\n\n", p.s, p.c);

  // ---------------------------------------------------------------- 1. kinematics
  std::printf("1. Kinematics\n");
  {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> U(-kPi, kPi);
    double jac_err = 0, null_err = 0, cb_err = 0;
    for (int trial = 0; trial < 1000; ++trial) {
      V4 d{U(rng), U(rng), U(rng), U(rng)};
      J34 a = p.jacobian(d);
      for (int i = 0; i < 4; ++i) {
        V4 dp = d, dm = d;
        double hstep = 1e-5;
        dp[i] += hstep;
        dm[i] -= hstep;
        V3 fd = scl(1 / (2 * hstep), sub(p.momentum(dp), p.momentum(dm)));
        jac_err = std::max(jac_err, norm(sub(fd, a[i])));
      }
      V4 nv = null_vector(a);
      null_err = std::max(null_err, norm(a_times(a, nv)));
      double nn = nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2] + nv[3] * nv[3];
      cb_err = std::max(cb_err, std::fabs(nn - manip(a)));
    }
    std::printf("   Jacobian g_i x h_i vs central difference, 1000 random states: max err %.2e\n", jac_err);
    std::printf("   minors null vector: max |A n| = %.2e, max ||n|^2 - det(AA^T)| = %.2e (Cauchy-Binet)\n\n",
                null_err, cb_err);
  }

  // ---------------------------------------------------------------- 2. envelope
  std::printf("2. Momentum envelope H(u) = sum sqrt(1 - (u.g_i)^2)\n");
  std::printf("   %-22s %10s %10s %10s\n", "direction", "closed", "brute", "hand");
  struct Dir { const char* name; V3 u; double hand; };
  Dir dirs[] = {{"x (1,0,0)", {1, 0, 0}, 2 + 2 * p.c},
                {"z (0,0,1)", {0, 0, 1}, 4 * p.s},
                {"(1,1,0)/sqrt2", {1 / std::sqrt(2.0), 1 / std::sqrt(2.0), 0}, -1},
                {"(1,1,1)/sqrt3", {1 / std::sqrt(3.0), 1 / std::sqrt(3.0), 1 / std::sqrt(3.0)}, -1},
                {"g1 (gimbal axis)", p.g[0], -1}};
  for (auto& d : dirs) {
    double cf = envelope(p, d.u), bf = envelope_brute(p, d.u);
    if (d.hand > 0) std::printf("   %-22s %10.6f %10.6f %10.6f\n", d.name, cf, bf, d.hand);
    else std::printf("   %-22s %10.6f %10.6f %10s\n", d.name, cf, bf, "-");
  }
  {
    // extremes over the sphere by a fine Fibonacci lattice
    int n = 200000;
    double hmin = 1e9, hmax = 0;
    V3 umin{};
    for (int k = 0; k < n; ++k) {
      double z = 1 - (2 * k + 1.0) / n, r = std::sqrt(1 - z * z), ph = k * kPi * (3 - std::sqrt(5.0));
      V3 u{r * std::cos(ph), r * std::sin(ph), z};
      double h = envelope(p, u);
      if (h < hmin) { hmin = h; umin = u; }
      hmax = std::max(hmax, h);
    }
    std::printf("   200k-point sphere lattice: max %.4f, min %.4f near (%.3f, %.3f, %.3f) = -g4;\n", hmax, hmin,
                umin[0], umin[1], umin[2]);
    std::printf("   the minimum is the cusp-shaped dimple exactly on each gimbal axis (%.4f above)\n",
                envelope(p, p.g[0]));
    std::printf("   beta = 53.13 deg is where 2 + 2c = 4s: x and z reach the same 3.2 h0\n\n");
  }

  // ---------------------------------------------------------------- 3. classification
  std::printf("3. Singular states and their type\n");
  V4 dstar{-kPi / 2, 0, kPi / 2, 0};
  V3 ux{1, 0, 0};
  {
    V3 h = p.momentum(dstar);
    Classification c = classify(p, dstar, ux);
    std::printf("   d* = (-90, 0, 90, 0) deg: h = (%.4f, %.4f, %.4f), det(AA^T) = %.1e\n", h[0], h[1], h[2],
                manip(p.jacobian(dstar)));
    std::printf("   Q eigenvalues %.6f, %.6f   closed form c^3/(1+c^2) = %.6f, c = %.6f  -> %s\n",
                c.q_eig[0], c.q_eig[1], p.c * p.c * p.c / (1 + p.c * p.c), p.c,
                c.elliptic ? "ELLIPTIC" : "hyperbolic");
    std::printf("   an internal singularity at |h| = 2c = 1.2 h0, well inside the 3.2 h0 envelope along x\n");
  }
  {
    std::mt19937 rng(1);
    std::normal_distribution<double> N;
    int cnt[5][2] = {};
    for (int k = 0; k < 20000; ++k) {
      V3 u{N(rng), N(rng), N(rng)};
      u = scl(1 / norm(u), u);
      for (int pat = 0; pat < 16; ++pat) {
        std::array<int, 4> e;
        int neg = 0;
        for (int i = 0; i < 4; ++i) { e[i] = (pat >> i & 1) ? -1 : 1; neg += pat >> i & 1; }
        cnt[neg][classify(p, singular_angles(p, u, e), u).elliptic]++;
      }
    }
    std::printf("   20000 random singular directions x 16 sign patterns:\n");
    for (int n = 0; n < 5; ++n)
      std::printf("     %d negative signs: %6.1f %% elliptic\n", n, 100.0 * cnt[n][1] / (cnt[n][0] + cnt[n][1]));
  }
  V3 uz{0, 0, 1};
  V4 dh = singular_angles(p, uz, {-1, 1, -1, 1});
  {
    V3 h = p.momentum(dh);
    Classification c = classify(p, dh, uz);
    std::printf("   d = (%.0f, %.0f, %.0f, %.0f) deg, u = z: h = (%.1e, %.1e, %.1e), Q eig %.4f, %.4f -> %s\n\n",
                deg(dh[0]), deg(dh[1]), deg(dh[2]), deg(dh[3]), h[0], h[1], h[2], c.q_eig[0], c.q_eig[1],
                c.elliptic ? "elliptic" : "HYPERBOLIC (singular at zero momentum, but passable)");
  }

  // ---------------------------------------------------------------- 4. fibres
  std::printf("4. Null-motion fibres h(d) = h* - eps u near each point\n");
  std::printf("   elliptic d*: theory y^T Q y = 2 eps, an ellipse with semi-axes sqrt(2 eps / q_k)\n");
  std::printf("   %8s %7s %10s %10s %10s %10s %12s\n", "eps", "closed", "semi1", "theory", "semi2", "theory",
              "max det/eps");
  {
    Classification c = classify(p, dstar, ux);
    auto qd = q_directions(p, dstar, ux);
    for (double eps : {1e-2, 1e-3, 1e-4}) {
      V4 d = dstar;
      double a = std::sqrt(2 * eps / c.q_eig[0]);
      for (int i = 0; i < 4; ++i) d[i] += a * qd[0][i];
      project_to_fibre(p, d, sub(p.momentum(dstar), scl(eps, ux)));
      FibreTrace tr = trace_fibre(p, d, dstar, qd, a / 200, 50);
      std::printf("   %8.0e %7s %10.5f %10.5f %10.5f %10.5f %12.3f\n", eps, tr.closed ? "yes" : "no", tr.semi[0],
                  std::sqrt(2 * eps / c.q_eig[0]), tr.semi[1], std::sqrt(2 * eps / c.q_eig[1]),
                  tr.max_manip / eps);
    }
    std::printf("   -> null motion just circles d*; det(AA^T) stays O(eps). Torque error is the only way out.\n");
  }
  {
    Classification c = classify(p, dh, uz);
    auto qd = q_directions(p, dh, uz);
    std::printf("   hyperbolic (zero-momentum) point, walked for 20 rad of gimbal arc:\n");
    for (double eps : {1e-2, 1e-4}) {
      V4 d = dh;
      double a = std::sqrt(2 * eps / c.q_eig[1]);
      for (int i = 0; i < 4; ++i) d[i] += a * qd[1][i];
      project_to_fibre(p, d, sub(p.momentum(dh), scl(eps, uz)));
      FibreTrace tr = trace_fibre(p, d, dh, qd, 1e-3, 20);
      std::printf("     eps %.0e: closed %s, max det(AA^T) %.3f, max distance from point %.2f rad\n", eps,
                  tr.closed ? "yes" : "no", tr.max_manip, tr.max_excursion);
    }
    std::printf("\n");
  }

  // ---------------------------------------------------------------- 5. steering
  std::printf("5. Steering laws\n");
  {
    // On the symmetric set d1 = -d3, d2 = d4 = 0 a command along x keeps PI and SR there.
    V4 d{-0.7, 0, 0.7, 0};
    J34 a = p.jacobian(d);
    for (Law l : {Law::Pseudoinverse, Law::SingularityRobust, Law::Generalized}) {
      V4 r = steer(l, a, {1, 0, 0}, 0.3);
      std::printf("   %-4s rates at d=(-40,0,40,0), hdot=x: (%+.5f, %+.5f, %+.5f, %+.5f)  asym |r1+r3|+|r2|+|r4| = %.1e\n",
                  l == Law::Pseudoinverse ? "PI" : l == Law::SingularityRobust ? "SR" : "GSR", r[0], r[1], r[2],
                  r[3], std::fabs(r[0] + r[2]) + std::fabs(r[1]) + std::fabs(r[3]));
    }
    std::printf("   PI and SR never leave that set, which runs straight into d*.\n\n");
  }
  std::printf("   Rest-to-rest 90 deg slew, J = diag(21400, 20100, 5000) kg m^2, h0 = 1000 N m s,\n");
  std::printf("   rate limit 0.1 rad/s (needs 2.14 h0 about x), gimbal rates <= 1 rad/s, RK4 at 2 ms\n");
  std::printf("   %-12s %-4s %7s %7s %9s %11s %9s %9s %9s\n", "axis", "law", "|h|max", "|w|max", "settle s",
              "steer err", "min det", "rate cmd", "|H| drift");
  struct Case { const char* name; V3 ax; };
  Case cases[] = {{"x", {1, 0, 0}}, {"x + 1.6 deg", {1, 0.02, 0.02}}, {"(1,1,0)", {1, 1, 0}}};
  for (auto& cs : cases) {
    for (Law l : {Law::Pseudoinverse, Law::SingularityRobust, Law::Generalized}) {
      SlewConfig cfg;
      cfg.law = l;
      cfg.axis = cs.ax;
      SlewResult r = run_slew(cfg);
      std::printf("   %-12s %-4s %7.3f %7.4f %9.2f %8.1f Nm %9.1e %9.3g %7.1e\n", cs.name,
                  l == Law::Pseudoinverse ? "PI" : l == Law::SingularityRobust ? "SR" : "GSR", r.max_h, r.max_w,
                  r.t_settle, r.max_torque_err, r.min_manip, r.max_rate_cmd, r.max_H_inertial);
    }
  }
  {
    std::printf("   |H| drift is the inertial angular momentum (N m s), zero in exact arithmetic. For SR and\n");
    std::printf("   GSR it is RK4 truncation. PI chatters on the singular point, a sliding mode, so its\n");
    std::printf("   numbers converge only to first order in the step:\n");
    for (double dt : {0.004, 0.002, 0.001}) {
      SlewConfig cfg;
      cfg.law = Law::Pseudoinverse;
      cfg.dt = dt;
      SlewResult r = run_slew(cfg);
      std::printf("     PI, x, dt = %.0f ms: |H| drift %5.1f N m s, |w|max %.4f, settle %.2f s\n", dt * 1e3,
                  r.max_H_inertial, r.max_w, r.t_settle);
    }
    std::printf("     limit |w|max -> 2c h0 / Jx = %.4f rad/s\n", 2 * p.c * 1000 / 21400);
  }
  std::printf("   PI has zero steering error by construction, so it can never cross the elliptic surface:\n");
  std::printf("   it saturates at 2c = 1.2 h0 with unbounded rate commands. SR crosses when the path is\n");
  std::printf("   generic but parks on d* for the exactly symmetric slew; GSR's dither gets it through.\n");
  return 0;
}
