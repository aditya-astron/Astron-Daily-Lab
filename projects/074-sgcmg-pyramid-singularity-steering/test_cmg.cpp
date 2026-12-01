// Astron Built this AP
// Project 074 | Attitude control | SGCMG pyramid: momentum envelope, singularity classification and steering
// Author: Aditya (aditya-astron)
// Date: 2026-12-01 IST
//
// Self-checking tests: exits non-zero on the first failure.
#include <cstdio>
#include <cstdlib>
#include <random>

#include "fiber.hpp"
#include "sim.hpp"

using namespace cmg;

static int failures = 0;
static void check(bool ok, const char* what, double val = 0) {
  std::printf("[%s] %s (%.6g)\n", ok ? "PASS" : "FAIL", what, val);
  if (!ok) ++failures;
}

int main() {
  // Exact 3-4-5 pyramid (beta = atan(4/3)) so hand values are exact.
  const double beta = std::atan2(4.0, 3.0);
  Pyramid p(beta);
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> U(-kPi, kPi);
  std::normal_distribution<double> N;

  // --- kinematics
  {
    double e = 0, en = 0, ecb = 0;
    for (int t = 0; t < 500; ++t) {
      V4 d{U(rng), U(rng), U(rng), U(rng)};
      J34 a = p.jacobian(d);
      for (int i = 0; i < 4; ++i) {
        V4 dp = d, dm = d;
        dp[i] += 1e-6;
        dm[i] -= 1e-6;
        e = std::max(e, norm(sub(scl(5e5, sub(p.momentum(dp), p.momentum(dm))), a[i])));
        e = std::max(e, std::fabs(dot(a[i], p.g[i])));       // torque is normal to the gimbal axis
        e = std::max(e, std::fabs(norm(p.rotor(i, d[i])) - 1));
      }
      V4 n = null_vector(a);
      en = std::max(en, norm(a_times(a, n)));
      ecb = std::max(ecb, std::fabs(n[0] * n[0] + n[1] * n[1] + n[2] * n[2] + n[3] * n[3] - manip(a)));
    }
    check(e < 1e-8, "Jacobian matches finite differences, unit rotors, torque normal to g_i", e);
    check(en < 1e-14 && ecb < 1e-13, "minor-based null vector: A n = 0 and |n|^2 = det(AA^T)", std::max(en, ecb));
    check(norm(p.momentum({0, 0, 0, 0})) < 1e-15, "zero-momentum reference state", 0);
  }

  // --- envelope
  {
    check(std::fabs(envelope(p, {1, 0, 0}) - 3.2) < 1e-14, "envelope along x = 2 + 2c = 3.2", envelope(p, {1, 0, 0}));
    check(std::fabs(envelope(p, {0, 0, 1}) - 3.2) < 1e-14, "envelope along z = 4s = 3.2", envelope(p, {0, 0, 1}));
    // envelope is the maximum of u.h over all gimbal angles: compare with many random
    // states and a per-gimbal closed-form maximiser
    double worst_gap = 0, worst_excess = -1;
    for (int k = 0; k < 200; ++k) {
      V3 u{N(rng), N(rng), N(rng)};
      u = scl(1 / norm(u), u);
      double env = envelope(p, u);
      V4 d = singular_angles(p, u, {1, 1, 1, 1});
      worst_gap = std::max(worst_gap, std::fabs(dot(u, p.momentum(d)) - env));
      for (int t = 0; t < 200; ++t) {
        V4 r{U(rng), U(rng), U(rng), U(rng)};
        worst_excess = std::max(worst_excess, dot(u, p.momentum(r)) - env);
      }
    }
    check(worst_gap < 1e-12, "outer singular state attains the closed-form envelope", worst_gap);
    check(worst_excess <= 1e-12, "no random state exceeds the envelope", worst_excess);
  }

  // --- singular states
  {
    double worst = 0;
    for (int k = 0; k < 300; ++k) {
      V3 u{N(rng), N(rng), N(rng)};
      u = scl(1 / norm(u), u);
      for (int pat = 0; pat < 16; ++pat) {
        std::array<int, 4> e;
        for (int i = 0; i < 4; ++i) e[i] = (pat >> i & 1) ? -1 : 1;
        J34 a = p.jacobian(singular_angles(p, u, e));
        for (int i = 0; i < 4; ++i) worst = std::max(worst, std::fabs(dot(a[i], u)));
      }
    }
    check(worst < 1e-14, "every sign pattern gives a state with u orthogonal to all torque columns", worst);

    V4 ds{-kPi / 2, 0, kPi / 2, 0};
    V3 h = p.momentum(ds);
    check(std::fabs(h[0] - 1.2) < 1e-15 && std::fabs(h[1]) + std::fabs(h[2]) < 1e-15, "d* has h = (2c, 0, 0)", h[0]);
    Classification c = classify(p, ds, {1, 0, 0});
    double q1 = 0.216 / 1.36, q2 = 0.6;  // c^3/(1+c^2), c
    check(c.elliptic && std::fabs(c.q_eig[0] - q1) < 1e-12 && std::fabs(c.q_eig[1] - q2) < 1e-12,
          "d* is elliptic with Q eigenvalues c^3/(1+c^2) and c", c.q_eig[0]);

    V4 dh = singular_angles(p, {0, 0, 1}, {-1, 1, -1, 1});
    Classification ch = classify(p, dh, {0, 0, 1});
    check(!ch.elliptic && std::fabs(ch.q_eig[0] + 0.8) < 1e-12 && std::fabs(ch.q_eig[1] - 0.8) < 1e-12,
          "zero-momentum singular state is hyperbolic with Q eig -s, +s", ch.q_eig[1]);

    bool all_outer_elliptic = true;
    for (int k = 0; k < 2000; ++k) {
      V3 u{N(rng), N(rng), N(rng)};
      u = scl(1 / norm(u), u);
      all_outer_elliptic &= classify(p, singular_angles(p, u, {1, 1, 1, 1}), u).elliptic;
    }
    check(all_outer_elliptic, "outer envelope is elliptic everywhere (Q positive definite)");
  }

  // --- fibres
  {
    V4 ds{-kPi / 2, 0, kPi / 2, 0};
    V3 ux{1, 0, 0};
    Classification c = classify(p, ds, ux);
    auto qd = q_directions(p, ds, ux);
    double eps = 1e-4;
    V4 d = ds;
    double a = std::sqrt(2 * eps / c.q_eig[0]);
    for (int i = 0; i < 4; ++i) d[i] += a * qd[0][i];
    bool on = project_to_fibre(p, d, sub(p.momentum(ds), scl(eps, ux)));
    FibreTrace tr = trace_fibre(p, d, ds, qd, a / 200, 50);
    double e1 = std::fabs(tr.semi[0] / std::sqrt(2 * eps / c.q_eig[0]) - 1);
    double e2 = std::fabs(tr.semi[1] / std::sqrt(2 * eps / c.q_eig[1]) - 1);
    check(on && tr.closed, "elliptic fibre at eps = 1e-4 is a closed loop around d*", tr.length);
    check(e1 < 2e-3 && e2 < 2e-3, "loop semi-axes match sqrt(2 eps / q_k)", std::max(e1, e2));
    check(tr.max_manip < 5 * eps, "det(AA^T) stays O(eps) on the loop", tr.max_manip / eps);

    V4 dh = singular_angles(p, {0, 0, 1}, {-1, 1, -1, 1});
    Classification ch = classify(p, dh, {0, 0, 1});
    auto qh = q_directions(p, dh, {0, 0, 1});
    V4 d2 = dh;
    double a2 = std::sqrt(2 * eps / ch.q_eig[1]);
    for (int i = 0; i < 4; ++i) d2[i] += a2 * qh[1][i];
    project_to_fibre(p, d2, {0, 0, -eps});
    FibreTrace th = trace_fibre(p, d2, dh, qh, 1e-3, 10);
    check(!th.closed && th.max_manip > 1.0, "hyperbolic fibre escapes to well-conditioned states", th.max_manip);
  }

  // --- steering laws
  {
    V4 d{0.3, -1.1, 2.0, 0.4};
    J34 a = p.jacobian(d);
    V3 hd{0.2, -0.5, 0.7};
    V4 r = steer(Law::Pseudoinverse, a, hd, 0);
    check(norm(sub(a_times(a, r), hd)) < 1e-14, "PI reproduces the commanded momentum rate", 0);
    double diff = 0;
    for (Law l : {Law::SingularityRobust, Law::Generalized}) {
      V4 r2 = steer(l, a, hd, 1.3);
      for (int i = 0; i < 4; ++i) diff = std::max(diff, std::fabs(r2[i] - r[i]));
    }
    check(manip(a) > 0.5 && diff < 1e-4, "SR and GSR collapse onto PI away from singularities", diff);

    V4 dsym{-0.7, 0, 0.7, 0};
    J34 as = p.jacobian(dsym);
    double asym = 0;
    for (Law l : {Law::Pseudoinverse, Law::SingularityRobust}) {
      V4 rs = steer(l, as, {1, 0, 0}, 0.3);
      asym = std::max(asym, std::fabs(rs[0] + rs[2]) + std::fabs(rs[1]) + std::fabs(rs[3]));
    }
    check(asym < 1e-15, "PI and SR keep the symmetric set d1 = -d3, d2 = d4 = 0 invariant", asym);

    V4 ds{-kPi / 2, 0, kPi / 2, 0};
    J34 a0 = p.jacobian(ds);
    V4 rsr = steer(Law::SingularityRobust, a0, {1, 0, 0}, 0.0);
    V4 rg = steer(Law::Generalized, a0, {1, 0, 0}, 0.5);
    double nsr = 0, ng = 0;
    for (int i = 0; i < 4; ++i) { nsr = std::max(nsr, std::fabs(rsr[i])); ng = std::max(ng, std::fabs(rg[i])); }
    check(nsr < 1e-12, "SR is frozen at d* for a command along the singular direction", nsr);
    check(ng > 1e-3, "GSR dither produces gimbal motion at d*", ng);
  }

  // --- closed-loop slews (Wie's 53.13 deg pyramid, as in the study)
  {
    SlewConfig cfg;
    cfg.pyr = p;
    cfg.law = Law::Generalized;
    SlewResult g = run_slew(cfg);
    check(g.max_h > 2.13 && g.max_w > 0.0999 && g.t_settle > 0 && g.t_settle < 25,
          "GSR: x slew reaches the 0.1 rad/s limit (2.14 h0) and settles", g.t_settle);
    // no external torque: |H_inertial| must stay at its initial zero, up to RK4 truncation
    double hrel = g.max_H_inertial / (cfg.h0 * g.max_h);
    check(hrel < 1e-6, "inertial angular momentum conserved (relative to peak CMG momentum)", hrel);
    cfg.law = Law::Pseudoinverse;
    SlewResult pi = run_slew(cfg);
    check(pi.max_h < 1.2 + 1e-6 && pi.max_torque_err < 1e-6,
          "PI: zero steering error and momentum capped at the elliptic point 2c", pi.max_h);
    cfg.law = Law::SingularityRobust;
    cfg.axis = {1, 0.02, 0.02};
    SlewResult sr = run_slew(cfg);
    check(sr.max_h > 2.1 && sr.t_settle > 0 && sr.t_settle < 26, "SR passes the elliptic surface on a generic path",
          sr.max_h);
    // timestep convergence of the reference GSR slew
    cfg.law = Law::Generalized;
    cfg.axis = {1, 1, 0};
    cfg.t_end = 40;
    SlewResult c1 = run_slew(cfg);
    cfg.dt = 0.001;
    SlewResult c2 = run_slew(cfg);
    check(std::fabs(c1.t_settle - c2.t_settle) <= 0.0021 && std::fabs(c1.max_h - c2.max_h) < 1e-6,
          "slew metrics converged in step size (2 ms vs 1 ms)", std::fabs(c1.max_h - c2.max_h));
    // symmetric x slew under SR: parks on d*, momentum capped at 2c, and converged
    cfg.axis = {1, 0, 0};
    cfg.law = Law::SingularityRobust;
    cfg.t_end = 120;
    cfg.dt = 0.002;
    SlewResult s1 = run_slew(cfg);
    cfg.dt = 0.001;
    SlewResult s2 = run_slew(cfg);
    check(s1.max_h < 1.2 + 1e-9 && s1.min_manip < 1e-20 && std::fabs(s1.t_settle - s2.t_settle) < 0.1,
          "SR on the symmetric x slew parks on d* (2c cap), settle time step-converged", s1.t_settle);
  }

  std::printf("\n%s: %d failure(s)\n", failures ? "FAILED" : "OK", failures);
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
