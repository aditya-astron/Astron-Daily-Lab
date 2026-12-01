// Astron Built this AP
// Project 074 | Attitude control | SGCMG pyramid: momentum envelope, singularity classification and steering
// Author: Aditya (aditya-astron)
// Date: 2026-12-01 IST
//
// Null-motion fibres: the set of gimbal angles giving one fixed total momentum.
// Null motion (gimbal rates in ker A) moves along this set without producing torque,
// so whether a singular point can be avoided by null motion is a property of the
// fibre's shape near it.
#pragma once
#include "cmg.hpp"

namespace cmg {

// Minimum-norm Newton projection of d onto the fibre h(d) = target.
inline bool project_to_fibre(const Pyramid& p, V4& d, V3 target, int iters = 30) {
  for (int k = 0; k < iters; ++k) {
    V3 r = sub(target, p.momentum(d));
    if (norm(r) < 1e-14) return true;
    J34 a = p.jacobian(d);
    V4 step = at_times(a, solve3(aat(a), r));
    for (int i = 0; i < 4; ++i) d[i] += step[i];
  }
  return norm(sub(target, p.momentum(d))) < 1e-12;
}

struct FibreTrace {
  bool closed = false;   // returned to the start
  double length = 0;     // arc length in gimbal space, rad
  double max_manip = 0;  // largest det(AA^T) met on the way
  double max_excursion = 0;
  std::array<double, 2> semi{0, 0};  // max |y_k| in the Q eigen-directions
};

// Walk the fibre through d0 at unit speed along the normalised null vector,
// re-projecting each step. Stops on return to d0 or after max_len.
inline FibreTrace trace_fibre(const Pyramid& p, V4 d0, const V4& dstar,
                              const std::array<V4, 2>& qdirs, double ds, double max_len) {
  FibreTrace tr;
  V3 target = p.momentum(d0);
  V4 d = d0;
  auto unit_null = [&](const V4& x, const V4& prev) {
    V4 n = null_vector(p.jacobian(x));
    double nn = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2] + n[3] * n[3]);
    double sgn = (n[0] * prev[0] + n[1] * prev[1] + n[2] * prev[2] + n[3] * prev[3]) < 0 ? -1 : 1;
    for (auto& v : n) v *= sgn / nn;
    return n;
  };
  V4 dir = null_vector(p.jacobian(d));
  bool left = false;
  while (tr.length < max_len) {
    // RK4 on d' = unit null vector, keeping orientation continuous
    V4 k1 = unit_null(d, dir), x{};
    for (int i = 0; i < 4; ++i) x[i] = d[i] + 0.5 * ds * k1[i];
    V4 k2 = unit_null(x, k1);
    for (int i = 0; i < 4; ++i) x[i] = d[i] + 0.5 * ds * k2[i];
    V4 k3 = unit_null(x, k2);
    for (int i = 0; i < 4; ++i) x[i] = d[i] + ds * k3[i];
    V4 k4 = unit_null(x, k3);
    for (int i = 0; i < 4; ++i) d[i] += ds / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
    dir = k4;
    project_to_fibre(p, d, target, 3);
    tr.length += ds;
    tr.max_manip = std::max(tr.max_manip, manip(p.jacobian(d)));
    double ex = 0, back = 0;
    for (int i = 0; i < 4; ++i) {
      ex += (d[i] - dstar[i]) * (d[i] - dstar[i]);
      back += (d[i] - d0[i]) * (d[i] - d0[i]);
    }
    tr.max_excursion = std::max(tr.max_excursion, std::sqrt(ex));
    for (int k = 0; k < 2; ++k) {
      double y = 0;
      for (int i = 0; i < 4; ++i) y += qdirs[k][i] * (d[i] - dstar[i]);
      tr.semi[k] = std::max(tr.semi[k], std::fabs(y));
    }
    if (std::sqrt(back) > 4 * ds) left = true;
    if (left && std::sqrt(back) < 1.5 * ds) { tr.closed = true; break; }
  }
  return tr;
}

// Q eigenvectors expressed in gimbal space (for measuring fibre extent).
inline std::array<V4, 2> q_directions(const Pyramid& p, const V4& d, V3 u) {
  Classification c = classify(p, d, u);
  double P[4];
  for (int i = 0; i < 4; ++i) P[i] = dot(u, p.rotor(i, d[i]));
  std::array<std::array<double, 2>, 2> q{};
  for (int r = 0; r < 2; ++r)
    for (int k = 0; k < 2; ++k)
      for (int i = 0; i < 4; ++i) q[r][k] += c.basis[r][i] * P[i] * c.basis[k][i];
  std::array<double, 2> w;
  std::array<std::array<double, 2>, 2> v;
  jacobi_eig<2>(q, w, v);
  int lo = w[0] <= w[1] ? 0 : 1;
  std::array<V4, 2> out{};
  for (int k = 0; k < 2; ++k) {
    int col = k == 0 ? lo : 1 - lo;
    for (int i = 0; i < 4; ++i) out[k][i] = c.basis[0][i] * v[0][col] + c.basis[1][i] * v[1][col];
  }
  return out;  // out[0] pairs with q_eig[0] (smaller), out[1] with q_eig[1]
}

}  // namespace cmg
