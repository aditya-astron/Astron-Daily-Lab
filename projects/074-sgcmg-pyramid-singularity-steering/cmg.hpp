// Astron Built this AP
// Project 074 | Attitude control | SGCMG pyramid: momentum envelope, singularity classification and steering
// Author: Aditya (aditya-astron)
// Date: 2026-12-01 IST
//
// Four single-gimbal control moment gyros in the classic pyramid. Everything is
// normalised to one rotor momentum h0 = 1, so momenta are in h0 and torques in
// h0 per second. Notation follows Wie, "Space Vehicle Dynamics and Control":
//
//   h1 = (-c sin d1,   cos d1,   s sin d1)      gimbal axis g1 = ( s, 0, c)
//   h2 = (  -cos d2, -c sin d2,  s sin d2)      g2 = ( 0, s, c)
//   h3 = ( c sin d3,  -cos d3,   s sin d3)      g3 = (-s, 0, c)
//   h4 = (   cos d4,  c sin d4,  s sin d4)      g4 = ( 0,-s, c)
//
// with s = sin(beta), c = cos(beta). The Jacobian column i is dh_i/dd_i = g_i x h_i.
#pragma once
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace cmg {

using V3 = std::array<double, 3>;
using V4 = std::array<double, 4>;
using M3 = std::array<V3, 3>;
using J34 = std::array<V3, 4>;  // stored as 4 columns of a 3x4 matrix

constexpr double kPi = 3.14159265358979323846;

inline V3 add(V3 a, V3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 sub(V3 a, V3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V3 scl(double k, V3 a) { return {k * a[0], k * a[1], k * a[2]}; }
inline double dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm(V3 a) { return std::sqrt(dot(a, a)); }
inline V3 cross(V3 a, V3 b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double det3(const M3& m) {
  return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
         m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
         m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}
// Cramer's rule; fine for the 3x3 systems here, which are symmetric and either
// well conditioned or deliberately regularised.
inline V3 solve3(const M3& m, V3 b) {
  double d = det3(m);
  if (d == 0.0) throw std::runtime_error("singular 3x3 solve");
  V3 x{};
  for (int k = 0; k < 3; ++k) {
    M3 t = m;
    for (int r = 0; r < 3; ++r) t[r][k] = b[r];
    x[k] = det3(t) / d;
  }
  return x;
}

struct Pyramid {
  double beta;
  double s, c;
  std::array<V3, 4> g;
  explicit Pyramid(double beta_rad) : beta(beta_rad), s(std::sin(beta_rad)), c(std::cos(beta_rad)) {
    g = {{{s, 0, c}, {0, s, c}, {-s, 0, c}, {0, -s, c}}};
  }

  // Rotor momentum of unit i: the reference direction rotated by d about g_i.
  V3 rotor(int i, double d) const {
    double sd = std::sin(d), cd = std::cos(d);
    switch (i) {
      case 0: return {-c * sd, cd, s * sd};
      case 1: return {-cd, -c * sd, s * sd};
      case 2: return {c * sd, -cd, s * sd};
      default: return {cd, c * sd, s * sd};
    }
  }
  V3 momentum(const V4& d) const {
    V3 h{0, 0, 0};
    for (int i = 0; i < 4; ++i) h = add(h, rotor(i, d[i]));
    return h;
  }
  J34 jacobian(const V4& d) const {
    J34 a;
    for (int i = 0; i < 4; ++i) a[i] = cross(g[i], rotor(i, d[i]));
    return a;
  }
};

inline M3 aat(const J34& a) {
  M3 m{};
  for (int r = 0; r < 3; ++r)
    for (int k = 0; k < 3; ++k)
      for (int i = 0; i < 4; ++i) m[r][k] += a[i][r] * a[i][k];
  return m;
}
inline V4 at_times(const J34& a, V3 x) {  // A^T x
  return {dot(a[0], x), dot(a[1], x), dot(a[2], x), dot(a[3], x)};
}
inline V3 a_times(const J34& a, V4 r) {  // A r
  V3 y{0, 0, 0};
  for (int i = 0; i < 4; ++i) y = add(y, scl(r[i], a[i]));
  return y;
}
// Singularity measure m = det(A A^T); zero exactly at the singular surfaces.
inline double manip(const J34& a) { return det3(aat(a)); }

// Null vector of a full-rank 3x4 matrix by signed 3x3 minors (generalised cross
// product): n_i = (-1)^i det(A with column i removed). A n = 0 identically and
// |n|^2 = det(A A^T) by Cauchy-Binet, so n vanishes exactly at a singularity.
inline V4 null_vector(const J34& a) {
  V4 n{};
  for (int i = 0; i < 4; ++i) {
    M3 m{};
    int col = 0;
    for (int j = 0; j < 4; ++j) {
      if (j == i) continue;
      for (int r = 0; r < 3; ++r) m[r][col] = a[j][r];
      ++col;
    }
    n[i] = ((i % 2) ? -1.0 : 1.0) * det3(m);
  }
  return n;
}

// ---------------------------------------------------------------- envelope
// For a unit direction u, rotor i contributes most along u when h_i points
// along the projection of u onto its gimbal plane, giving |u - (u.g_i) g_i|.
// The outer envelope (all eps_i = +1) along u is therefore
//     H(u) = sum_i sqrt(1 - (u.g_i)^2).
inline double envelope(const Pyramid& p, V3 u) {
  double t = 0;
  for (int i = 0; i < 4; ++i) {
    double ug = dot(u, p.g[i]);
    t += std::sqrt(std::max(0.0, 1.0 - ug * ug));
  }
  return t;
}

// Singular state for direction u and sign pattern eps: h_i = eps_i * unit(u_perp_i).
// Returns gimbal angles (so the state can be fed to the Jacobian) via atan2 on the
// rotor's components in its gimbal plane.
inline V4 singular_angles(const Pyramid& p, V3 u, std::array<int, 4> eps) {
  V4 d{};
  for (int i = 0; i < 4; ++i) {
    V3 up = sub(u, scl(dot(u, p.g[i]), p.g[i]));
    double n = norm(up);
    if (n < 1e-12) throw std::runtime_error("u parallel to a gimbal axis");
    V3 hi = scl(eps[i] / n, up);
    // rotor(i,d) = cos d * r0 + sin d * r1 with r0 = rotor(i,0), r1 = rotor(i,pi/2)
    V3 r0 = p.rotor(i, 0.0), r1 = p.rotor(i, kPi / 2);
    d[i] = std::atan2(dot(hi, r1), dot(hi, r0));
  }
  return d;
}

// ---------------------------------------------------------------- classification
// Second-order behaviour of u.h along the null space of A at a singular state
// (Bedrossian / Margulies-Aubrun): d^2(u.h_i)/dd_i^2 = -u.h_i, so with an
// orthonormal null basis E (4x2) the quadratic form is
//     u.h(d* + E y) = u.h* - 1/2 y^T Q y,   Q = E^T diag(u.h_i) E.
// Q definite  -> elliptic: null motion cannot leave the singular point.
// Q indefinite-> hyperbolic: null motion can pass through / around it.
struct Classification {
  double q_eig[2];
  bool elliptic;
  std::array<V4, 2> basis;  // orthonormal null space
};

// Jacobi eigen-decomposition of a small symmetric matrix (n <= 4).
template <int N>
void jacobi_eig(std::array<std::array<double, N>, N> a, std::array<double, N>& w,
                std::array<std::array<double, N>, N>& v) {
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) v[i][j] = (i == j);
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0;
    for (int i = 0; i < N; ++i)
      for (int j = i + 1; j < N; ++j) off += a[i][j] * a[i][j];
    if (off < 1e-30) break;
    for (int p = 0; p < N; ++p)
      for (int q = p + 1; q < N; ++q) {
        if (std::fabs(a[p][q]) < 1e-300) continue;
        double th = 0.5 * std::atan2(2 * a[p][q], a[q][q] - a[p][p]);
        double cs = std::cos(th), sn = std::sin(th);
        for (int k = 0; k < N; ++k) {  // A <- A R
          double akp = a[k][p], akq = a[k][q];
          a[k][p] = cs * akp - sn * akq;
          a[k][q] = sn * akp + cs * akq;
        }
        for (int k = 0; k < N; ++k) {  // A <- R^T A
          double apk = a[p][k], aqk = a[q][k];
          a[p][k] = cs * apk - sn * aqk;
          a[q][k] = sn * apk + cs * aqk;
        }
        for (int k = 0; k < N; ++k) {
          double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = cs * vkp - sn * vkq;
          v[k][q] = sn * vkp + cs * vkq;
        }
      }
  }
  for (int i = 0; i < N; ++i) w[i] = a[i][i];
}

inline Classification classify(const Pyramid& p, const V4& d, V3 u) {
  J34 a = p.jacobian(d);
  std::array<std::array<double, 4>, 4> ata{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) ata[i][j] = dot(a[i], a[j]);
  std::array<double, 4> w;
  std::array<std::array<double, 4>, 4> v;
  jacobi_eig<4>(ata, w, v);
  // two smallest eigenvalues of A^T A span the null space at a rank-2 singularity
  int idx[4] = {0, 1, 2, 3};
  for (int i = 0; i < 4; ++i)
    for (int j = i + 1; j < 4; ++j)
      if (w[idx[j]] < w[idx[i]]) std::swap(idx[i], idx[j]);
  Classification out{};
  for (int k = 0; k < 2; ++k)
    for (int i = 0; i < 4; ++i) out.basis[k][i] = v[i][idx[k]];
  double P[4];
  for (int i = 0; i < 4; ++i) P[i] = dot(u, p.rotor(i, d[i]));
  std::array<std::array<double, 2>, 2> q{};
  for (int r = 0; r < 2; ++r)
    for (int k = 0; k < 2; ++k)
      for (int i = 0; i < 4; ++i) q[r][k] += out.basis[r][i] * P[i] * out.basis[k][i];
  std::array<double, 2> qw;
  std::array<std::array<double, 2>, 2> qv;
  jacobi_eig<2>(q, qw, qv);
  if (qw[0] > qw[1]) std::swap(qw[0], qw[1]);
  out.q_eig[0] = qw[0];
  out.q_eig[1] = qw[1];
  out.elliptic = qw[0] * qw[1] > 0;
  return out;
}

// ---------------------------------------------------------------- steering
enum class Law { Pseudoinverse, SingularityRobust, Generalized };

struct SteerParams {
  double lambda0 = 0.01;  // peak regularisation
  double mu = 10.0;       // lambda = lambda0 exp(-mu det(AA^T))
  double eps0 = 0.01;     // dither amplitude on the off-diagonals (GSR only)
  double omega = kPi / 2; // dither frequency, rad/s
};

// Gimbal rates for a commanded CMG momentum rate hdot (units h0/s).
//   PI : A^T (A A^T)^-1 hdot
//   SR : A^T (A A^T + lambda I)^-1 hdot                     (Nakamura-Hanafusa)
//   GSR: A^T (A A^T + lambda E(t))^-1 hdot, E with time-varying off-diagonals (Wie 2005)
// The off-diagonal dither makes the gimbal rates acquire a component that is not
// parallel to A^T u at a singularity, which is what carries the gimbals off an
// elliptic singular point. It costs a deliberate, bounded torque error.
inline V4 steer(Law law, const J34& a, V3 hdot, double t, const SteerParams& sp = {}) {
  M3 m = aat(a);
  if (law != Law::Pseudoinverse) {
    double lam = sp.lambda0 * std::exp(-sp.mu * det3(m));
    double e1 = 0, e2 = 0, e3 = 0;
    if (law == Law::Generalized) {
      e1 = sp.eps0 * std::sin(sp.omega * t);
      e2 = sp.eps0 * std::sin(sp.omega * t + kPi / 2);
      e3 = sp.eps0 * std::sin(sp.omega * t + kPi);
    }
    M3 e{{{1, e3, e2}, {e3, 1, e1}, {e2, e1, 1}}};
    for (int r = 0; r < 3; ++r)
      for (int k = 0; k < 3; ++k) m[r][k] += lam * e[r][k];
  }
  return at_times(a, solve3(m, hdot));
}

}  // namespace cmg
