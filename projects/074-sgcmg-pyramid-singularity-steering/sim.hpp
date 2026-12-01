// Astron Built this AP
// Project 074 | Attitude control | SGCMG pyramid: momentum envelope, singularity classification and steering
// Author: Aditya (aditya-astron)
// Date: 2026-12-01 IST
//
// Closed-loop rest-to-rest slew of a rigid spacecraft driven by the pyramid.
// Body-frame equations (H = J w + h0 h_cmg):
//     J w' = -w x (J w + h0 h) + u,      u = -h0 A d'   (CMG output torque)
//     q'   = 1/2 q (x) (0, w)
// The attitude controller is a rate-limited eigenaxis law: a rate command along
// the error axis, saturated at w_max, and a proportional rate loop with
// gyroscopic feed-forward. The required CMG momentum rate is h0 h' = -u_c - w x h0 h.
#pragma once
#include "cmg.hpp"
#include <vector>

namespace cmg {

using Q4 = std::array<double, 4>;  // scalar first

inline Q4 qmul(Q4 a, Q4 b) {
  return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
          a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
          a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
          a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}
inline Q4 qconj(Q4 a) { return {a[0], -a[1], -a[2], -a[3]}; }

struct SlewConfig {
  Pyramid pyr{std::atan2(4.0, 3.0)};  // 53.13 deg
  Law law = Law::Generalized;
  SteerParams sp{};
  V3 inertia{21400, 20100, 5000};  // kg m^2
  double h0 = 1000;                 // N m s per rotor
  V3 axis{1, 0, 0};
  double angle = kPi / 2;
  double w_max = 0.1;               // rad/s slew-rate limit
  double kq = 0.5;                  // 1/s, attitude-to-rate gain
  double kw = 1.0;                  // 1/s, rate-loop bandwidth
  double gimbal_rate_max = 1.0;     // rad/s per gimbal
  double dt = 0.002, t_end = 120;
};

struct SlewResult {
  double t_settle = -1;      // first time the error stays below 0.05 deg
  double max_rate_cmd = 0;   // largest unclipped gimbal rate command, rad/s
  double max_torque_err = 0; // largest steering-law torque error |h0 A r - h0 hdot_cmd|, N m
  double max_sat_err = 0;    // largest |u - u_cmd| including gimbal-rate saturation, N m
  double min_manip = 1e9;    // smallest det(AA^T)
  double max_h = 0;          // largest |h|, units h0
  double max_w = 0;          // largest body rate, rad/s
  double final_err_deg = 0;
  double max_H_inertial = 0; // |R(q)(J w + h0 h)|, must stay 0: no external torque
  std::vector<std::array<double, 6>> log;  // t, err deg, |w|, |h|, det, torque err
};

struct SlewState {
  Q4 q{1, 0, 0, 0};
  V3 w{0, 0, 0};
  V4 d{0, 0, 0, 0};
};

inline SlewResult run_slew(const SlewConfig& cfg) {
  V3 ax = scl(1 / norm(cfg.axis), cfg.axis);
  Q4 qt{std::cos(cfg.angle / 2), std::sin(cfg.angle / 2) * ax[0], std::sin(cfg.angle / 2) * ax[1],
        std::sin(cfg.angle / 2) * ax[2]};
  const V3& Jd = cfg.inertia;
  auto Jw = [&](V3 w) { return V3{Jd[0] * w[0], Jd[1] * w[1], Jd[2] * w[2]}; };
  SlewResult res;

  struct Out { SlewState dx; double rate_cmd, torque_err, sat_err, det; };
  // State derivative, including the controller and steering law evaluated at this stage.
  auto deriv = [&](const SlewState& s, double t) {
    Q4 qe = qmul(qconj(qt), s.q);
    double sg = qe[0] < 0 ? -1 : 1;  // shortest way round
    V3 ev{sg * qe[1], sg * qe[2], sg * qe[3]};
    V3 wc = scl(-2 * cfg.kq, ev);
    double nw = norm(wc);
    if (nw > cfg.w_max) wc = scl(cfg.w_max / nw, wc);
    V3 h = scl(cfg.h0, cfg.pyr.momentum(s.d));
    V3 gyro = cross(s.w, add(Jw(s.w), h));
    V3 uc = add(Jw(scl(cfg.kw, sub(wc, s.w))), gyro);
    V3 hdot_cmd = scl(1 / cfg.h0, sub(scl(-1, uc), cross(s.w, h)));  // units h0/s
    J34 a = cfg.pyr.jacobian(s.d);
    V4 r = steer(cfg.law, a, hdot_cmd, t, cfg.sp);
    double steer_err = cfg.h0 * norm(sub(a_times(a, r), hdot_cmd));
    double rmax = 0;
    for (double v : r) rmax = std::max(rmax, std::fabs(v));
    if (rmax > cfg.gimbal_rate_max)  // scale, keep direction
      for (double& v : r) v *= cfg.gimbal_rate_max / rmax;
    V3 u = scl(-cfg.h0, a_times(a, r));
    V3 wd = sub(u, gyro);
    wd = {wd[0] / Jd[0], wd[1] / Jd[1], wd[2] / Jd[2]};
    Q4 qd = qmul(s.q, Q4{0, s.w[0], s.w[1], s.w[2]});
    Out o;
    o.dx.q = {0.5 * qd[0], 0.5 * qd[1], 0.5 * qd[2], 0.5 * qd[3]};
    o.dx.w = wd;
    o.dx.d = r;
    o.rate_cmd = rmax;
    o.torque_err = steer_err;
    o.sat_err = norm(sub(u, uc));
    o.det = manip(a);
    return o;
  };
  auto axpy = [](const SlewState& s, double k, const SlewState& ds) {
    SlewState o;
    for (int i = 0; i < 4; ++i) o.q[i] = s.q[i] + k * ds.q[i];
    for (int i = 0; i < 3; ++i) o.w[i] = s.w[i] + k * ds.w[i];
    for (int i = 0; i < 4; ++i) o.d[i] = s.d[i] + k * ds.d[i];
    return o;
  };

  SlewState s;
  double dt = cfg.dt;
  int n = static_cast<int>(std::lround(cfg.t_end / dt));
  for (int k = 0; k <= n; ++k) {
    double t = k * dt;
    Out o1 = deriv(s, t);
    Q4 qe = qmul(qconj(qt), s.q);
    double err = 2 * std::acos(std::min(1.0, std::fabs(qe[0]))) * 180 / kPi;
    V3 hb = cfg.pyr.momentum(s.d);
    res.max_rate_cmd = std::max(res.max_rate_cmd, o1.rate_cmd);
    res.max_torque_err = std::max(res.max_torque_err, o1.torque_err);
    res.max_sat_err = std::max(res.max_sat_err, o1.sat_err);
    res.min_manip = std::min(res.min_manip, o1.det);
    res.max_h = std::max(res.max_h, norm(hb));
    res.max_w = std::max(res.max_w, norm(s.w));
    {
      V3 hb_body = add(Jw(s.w), scl(cfg.h0, hb));
      Q4 hi = qmul(qmul(s.q, Q4{0, hb_body[0], hb_body[1], hb_body[2]}), qconj(s.q));
      res.max_H_inertial = std::max(res.max_H_inertial, norm(V3{hi[1], hi[2], hi[3]}));
    }
    if (err < 0.05) { if (res.t_settle < 0) res.t_settle = t; } else res.t_settle = -1;
    if (k % 50 == 0) res.log.push_back({t, err, norm(s.w), norm(hb), o1.det, o1.torque_err});
    res.final_err_deg = err;
    if (k == n) break;
    Out o2 = deriv(axpy(s, dt / 2, o1.dx), t + dt / 2);
    Out o3 = deriv(axpy(s, dt / 2, o2.dx), t + dt / 2);
    Out o4 = deriv(axpy(s, dt, o3.dx), t + dt);
    for (int i = 0; i < 4; ++i)
      s.q[i] += dt / 6 * (o1.dx.q[i] + 2 * o2.dx.q[i] + 2 * o3.dx.q[i] + o4.dx.q[i]);
    for (int i = 0; i < 3; ++i)
      s.w[i] += dt / 6 * (o1.dx.w[i] + 2 * o2.dx.w[i] + 2 * o3.dx.w[i] + o4.dx.w[i]);
    for (int i = 0; i < 4; ++i)
      s.d[i] += dt / 6 * (o1.dx.d[i] + 2 * o2.dx.d[i] + 2 * o3.dx.d[i] + o4.dx.d[i]);
    double qn = std::sqrt(s.q[0] * s.q[0] + s.q[1] * s.q[1] + s.q[2] * s.q[2] + s.q[3] * s.q[3]);
    for (double& v : s.q) v /= qn;
  }
  return res;
}

}  // namespace cmg
