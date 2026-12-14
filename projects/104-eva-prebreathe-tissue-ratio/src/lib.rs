// Astron Built this AP
// Project 104 | ECLSS | EVA prebreathe design by tissue nitrogen ratio
// Author: Aditya (aditya-astron)
// Date: 2026-12-14 IST
//
// Single-compartment (Haldane) nitrogen kinetics for EVA prebreathe planning.
//
// A tissue with half-time tau exchanges nitrogen with the inspired gas:
//
//     dP/dt = k (Pi(t) - P),   k = ln 2 / tau
//
// Pi is the inspired N2 partial pressure. During a linear pressure ramp
// Pi(t) = Pi0 + R t, and the equation has the closed form (Schreiner)
//
//     P(t) = Pi0 + R (t - 1/k) - (Pi0 - P0 - R/k) exp(-k t)
//
// so any piecewise-linear profile is a chain of exact segment updates; no
// time stepping is needed. The decompression stress index is the tissue
// ratio TR = P / P_ambient at the moment the crew member reaches suit
// pressure. Units throughout: psia and minutes.

use std::f64::consts::LN_2;

/// Alveolar water vapour at 37 C: 47 mmHg (1 psi = 51.7149 mmHg).
pub const PH2O_PSIA: f64 = 47.0 / 51.7149;

/// How the inspired N2 pressure is formed from ambient pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Vapour {
    /// Pi = f_N2 * P. The usual operational convention for tissue ratio.
    Dry,
    /// Pi = f_N2 * (P - PH2O): gas is saturated with water in the airway.
    Alveolar,
}

/// One leg of a profile: ambient pressure varies linearly from p_start to
/// p_end over `minutes` while breathing a gas with N2 fraction f_n2
/// (0 for pure oxygen).
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub minutes: f64,
    pub p_start: f64,
    pub p_end: f64,
    pub f_n2: f64,
}

impl Segment {
    pub fn hold(minutes: f64, p: f64, f_n2: f64) -> Self {
        Segment { minutes, p_start: p, p_end: p, f_n2 }
    }

    pub fn ramp(minutes: f64, p_start: f64, p_end: f64, f_n2: f64) -> Self {
        Segment { minutes, p_start, p_end, f_n2 }
    }

    /// Ambient pressure t minutes into the segment.
    pub fn ambient(&self, t: f64) -> f64 {
        if self.minutes == 0.0 {
            return self.p_end;
        }
        self.p_start + (self.p_end - self.p_start) * t / self.minutes
    }

    /// Inspired N2 pressure t minutes into the segment.
    pub fn inspired(&self, t: f64, vap: Vapour) -> f64 {
        inspired_n2(self.ambient(t), self.f_n2, vap)
    }

    /// Inspired N2 at t = 0 and its rate of change (psi/min). Both vapour
    /// conventions are affine in ambient pressure, so the rate is just
    /// f_N2 * dP/dt.
    fn linear_terms(&self, vap: Vapour) -> (f64, f64) {
        let rate = if self.minutes > 0.0 {
            self.f_n2 * (self.p_end - self.p_start) / self.minutes
        } else {
            0.0
        };
        (self.inspired(0.0, vap), rate)
    }

    /// Exact tissue tension t minutes into the segment, starting from p0.
    pub fn tension_at(&self, p0: f64, k: f64, t: f64, vap: Vapour) -> f64 {
        let (pi0, r) = self.linear_terms(vap);
        schreiner(p0, pi0, r, k, t)
    }
}

pub fn inspired_n2(p_amb: f64, f_n2: f64, vap: Vapour) -> f64 {
    match vap {
        Vapour::Dry => f_n2 * p_amb,
        Vapour::Alveolar => {
            assert!(p_amb > PH2O_PSIA, "ambient below alveolar water vapour pressure");
            f_n2 * (p_amb - PH2O_PSIA)
        }
    }
}

pub fn rate_const(half_time: f64) -> f64 {
    LN_2 / half_time
}

/// Exact solution of dP/dt = k (pi0 + r t - P), P(0) = p0.
pub fn schreiner(p0: f64, pi0: f64, r: f64, k: f64, t: f64) -> f64 {
    pi0 + r * (t - 1.0 / k) - (pi0 - p0 - r / k) * (-k * t).exp()
}

/// Minutes of pure-O2 breathing that take a tissue from p_from to p_to.
/// With Pi = 0 the decay is a pure exponential whatever the ambient
/// pressure does, so this holds during ramps as well as holds.
pub fn o2_minutes(p_from: f64, p_to: f64, half_time: f64) -> f64 {
    if p_from <= p_to {
        0.0
    } else {
        half_time / LN_2 * (p_from / p_to).ln()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub segs: Vec<Segment>,
}

impl Profile {
    pub fn new() -> Self {
        Profile { segs: Vec::new() }
    }

    pub fn then(mut self, s: Segment) -> Self {
        self.segs.push(s);
        self
    }

    pub fn duration(&self) -> f64 {
        self.segs.iter().map(|s| s.minutes).sum()
    }

    pub fn final_ambient(&self) -> f64 {
        self.segs.last().map(|s| s.p_end).unwrap_or(f64::NAN)
    }

    /// Tension at the end of the profile by chaining exact segment updates.
    pub fn tension(&self, half_time: f64, p0: f64, vap: Vapour) -> f64 {
        let k = rate_const(half_time);
        self.segs
            .iter()
            .fold(p0, |p, s| s.tension_at(p, k, s.minutes, vap))
    }

    /// Tissue ratio on arrival at the final ambient pressure.
    pub fn tissue_ratio(&self, half_time: f64, p0: f64, vap: Vapour) -> f64 {
        self.tension(half_time, p0, vap) / self.final_ambient()
    }

    /// (time, tension, ambient) sampled `per_seg + 1` times per segment,
    /// used to check where the ratio peaks.
    pub fn trace(&self, half_time: f64, p0: f64, vap: Vapour, per_seg: usize) -> Vec<(f64, f64, f64)> {
        let k = rate_const(half_time);
        let mut out = Vec::new();
        let (mut t0, mut p) = (0.0, p0);
        for s in &self.segs {
            for i in 0..=per_seg {
                let t = s.minutes * i as f64 / per_seg as f64;
                out.push((t0 + t, s.tension_at(p, k, t, vap), s.ambient(t)));
            }
            p = s.tension_at(p, k, s.minutes, vap);
            t0 += s.minutes;
        }
        out
    }

    /// Independent check: classical RK4 on the ODE with a fixed step of at
    /// most `h` minutes, never stepping across a segment boundary.
    pub fn tension_rk4(&self, half_time: f64, p0: f64, vap: Vapour, h: f64) -> f64 {
        let k = rate_const(half_time);
        let mut p = p0;
        for s in &self.segs {
            if s.minutes == 0.0 {
                continue;
            }
            let n = (s.minutes / h).ceil().max(1.0) as usize;
            let dt = s.minutes / n as f64;
            let f = |t: f64, p: f64| k * (s.inspired(t, vap) - p);
            for i in 0..n {
                let t = i as f64 * dt;
                let k1 = f(t, p);
                let k2 = f(t + dt / 2.0, p + dt / 2.0 * k1);
                let k3 = f(t + dt / 2.0, p + dt / 2.0 * k2);
                let k4 = f(t + dt, p + dt * k3);
                p += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            }
        }
        p
    }
}

/// Bisection for a root of a function that changes sign on [lo, hi].
pub fn bisect<F: Fn(f64) -> f64>(f: F, mut lo: f64, mut hi: f64, tol: f64) -> f64 {
    let mut flo = f(lo);
    assert!(flo * f(hi) <= 0.0, "root not bracketed");
    while hi - lo > tol {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if (fm < 0.0) == (flo < 0.0) {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}
