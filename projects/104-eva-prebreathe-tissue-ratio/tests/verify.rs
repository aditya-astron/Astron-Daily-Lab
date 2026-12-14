// Astron Built this AP
// Project 104 | ECLSS | EVA prebreathe design by tissue nitrogen ratio
// Author: Aditya (aditya-astron)
// Date: 2026-12-14 IST
//
// Checks of the exact segment solution against independent integration,
// hand-derived limits and the closed-form prebreathe time.

use prebreathe::*;

const P0: f64 = 0.79 * 14.7;

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

#[test]
fn hold_reduces_to_exponential() {
    let k = rate_const(360.0);
    for &(p0, pi, t) in &[(11.6, 0.0, 240.0), (5.0, 7.5, 600.0), (7.5, 7.5, 50.0)] {
        let exact = pi + (p0 - pi) * (-k * t).exp();
        assert!(rel(schreiner(p0, pi, 0.0, k, t), exact) < 1e-14);
    }
}

#[test]
fn o2_halves_every_half_time() {
    for tau in [5.0, 120.0, 360.0, 720.0] {
        let p = Profile::new().then(Segment::hold(tau, 14.7, 0.0)).tension(tau, P0, Vapour::Dry);
        assert!(rel(p, P0 / 2.0) < 1e-14);
    }
}

#[test]
fn schreiner_satisfies_ode() {
    // central difference of the closed form against k (Pi(t) - P)
    let (p0, pi0, r, k) = (9.3, 2.0, 0.035, rate_const(80.0));
    for t in [1.0, 17.0, 90.0, 400.0] {
        let h = 1e-4;
        let d = (schreiner(p0, pi0, r, k, t + h) - schreiner(p0, pi0, r, k, t - h)) / (2.0 * h);
        let rhs = k * (pi0 + r * t - schreiner(p0, pi0, r, k, t));
        assert!((d - rhs).abs() < 1e-9, "{d} vs {rhs}");
    }
}

fn staged_profile() -> Profile {
    Profile::new()
        .then(Segment::hold(60.0, 14.7, 0.0))
        .then(Segment::ramp(20.0, 14.7, 10.2, 0.0))
        .then(Segment::hold(720.0, 10.2, 0.735))
        .then(Segment::ramp(15.0, 10.2, 14.7, 0.735)) // repress leg, rising ramp
        .then(Segment::ramp(15.0, 14.7, 10.2, 0.735))
        .then(Segment::hold(40.0, 10.2, 0.0))
        .then(Segment::ramp(30.0, 10.2, 4.3, 0.0))
}

#[test]
fn chained_closed_form_matches_rk4() {
    let prof = staged_profile();
    for vap in [Vapour::Dry, Vapour::Alveolar] {
        for tau in [5.0, 40.0, 360.0, 720.0] {
            let exact = prof.tension(tau, P0, vap);
            let rk = prof.tension_rk4(tau, P0, vap, 0.05);
            // absolute, scaled by the starting tension: fast tissues end near 0
            assert!((rk - exact).abs() < 1e-10 * P0, "tau {tau}: {rk} vs {exact}");
        }
    }
}

#[test]
fn rk4_converges_at_fourth_order() {
    let prof = staged_profile();
    let exact = prof.tension(20.0, P0, Vapour::Dry);
    let e1 = (prof.tension_rk4(20.0, P0, Vapour::Dry, 1.0) - exact).abs();
    let e2 = (prof.tension_rk4(20.0, P0, Vapour::Dry, 0.5) - exact).abs();
    let order = (e1 / e2).log2();
    assert!((order - 4.0).abs() < 0.1, "order {order}");
}

#[test]
fn hand_number_in_suit() {
    // 360 min tissue, 14.7 psia air to TR 1.65 at 4.3 psia:
    // 519.38 * ln(11.613 / 7.095) = 255.9 min
    let t = o2_minutes(P0, 1.65 * 4.3, 360.0);
    assert!((t - 255.91).abs() < 0.01, "{t}");
}

#[test]
fn o2_time_closed_form_matches_bisection() {
    let target = 1.65 * 4.3;
    let f = |x: f64| Profile::new().then(Segment::hold(x, 14.7, 0.0)).tension(360.0, P0, Vapour::Dry) - target;
    let b = bisect(f, 0.0, 1000.0, 1e-12);
    assert!((b - o2_minutes(P0, target, 360.0)).abs() < 1e-9);
}

#[test]
fn o2_ramp_counts_like_a_hold() {
    // With Pi = 0 the ambient pressure history does not enter.
    let tau = 360.0;
    let hold = Profile::new().then(Segment::hold(30.0, 14.7, 0.0)).tension(tau, P0, Vapour::Dry);
    let ramp = Profile::new().then(Segment::ramp(30.0, 14.7, 4.3, 0.0)).tension(tau, P0, Vapour::Dry);
    let two = Profile::new()
        .then(Segment::ramp(10.0, 14.7, 8.0, 0.0))
        .then(Segment::ramp(20.0, 8.0, 4.3, 0.0))
        .tension(tau, P0, Vapour::Dry);
    assert!(rel(ramp, hold) < 1e-14 && rel(two, hold) < 1e-14);
}

#[test]
fn long_hold_reaches_equilibrium() {
    for vap in [Vapour::Dry, Vapour::Alveolar] {
        let p = Profile::new().then(Segment::hold(360.0 * 60.0, 8.2, 0.66)).tension(360.0, P0, vap);
        assert!(rel(p, inspired_n2(8.2, 0.66, vap)) < 1e-15);
    }
}

#[test]
fn ramp_slope_and_offset() {
    // Over a long ramp the tension trails the inspired pressure:
    // Pi - P -> R/k (negative on a depress, the tissue stays above it).
    let (tau, rate) = (20.0, -0.01);
    let k = rate_const(tau);
    let s = Segment::ramp(1000.0, 14.7, 4.7, 0.79);
    let p = s.tension_at(P0, k, 1000.0, Vapour::Dry);
    let lag = s.inspired(1000.0, Vapour::Dry) - p;
    assert!(rel(lag, 0.79 * rate / k) < 1e-12, "lag {lag}");
}

#[test]
fn ratio_peaks_on_arrival() {
    // On O2 the tension falls and the ambient is constant after arrival, so
    // TR(t) cannot exceed its value at the end of the depress ramp.
    let prof = Profile::new()
        .then(Segment::hold(100.0, 14.7, 0.0))
        .then(Segment::ramp(30.0, 14.7, 4.3, 0.0))
        .then(Segment::hold(400.0, 4.3, 0.0));
    let tr = prof.trace(360.0, P0, Vapour::Dry, 4000);
    let (imax, _) = tr.iter().enumerate()
        .fold((0, 0.0), |m, (i, v)| if v.1 / v.2 > m.1 { (i, v.1 / v.2) } else { m });
    assert!((tr[imax].0 - 130.0).abs() < 1e-9, "peak at {}", tr[imax].0);
}

#[test]
fn zero_prebreathe_cabin_limit() {
    // p_cabin = ppO2 + TR Ps leaves exactly TR at suit pressure
    let (ppo2, ps, tr) = (3.08, 4.3, 1.65);
    let pc = ppo2 + tr * ps;
    let fn2 = 1.0 - ppo2 / pc;
    let p = inspired_n2(pc, fn2, Vapour::Dry);
    assert!(rel(p / ps, tr) < 1e-14);
}
