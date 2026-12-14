// Astron Built this AP
// Project 104 | ECLSS | EVA prebreathe design by tissue nitrogen ratio
// Author: Aditya (aditya-astron)
// Date: 2026-12-14 IST
//
// Design study: crew living at a 14.7 psia air atmosphere go out in a
// pure-O2 suit at 4.3 psia (or 5.8 or 8.2). How long must they breathe
// oxygen first, how far does a staged "campout" at reduced cabin pressure
// cut that, which cabin atmosphere removes prebreathe altogether, and how
// much does the answer depend on the single 360 min tissue the criterion
// is written for?

use prebreathe::{bisect, o2_minutes, Profile, Segment, Vapour};

const CABIN: f64 = 14.7; // psia
const F_N2_AIR: f64 = 0.79;
const TAU: f64 = 360.0; // controlling tissue half-time, min
const TR_LIM: f64 = 1.65; // design tissue ratio (parameter of the study)
const EMU: f64 = 4.3;
const SUITS: [(&str, f64); 3] = [("4.3", 4.3), ("5.8", 5.8), ("8.2", 8.2)];
const SUIT_RAMP: f64 = 30.0; // min, final depress to suit pressure on O2
const CABIN_RAMP: f64 = 20.0; // min, cabin depress to campout pressure
const MASK: f64 = 60.0; // min, O2 mask prebreathe before cabin depress

fn p_air() -> f64 {
    F_N2_AIR * CABIN
}

/// In-suit protocol: x min of O2 at cabin pressure, then the depress ramp
/// to suit pressure, also on O2.
fn in_suit(x: f64, suit: f64) -> Profile {
    Profile::new()
        .then(Segment::hold(x, CABIN, 0.0))
        .then(Segment::ramp(SUIT_RAMP, CABIN, suit, 0.0))
}

/// Staged protocol: optional O2 mask hour, cabin depress (on the mask if
/// worn, else on cabin gas), `hours` at the campout atmosphere, x min
/// in-suit O2, ramp to the suit.
fn staged(mask: bool, pc: f64, fn2: f64, hours: f64, x: f64) -> Profile {
    let mut p = Profile::new();
    if mask {
        p = p.then(Segment::hold(MASK, CABIN, 0.0));
    }
    p.then(Segment::ramp(CABIN_RAMP, CABIN, pc, if mask { 0.0 } else { fn2 }))
        .then(Segment::hold(hours * 60.0, pc, fn2))
        .then(Segment::hold(x, pc, 0.0))
        .then(Segment::ramp(SUIT_RAMP, pc, EMU, 0.0))
}

/// In-suit O2 minutes after the campout needed to reach TR_LIM at EMU
/// pressure (closed form: O2 washout ignores ambient, so the suit ramp
/// counts in full).
fn staged_x(mask: bool, pc: f64, fn2: f64, hours: f64) -> f64 {
    let before = staged(mask, pc, fn2, hours, 0.0);
    let n = before.segs.len();
    let pre = Profile { segs: before.segs[..n - 2].to_vec() };
    let p = pre.tension(TAU, p_air(), Vapour::Dry);
    (o2_minutes(p, TR_LIM * EMU, TAU) - SUIT_RAMP).max(0.0)
}

fn main() {
    let p0 = p_air();
    println!("EVA prebreathe by tissue N2 ratio");
    println!("cabin {CABIN} psia air (P_N2 {p0:.3}), controlling tissue {TAU} min, design TR {TR_LIM}");
    println!("suit depress ramp {SUIT_RAMP} min on O2; dry-gas convention unless noted\n");

    // 1. Hand check of the basic in-suit number.
    let hand = TAU / std::f64::consts::LN_2 * (p0 / (TR_LIM * EMU)).ln();
    println!("1. Hand check");
    println!("   t = tau/ln2 ln(P0 / (TR Ps)) = 519.38 * ln({:.3}/{:.4}) = {hand:.2} min O2 to reach TR {TR_LIM} at {EMU} psia\n",
        p0, TR_LIM * EMU);

    // 2. Single-stage in-suit O2 prebreathe from a 14.7 psia air cabin.
    println!("2. In-suit O2 prebreathe from 14.7 psia air: minutes at cabin pressure before the {SUIT_RAMP} min ramp");
    println!("   (total O2 time = table + {SUIT_RAMP}); closed form vs bisection on the full profile");
    println!("   suit psia | TR 1.40          | TR 1.50          | TR 1.65          | TR 1.80          | TR with none");
    for (name, ps) in SUITS {
        let mut line = format!("   {name:>9} |");
        for tr in [1.40, 1.50, 1.65, 1.80] {
            let cf = (o2_minutes(p0, tr * ps, TAU) - SUIT_RAMP).max(0.0);
            let f = |x: f64| in_suit(x, ps).tissue_ratio(TAU, p0, Vapour::Dry) - tr;
            let bs = if f(0.0) <= 0.0 { 0.0 } else { bisect(f, 0.0, 2000.0, 1e-9) };
            line += &format!(" {cf:7.2} / {bs:7.2} |");
        }
        let tr0 = in_suit(0.0, ps).tissue_ratio(TAU, p0, Vapour::Dry);
        line += &format!(" {tr0:.3}");
        println!("{line}");
    }
    println!();

    // 3. Cabin atmospheres that need no prebreathe at all.
    println!("3. Zero-prebreathe cabin: equilibrium N2 must satisfy P_N2 <= TR Ps, so p_cabin <= ppO2 + TR Ps");
    println!("   suit psia | ppO2 2.70: p_max  f_O2  | ppO2 3.08: p_max  f_O2");
    for (name, ps) in SUITS {
        let a = 2.70 + TR_LIM * ps;
        let b = 3.08 + TR_LIM * ps;
        println!("   {name:>9} |       {a:6.2}  {:5.3}  |       {b:6.2}  {:5.3}", 2.70 / a, 3.08 / b);
    }
    println!("   equilibrium TR of candidate cabins (no prebreathe, O2 during the ramp is ignored):");
    println!("   cabin               ppO2   P_N2  | TR@4.3 TR@5.8 TR@8.2");
    for (name, pc, fo2) in [("14.7 psia 21 %", 14.7, 0.21), ("10.2 psia 26.5 %", 10.2, 0.265),
        ("8.2 psia 34 %", 8.2, 0.34), ("7.6 psia 34 %", 7.6, 0.34)] {
        let pn2 = pc * (1.0 - fo2);
        println!("   {name:<18} {:5.2}  {pn2:5.2}  |  {:5.3}  {:5.3}  {:5.3}", pc * fo2, pn2 / 4.3, pn2 / 5.8, pn2 / 8.2);
    }
    println!();

    // 4. Staged campout trade.
    println!("4. Staged campout at 10.2 psia / 26.5 % O2 to a {EMU} psia suit, TR {TR_LIM}");
    println!("   x = in-suit O2 min at 10.2 psia before the {SUIT_RAMP} min ramp");
    println!("   hours | with {MASK} min mask: x   total O2 | no mask: x   total O2 | 8.2/34 % no mask: x");
    for h in [0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 48.0] {
        let xm = staged_x(true, 10.2, 0.735, h);
        let xn = staged_x(false, 10.2, 0.735, h);
        let x8 = staged_x(false, 8.2, 0.66, h);
        println!("   {h:5.0} |          {xm:7.1}   {:7.1}  |    {xn:7.1}  {:7.1}  |  {x8:7.1}",
            MASK + CABIN_RAMP + xm + SUIT_RAMP, xn + SUIT_RAMP);
    }
    let eq_x = (o2_minutes(10.2 * 0.735, TR_LIM * EMU, TAU) - SUIT_RAMP).max(0.0);
    println!("   10.2 psia equilibrium limit: x = {eq_x:.1} min");
    // spot check of the closed form against bisection on the whole profile
    let xb = bisect(|x| staged(true, 10.2, 0.735, 12.0, x).tissue_ratio(TAU, p0, Vapour::Dry) - TR_LIM,
        0.0, 600.0, 1e-10);
    println!("   12 h with mask: closed form {:.6} min, bisection {xb:.6} min\n", staged_x(true, 10.2, 0.735, 12.0));

    // 5. Sensitivity to the controlling tissue.
    let xa = o2_minutes(p0, TR_LIM * EMU, TAU) - SUIT_RAMP;
    let xs = staged_x(true, 10.2, 0.735, 12.0);
    let a = in_suit(xa, EMU);
    let b = staged(true, 10.2, 0.735, 12.0, xs);
    let p8 = 8.2 * 0.66;
    let c = Profile::new().then(Segment::ramp(SUIT_RAMP, 8.2, EMU, 0.0));
    println!("5. All protocols tuned to TR {TR_LIM} in the {TAU} min tissue; ratios in other tissues");
    println!("   A: in-suit {:.0} min O2 at 14.7 + ramp; B: mask + 12 h at 10.2 + {:.0} min; C: 8.2/34 % equilibrium, ramp only",
        xa + SUIT_RAMP, xs);
    println!("   half-time |   A      B      C");
    for tau in [5.0, 10.0, 20.0, 40.0, 80.0, 120.0, 180.0, 240.0, 360.0, 480.0, 600.0, 720.0] {
        println!("   {tau:9.0} | {:6.3} {:6.3} {:6.3}",
            a.tissue_ratio(tau, p0, Vapour::Dry),
            b.tissue_ratio(tau, p0, Vapour::Dry),
            c.tissue_ratio(tau, p8, Vapour::Dry));
    }
    let gap = |prof: &Profile, p: f64| prof.tissue_ratio(720.0, p, Vapour::Dry);
    let extra = o2_minutes(TR_LIM * EMU * gap(&a, p0) / TR_LIM, TR_LIM * EMU, 720.0);
    println!("   if the 720 min tissue governed protocol A it would need {extra:.0} min more O2\n");

    // 6. Water vapour convention.
    let alv = |x: f64| in_suit(x, EMU).tension(TAU, prebreathe::inspired_n2(CABIN, F_N2_AIR, Vapour::Alveolar), Vapour::Alveolar) / EMU - TR_LIM;
    let xalv = bisect(alv, 0.0, 1000.0, 1e-9);
    println!("6. Water vapour convention, in-suit to {EMU} psia at TR {TR_LIM}");
    println!("   dry P_N2 {p0:.3} psia: {:.1} min O2;  alveolar P_N2 {:.3} psia: {:.1} min O2 ({:.1} min less)",
        xa + SUIT_RAMP, prebreathe::inspired_n2(CABIN, F_N2_AIR, Vapour::Alveolar), xalv + SUIT_RAMP, xa - xalv);
    println!("   a limit quoted in one convention cannot be used with the other\n");

    // 7. Where the ratio peaks.
    let tr = a.trace(TAU, p0, Vapour::Dry, 2000);
    let (tmax, pmax, amb) = tr.iter().cloned().fold((0.0, 0.0, 1.0), |m, v| if v.1 / v.2 > m.1 / m.2 { v } else { m });
    println!("7. Peak ratio along protocol A: TR {:.4} at t = {tmax:.1} min (end of profile {:.1} min)",
        pmax / amb, a.duration());
}
