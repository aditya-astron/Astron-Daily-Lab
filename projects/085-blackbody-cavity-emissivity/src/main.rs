// Astron Built this AP
// Project 085 | Thermal analysis | Blackbody calibration cavity: effective emissivity and brightness-temperature error
// Author: Aditya (aditya-astron)
// Date: 2026-12-07 IST
//
// Design study: on-board blackbody for a thermal-IR radiometer with a 30 mm
// beam. Walls painted with a diffuse black of eps = 0.90. The radiometer
// reads the bottom centre on axis in 3.7, 8.6, 10.8 and 12 um channels; the
// cavity is sized at 12 um, the worst one. Requirement: brightness
// temperature within 0.1 K of the bottom PRT at 300 K, with the instrument
// interior at 270 K reflecting in through the aperture and a 0.3 K axial
// gradient (mouth colder). How deep must the cavity be, and does an aperture
// lid buy length back?

use bb_cavity::cavity::{gouffe, Elem, Geometry, Kind, Mesh, Solver};
use bb_cavity::mc::{self, Shape, Source, Surface};
use bb_cavity::planck;
use bb_cavity::viewfactor::af_disk;
use std::f64::consts::PI;

const EPS: f64 = 0.90;
const LAMBDA: f64 = 12.0e-6;
const T_BB: f64 = 300.0;
const T_ENV: f64 = 270.0;
const DT_AX: f64 = 0.3;
const R_AP: f64 = 15.0; // mm
const SPEC_K: f64 = 0.1; // K

fn solver(g: Geometry, eps: f64) -> Solver {
    Solver::new(Mesh::new(g, 160, 60, 40), eps)
}

/// Linear axial gradient on the wall; lid at the mouth temperature.
fn temp_profile(g: Geometry, t_b: f64, dt: f64) -> impl Fn(&Elem) -> f64 {
    move |e: &Elem| match e.kind {
        Kind::Wall => t_b - dt * (1.0 - 0.5 * (e.a + e.b) / g.l),
        Kind::Lid | Kind::Hole => t_b - dt,
        Kind::Bottom => t_b,
    }
}

struct Budget {
    eps_h: f64,
    eps_n: f64,
    err_env: f64,
    err_grad: f64,
    err_tot: f64,
}

fn budget(g: Geometry, lambda: f64) -> Budget {
    let s = solver(g, EPS);
    let (eps_h, eps_n) = s.effective_emissivity();
    let iso = temp_profile(g, T_BB, 0.0);
    let grad = temp_profile(g, T_BB, DT_AX);
    Budget {
        eps_h,
        eps_n,
        err_env: s.brightness_temp(lambda, &iso, T_BB, T_ENV) - T_BB,
        err_grad: s.brightness_temp(lambda, &grad, T_BB, T_BB) - T_BB,
        err_tot: s.brightness_temp(lambda, &grad, T_BB, T_ENV) - T_BB,
    }
}

fn main() {
    println!("Blackbody calibration cavity: effective emissivity and brightness-temperature error");
    println!(
        "wall eps {EPS}, lambda {:.1} um, T {T_BB} K, env {T_ENV} K, gradient {DT_AX} K\n",
        LAMBDA * 1e6
    );

    // ---------------------------------------------------------------- checks
    println!("== 1. Verification ==");
    let f = af_disk(1.0, 1.0, 1.0) / PI;
    println!(
        "equal disks R = h: F = {f:.12}  (closed form (3 - sqrt 5)/2 = {:.12})",
        (3.0 - 5f64.sqrt()) / 2.0
    );
    let g = Geometry {
        r: 1.0,
        l: 6.0,
        ra: 0.6,
    };
    let m = Mesh::new(g, 160, 60, 40);
    println!(
        "mesh {} elements, max |sum_j F_ij - 1| = {:.1e}",
        m.n(),
        m.closure_error()
    );

    println!("\nsphere cavity, diffuse: Monte Carlo vs exact eps/(1-(1-eps)(1-f))");
    println!("  eps  alpha   exact      MC         sigma     z");
    for &(e, a) in &[(0.5, 30.0), (0.9, 30.0), (0.9, 60.0)] {
        let alpha = f64::to_radians(a);
        let ex = mc::sphere_exact(e, alpha);
        let (m, s) = mc::effective_emissivity(
            Shape::Sphere { r: 1.0, alpha },
            Surface { eps: e, spec: 0.0 },
            Source::Hemispherical,
            4_000_000,
            11,
        );
        println!(
            "  {e:.2}  {a:4.0}  {ex:.6}  {m:.6}  {s:.1e}  {:+.2}",
            (m - ex) / s
        );
    }

    println!("\ndiffuse cylinder, radiosity (exact view factors) vs Monte Carlo, eps {EPS}");
    println!(
        "  L/D   Ra/R  eps_h rad  eps_h MC   z      eps_n rad  eps_n MC   z      1-eps_h Kirchhoff"
    );
    for (k, &(ld, rr)) in [(1.0, 1.0), (2.0, 1.0), (2.0, 0.5), (4.0, 0.75)]
        .iter()
        .enumerate()
    {
        let seed = 20 + 2 * k as u64;
        let g = Geometry {
            r: 1.0,
            l: 2.0 * ld,
            ra: rr,
        };
        let s = solver(g, EPS);
        let (eh, en) = s.effective_emissivity();
        let rho = s.hemispherical_reflectance();
        let shape = Shape::Cylinder {
            r: 1.0,
            l: g.l,
            ra: rr,
            cone_h: 0.0,
        };
        let surf = Surface {
            eps: EPS,
            spec: 0.0,
        };
        let (mh, sh) =
            mc::effective_emissivity(shape, surf, Source::Hemispherical, 4_000_000, seed);
        let (mn, sn) = mc::effective_emissivity(
            shape,
            surf,
            Source::Axial { spot: 0.0 },
            4_000_000,
            seed + 1,
        );
        println!(
            "  {ld:.1}   {rr:.2}  {eh:.6}   {mh:.6}  {:+.2}   {en:.6}   {mn:.6}  {:+.2}   {:.1e}",
            (mh - eh) / sh,
            (mn - en) / sn,
            (1.0 - rho - eh).abs()
        );
    }

    println!("\nmesh convergence, L/D 3, Ra/R 0.6 (1 - eps)");
    println!("  n_wall n_bot n_lid   1-eps_h        1-eps_n");
    let g = Geometry {
        r: 1.0,
        l: 6.0,
        ra: 0.6,
    };
    for k in [1usize, 2, 4, 8] {
        let s = Solver::new(Mesh::new(g, 20 * k, 8 * k, 5 * k), EPS);
        let (eh, en) = s.effective_emissivity();
        println!(
            "  {:6} {:5} {:5}   {:.6e}   {:.6e}",
            20 * k,
            8 * k,
            5 * k,
            1.0 - eh,
            1.0 - en
        );
    }

    // ------------------------------------------------------------- Gouffe
    println!("\n== 2. Gouffe's approximation vs exact (hemispherical) ==");
    println!("Gouffe tends to 1 with depth; the hemispherical value of an open tube does not.");
    println!(
        "  eps   L/D  Ra/R   eps_h      eps_n      Gouffe     (1-G)/(1-eps_h)  (1-G)/(1-eps_n)"
    );
    for &e in &[0.7, 0.9] {
        for &rr in &[1.0, 0.5] {
            for &ld in &[1.0, 2.0, 4.0, 6.0] {
                let g = Geometry {
                    r: 1.0,
                    l: 2.0 * ld,
                    ra: rr,
                };
                let (eh, en) = solver(g, e).effective_emissivity();
                let go = gouffe(&g, e);
                println!(
                    "  {e:.2}  {ld:.0}    {rr:.2}   {eh:.6}   {en:.6}   {go:.6}   {:6.3}           {:6.3}",
                    (1.0 - go) / (1.0 - eh),
                    (1.0 - go) / (1.0 - en)
                );
            }
        }
    }

    // ------------------------------------------------------- error budget
    println!("\n== 3. Brightness-temperature error vs depth, 30 mm aperture, open cavity ==");
    let dl = planck::d_radiance_dt(LAMBDA, T_BB);
    let k_env = (planck::radiance(LAMBDA, T_BB) - planck::radiance(LAMBDA, T_ENV)) / dl;
    println!("at {:.1} um: (L(T) - L(Tenv)) / (dL/dT) = {k_env:.2} K, so dT_env ~ -{k_env:.1} (1 - eps_n)", LAMBDA * 1e6);
    println!("  L/D   eps_h     eps_n      dT_env   dT_grad  dT_total  (K)");
    for &ld in &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0] {
        let g = Geometry {
            r: R_AP,
            l: 2.0 * R_AP * ld,
            ra: R_AP,
        };
        let b = budget(g, LAMBDA);
        println!(
            "  {ld:.1}   {:.5}   {:.6}   {:+.4}  {:+.4}  {:+.4}",
            b.eps_h, b.eps_n, b.err_env, b.err_grad, b.err_tot
        );
    }

    println!("\n== 4. Minimum depth for |dT| <= {SPEC_K} K, aperture radius fixed at {R_AP} mm ==");
    println!(
        "  Ra/R  R mm   L mm    L/D    eps_n      dT_env   dT_grad  dT_total  wall+bottom+lid cm^2"
    );
    let mut chosen = None;
    for &rr in &[1.0, 0.75, 0.6, 0.5] {
        let r = R_AP / rr;
        let err = |l: f64| budget(Geometry { r, l, ra: R_AP }, LAMBDA).err_tot.abs() - SPEC_K;
        let (mut lo, mut hi) = (2.0, 400.0);
        assert!(err(hi) < 0.0 && err(lo) > 0.0);
        while hi - lo > 0.01 {
            let mid = 0.5 * (lo + hi);
            if err(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let g = Geometry { r, l: hi, ra: R_AP };
        let b = budget(g, LAMBDA);
        let area = (2.0 * PI * r * hi + 2.0 * PI * r * r - PI * R_AP * R_AP) / 100.0;
        println!(
            "  {rr:.2}  {r:5.1}  {hi:6.1}  {:.2}   {:.6}   {:+.4}  {:+.4}  {:+.4}   {area:.0}",
            hi / (2.0 * r),
            b.eps_n,
            b.err_env,
            b.err_grad,
            b.err_tot
        );
        if rr == 1.0 {
            chosen = Some(g);
        }
    }
    let g = chosen.unwrap();

    println!(
        "\nchosen: open cavity, R {:.1} mm, L {:.1} mm; all channels:",
        g.r, g.l
    );
    println!("  lambda um   eps_n      dT_env   dT_grad  dT_total");
    for &lam in &[3.7e-6, 8.6e-6, 10.8e-6, 12.0e-6] {
        let b = budget(g, lam);
        println!(
            "  {:5.1}       {:.6}   {:+.4}  {:+.4}  {:+.4}",
            lam * 1e6,
            b.eps_n,
            b.err_env,
            b.err_grad,
            b.err_tot
        );
    }

    // --------------------------------------------------- specular coatings
    println!(
        "\n== 5. Partly specular paint (Monte Carlo), chosen cavity, axial spot radius 5 mm =="
    );
    let cone_h = g.r / f64::tan(f64::to_radians(60.0)); // 120 deg included angle
    println!(
        "flat bottom vs 120 deg cone added below the same cylinder (cone height {cone_h:.1} mm)"
    );
    println!("specular fraction applies to every surface");
    println!("  bottom spec   eps_h      eps_spot   sigma     dT_env K");
    for &(cone, sp) in &[
        (0.0, 0.0),
        (0.0, 0.3),
        (0.0, 1.0),
        (cone_h, 0.0),
        (cone_h, 0.3),
        (cone_h, 1.0),
    ] {
        let shape = Shape::Cylinder {
            r: g.r,
            l: g.l,
            ra: g.ra,
            cone_h: cone,
        };
        let surf = Surface { eps: EPS, spec: sp };
        let (eh, _) = mc::effective_emissivity(
            shape,
            surf,
            Source::Hemispherical,
            4_000_000,
            31 + (10.0 * sp) as u64 + cone as u64,
        );
        let (en, sn) = mc::effective_emissivity(
            shape,
            surf,
            Source::Axial { spot: 5.0 },
            4_000_000,
            61 + (10.0 * sp) as u64 + cone as u64,
        );
        println!(
            "  {}  {sp:.1}    {eh:.5}    {en:.5}    {sn:.1e}   {:+.3}",
            if cone > 0.0 { "cone" } else { "flat" },
            -k_env * (1.0 - en)
        );
    }
}
