// Astron Built this AP
// Project 085 | Thermal analysis | Blackbody calibration cavity: effective emissivity and brightness-temperature error
// Author: Aditya (aditya-astron)
// Date: 2026-12-07 IST
//
// Closed forms and conservation laws first, then the radiosity model against
// the independent Monte Carlo tracer.

use bb_cavity::cavity::{gouffe, Elem, Geometry, Kind, Mesh, Solver};
use bb_cavity::mc::{self, Shape, Source, Surface};
use bb_cavity::planck;
use bb_cavity::viewfactor::*;
use std::f64::consts::PI;

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

#[test]
fn disk_view_factor_closed_forms() {
    // equal disks R = h: F = (3 - sqrt 5)/2
    close(
        af_disk(1.0, 1.0, 1.0) / PI,
        (3.0 - 5f64.sqrt()) / 2.0,
        1e-15,
    );
    // textbook form for unequal disks, where it is well conditioned
    let (r1, r2, h): (f64, f64, f64) = (0.7, 1.3, 0.9);
    let (a, b) = (r1 / h, r2 / h);
    let x = 1.0 + (1.0 + b * b) / (a * a);
    let f = 0.5 * (x - (x * x - 4.0 * (b / a).powi(2)).sqrt());
    close(af_disk(r1, r2, h), PI * r1 * r1 * f, 1e-14);
    // reciprocity, touching limit, far-field limit A1 A2 / (pi h^2)
    close(af_disk(r1, r2, h), af_disk(r2, r1, h), 1e-15);
    close(af_disk(r1, r2, 0.0), PI * r1 * r1, 1e-15);
    let hf = 1e4;
    let far = (PI * r1 * r1) * (PI * r2 * r2) / (PI * hf * hf);
    close(af_disk(r1, r2, hf) / far, 1.0, 1e-7);
}

#[test]
fn band_self_view_factor() {
    // inside of an open tube to itself: F = 1 + h - sqrt(1 + h^2), h = H / D
    for &hh in &[0.01, 0.5, 2.0, 7.0] {
        let f = af_band_self(1.0, hh) / (2.0 * PI * hh);
        let h = hh / 2.0;
        close(f, 1.0 + h - (1.0 + h * h).sqrt(), 1e-12);
        // and the enclosure identity it was derived from
        let from_disks = 2.0 * PI * hh - 2.0 * (PI - af_disk(1.0, 1.0, hh));
        close(af_band_self(1.0, hh), from_disks, 1e-12);
    }
}

#[test]
fn point_view_factor_sums_to_one() {
    let g = Geometry {
        r: 1.0,
        l: 3.0,
        ra: 0.4,
    };
    let m = Mesh::new(g, 50, 20, 15);
    close(m.fp.iter().sum::<f64>(), 1.0, 1e-13);
}

#[test]
fn enclosure_closure_and_reciprocity() {
    for g in [
        Geometry {
            r: 1.0,
            l: 0.3,
            ra: 1.0,
        },
        Geometry {
            r: 2.0,
            l: 9.0,
            ra: 0.5,
        },
    ] {
        let m = Mesh::new(g, 80, 30, 20);
        assert!(m.closure_error() < 1e-11, "closure {}", m.closure_error());
        let n = m.n();
        for i in 0..n {
            for j in 0..n {
                assert_eq!(m.af[i * n + j], m.af[j * n + i]);
                assert!(m.af[i * n + j] > -1e-12);
            }
        }
    }
}

#[test]
fn kirchhoff_emission_equals_absorption() {
    for &(l, ra, e) in &[(1.0, 1.0, 0.5), (6.0, 0.6, 0.9), (12.0, 0.3, 0.95)] {
        let s = Solver::new(Mesh::new(Geometry { r: 1.0, l, ra }, 60, 25, 15), e);
        let (eh, _) = s.effective_emissivity();
        close(eh + s.hemispherical_reflectance(), 1.0, 1e-12);
    }
}

#[test]
fn limiting_cases() {
    // black walls
    let s = Solver::new(
        Mesh::new(
            Geometry {
                r: 1.0,
                l: 2.0,
                ra: 0.7,
            },
            40,
            15,
            10,
        ),
        1.0,
    );
    let (eh, en) = s.effective_emissivity();
    close(eh, 1.0, 1e-12);
    close(en, 1.0, 1e-12);
    // very shallow open cavity is just a flat plate
    let s = Solver::new(
        Mesh::new(
            Geometry {
                r: 1.0,
                l: 1e-4,
                ra: 1.0,
            },
            10,
            40,
            1,
        ),
        0.8,
    );
    let (eh, en) = s.effective_emissivity();
    close(eh, 0.8, 1e-4);
    close(en, 0.8, 1e-7);
    // nearly closed cavity
    let s = Solver::new(
        Mesh::new(
            Geometry {
                r: 1.0,
                l: 2.0,
                ra: 0.02,
            },
            60,
            25,
            40,
        ),
        0.8,
    );
    assert!(s.effective_emissivity().1 > 0.9999);
}

#[test]
fn isothermal_enclosure_is_a_blackbody() {
    // walls and environment at one temperature: radiance is Planckian no
    // matter what eps is (the second law check on the spectral path)
    let g = Geometry {
        r: 15.0,
        l: 40.0,
        ra: 9.0,
    };
    let s = Solver::new(Mesh::new(g, 60, 25, 15), 0.6);
    let tb = s.brightness_temp(10e-6, |_: &Elem| 293.15, 293.15, 293.15);
    close(tb, 293.15, 1e-9);
}

#[test]
fn small_error_matches_linearisation() {
    // dT ~ -(1 - eps_n)(L(T) - L(Tenv)) / (dL/dT) for isothermal walls
    let g = Geometry {
        r: 15.0,
        l: 80.0,
        ra: 15.0,
    };
    let s = Solver::new(Mesh::new(g, 120, 40, 1), 0.9);
    let (_, en) = s.effective_emissivity();
    let lam = 12e-6;
    let dt = s.brightness_temp(lam, |_: &Elem| 300.0, 300.0, 270.0) - 300.0;
    let lin = -(1.0 - en) * (planck::radiance(lam, 300.0) - planck::radiance(lam, 270.0))
        / planck::d_radiance_dt(lam, 300.0);
    close(dt / lin, 1.0, 2e-3);
}

#[test]
fn gradient_sign_and_temp_profile() {
    let g = Geometry {
        r: 15.0,
        l: 80.0,
        ra: 15.0,
    };
    let s = Solver::new(Mesh::new(g, 120, 40, 1), 0.9);
    let prof = |e: &Elem| match e.kind {
        Kind::Wall => 300.0 - 0.3 * (1.0 - 0.5 * (e.a + e.b) / g.l),
        _ => 300.0,
    };
    let tb = s.brightness_temp(12e-6, prof, 300.0, 300.0);
    assert!(tb < 300.0 && tb > 299.97);
}

#[test]
fn planck_round_trip_and_derivative() {
    for &(lam, t) in &[(3.7e-6, 250.0), (10.8e-6, 300.0), (12e-6, 330.0)] {
        close(
            planck::brightness_temp(lam, planck::radiance(lam, t)),
            t,
            1e-10,
        );
        let h = 1e-3;
        let num = (planck::radiance(lam, t + h) - planck::radiance(lam, t - h)) / (2.0 * h);
        close(planck::d_radiance_dt(lam, t) / num, 1.0, 1e-8);
    }
    // Wien peak at 2897.77 um K
    let t = 300.0;
    let peak = (0..20000)
        .map(|k| 5e-6 + k as f64 * 1e-9)
        .max_by(|a, b| {
            planck::radiance(*a, t)
                .partial_cmp(&planck::radiance(*b, t))
                .unwrap()
        })
        .unwrap();
    close(peak * t, 2.897771955e-3, 1e-9 * t);
}

#[test]
fn mesh_convergence() {
    let g = Geometry {
        r: 1.0,
        l: 6.0,
        ra: 0.6,
    };
    let e =
        |k: usize| Solver::new(Mesh::new(g, 40 * k, 16 * k, 10 * k), 0.9).effective_emissivity();
    let (a, b, c) = (e(1), e(2), e(4));
    // second order: successive differences shrink about 4x
    let r = (a.0 - b.0) / (b.0 - c.0);
    assert!(r > 3.0 && r < 5.0, "ratio {r}");
    close(b.1, c.1, 2e-7);
}

#[test]
fn monte_carlo_sphere_exact() {
    for (k, &(e, a)) in [(0.3, 20.0), (0.8, 45.0)].iter().enumerate() {
        let alpha = f64::to_radians(a);
        let ex = mc::sphere_exact(e, alpha);
        let (m, s) = mc::effective_emissivity(
            Shape::Sphere { r: 1.0, alpha },
            Surface { eps: e, spec: 0.0 },
            Source::Hemispherical,
            1_000_000,
            500 + k as u64,
        );
        assert!((m - ex).abs() < 4.0 * s, "{m} vs {ex}");
    }
}

#[test]
fn monte_carlo_matches_radiosity() {
    for (k, &(l, ra)) in [(3.0, 1.0), (5.0, 0.5)].iter().enumerate() {
        let g = Geometry { r: 1.0, l, ra };
        let (eh, en) = Solver::new(Mesh::new(g, 160, 60, 40), 0.85).effective_emissivity();
        let shape = Shape::Cylinder {
            r: 1.0,
            l,
            ra,
            cone_h: 0.0,
        };
        let surf = Surface {
            eps: 0.85,
            spec: 0.0,
        };
        let (mh, sh) = mc::effective_emissivity(
            shape,
            surf,
            Source::Hemispherical,
            2_000_000,
            700 + k as u64,
        );
        let (mn, sn) = mc::effective_emissivity(
            shape,
            surf,
            Source::Axial { spot: 0.0 },
            2_000_000,
            800 + k as u64,
        );
        assert!((mh - eh).abs() < 4.0 * sh, "hemi {mh} vs {eh}");
        assert!((mn - en).abs() < 4.0 * sn, "normal {mn} vs {en}");
    }
}

#[test]
fn specular_flat_bottom_returns_the_beam() {
    // a mirror-like flat bottom sends an axial beam straight back out: eps_n = eps
    let shape = Shape::Cylinder {
        r: 1.0,
        l: 4.0,
        ra: 1.0,
        cone_h: 0.0,
    };
    let (m, s) = mc::effective_emissivity(
        shape,
        Surface {
            eps: 0.9,
            spec: 1.0,
        },
        Source::Axial { spot: 0.3 },
        1_000_000,
        900,
    );
    assert!((m - 0.9).abs() < 4.0 * s);
}

#[test]
fn cone_bottom_traps_specular_beam() {
    // 120 deg cone: axial ray meets the cone at 60 deg incidence, then the
    // wall, so at least two reflections before it can leave
    let shape = Shape::Cylinder {
        r: 1.0,
        l: 4.0,
        ra: 1.0,
        cone_h: 1.0 / 3f64.sqrt(),
    };
    let (m, _) = mc::effective_emissivity(
        shape,
        Surface {
            eps: 0.9,
            spec: 1.0,
        },
        Source::Axial { spot: 0.3 },
        200_000,
        901,
    );
    assert!(m >= 0.99);
}

#[test]
fn gouffe_reasonable_for_shallow_cavity() {
    let g = Geometry {
        r: 1.0,
        l: 2.0,
        ra: 0.5,
    };
    let (eh, _) = Solver::new(Mesh::new(g, 80, 30, 20), 0.9).effective_emissivity();
    let go = gouffe(&g, 0.9);
    close((1.0 - go) / (1.0 - eh), 1.0, 0.1);
}
