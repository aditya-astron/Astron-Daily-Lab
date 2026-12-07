// Astron Built this AP
// Project 085 | Thermal analysis | Blackbody calibration cavity: effective emissivity and brightness-temperature error
// Author: Aditya (aditya-astron)
// Date: 2026-12-07 IST
//
// Diffuse gray radiosity model of a flat-bottomed cylindrical cavity with an
// optional aperture lid.
//
// Frame: aperture plane at z = 0, bottom at z = L, wall r = R for 0 < z < L.
// The lid is the annulus Ra <= r <= R at z = 0; the hole r < Ra is treated as
// a black surface at the environment temperature (zero for emissivity).
//
// Radiosity of element i (constant over the element):
//     J_i = eps E_i + rho ( sum_j F_ij J_j + F_i,hole J_env )
// Effective emissivities:
//     hemispherical  eps_h = sum_i A_i F_i,hole J_i / (A_hole E)   (all flux leaving)
//     normal         eps_n = J(p) / E at the bottom centre p, which is what a
//                    narrow-field radiometer on the axis sees. J(p) is evaluated
//                    from the solved field with exact point-to-element view
//                    factors, so it is not limited to the centre element's mean.

use crate::linalg::Lu;
use crate::planck;
use crate::viewfactor::{af_annulus, af_band_band, af_band_self, f_point_disk};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Wall,
    Bottom,
    Lid,
    Hole,
}

/// Wall: [a,b] is a z range. Bottom, Lid, Hole: [a,b] is a radius range.
#[derive(Clone, Copy, Debug)]
pub struct Elem {
    pub kind: Kind,
    pub a: f64,
    pub b: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub r: f64,
    pub l: f64,
    pub ra: f64,
}

impl Geometry {
    /// Total internal surface including the aperture opening.
    pub fn surface(&self) -> f64 {
        2.0 * PI * self.r * self.l + 2.0 * PI * self.r * self.r
    }
    pub fn hole_area(&self) -> f64 {
        PI * self.ra * self.ra
    }
}

pub struct Mesh {
    pub g: Geometry,
    pub elems: Vec<Elem>, // hole is last
    pub area: Vec<f64>,
    pub af: Vec<f64>, // exchange areas A_i F_ij, row-major, includes hole
    pub fp: Vec<f64>, // view factor bottom-centre point -> element
}

/// Nodes on [0,1] clustered at both ends; radiosity varies fastest near the
/// mouth and the bottom corner.
fn cosine_nodes(n: usize) -> Vec<f64> {
    (0..=n)
        .map(|k| 0.5 * (1.0 - (PI * k as f64 / n as f64).cos()))
        .collect()
}

impl Mesh {
    pub fn new(g: Geometry, n_wall: usize, n_bottom: usize, n_lid: usize) -> Mesh {
        assert!(g.ra > 0.0 && g.ra <= g.r && g.l > 0.0);
        let mut elems = Vec::new();
        for w in cosine_nodes(n_wall).windows(2) {
            elems.push(Elem {
                kind: Kind::Wall,
                a: g.l * w[0],
                b: g.l * w[1],
            });
        }
        // r = R sin(pi k / 2n): uniform in angle, so annuli thin out toward the rim
        let rb: Vec<f64> = (0..=n_bottom)
            .map(|k| g.r * (0.5 * PI * k as f64 / n_bottom as f64).sin())
            .collect();
        for w in rb.windows(2) {
            elems.push(Elem {
                kind: Kind::Bottom,
                a: w[0],
                b: w[1],
            });
        }
        if g.ra < g.r {
            for w in cosine_nodes(n_lid).windows(2) {
                let a = g.ra + (g.r - g.ra) * w[0];
                let b = g.ra + (g.r - g.ra) * w[1];
                elems.push(Elem {
                    kind: Kind::Lid,
                    a,
                    b,
                });
            }
        }
        elems.push(Elem {
            kind: Kind::Hole,
            a: 0.0,
            b: g.ra,
        });

        let n = elems.len();
        let area: Vec<f64> = elems
            .iter()
            .map(|e| match e.kind {
                Kind::Wall => 2.0 * PI * g.r * (e.b - e.a),
                _ => PI * (e.b * e.b - e.a * e.a),
            })
            .collect();
        let mut af = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let v = exchange(&g, &elems[i], &elems[j], i == j);
                af[i * n + j] = v;
                af[j * n + i] = v;
            }
        }
        let fp = elems.iter().map(|e| point_vf(&g, e)).collect();
        Mesh {
            g,
            elems,
            area,
            af,
            fp,
        }
    }

    pub fn n(&self) -> usize {
        self.elems.len()
    }

    pub fn hole(&self) -> usize {
        self.elems.len() - 1
    }

    /// Largest |sum_j F_ij - 1| over all rows.
    pub fn closure_error(&self) -> f64 {
        let n = self.n();
        (0..n)
            .map(|i| ((0..n).map(|j| self.af[i * n + j]).sum::<f64>() / self.area[i] - 1.0).abs())
            .fold(0.0, f64::max)
    }
}

fn exchange(g: &Geometry, e1: &Elem, e2: &Elem, same: bool) -> f64 {
    use Kind::*;
    let r = g.r;
    let planar_top = |k: Kind| k == Lid || k == Hole;
    match (e1.kind, e2.kind) {
        (Wall, Wall) => {
            if same {
                af_band_self(r, e1.b - e1.a)
            } else if e1.b <= e2.a {
                af_band_band(r, e1.a, e1.b, e2.a, e2.b)
            } else {
                af_band_band(r, e2.a, e2.b, e1.a, e1.b)
            }
        }
        // annulus in the aperture plane -> band [c,d]: crosses disk c minus crosses disk d
        (k, Wall) if planar_top(k) => top_to_band(r, e1, e2),
        (Wall, k) if planar_top(k) => top_to_band(r, e2, e1),
        (Bottom, Wall) => bottom_to_band(g, e1, e2),
        (Wall, Bottom) => bottom_to_band(g, e2, e1),
        (Bottom, k) if planar_top(k) => af_annulus(e1.a, e1.b, e2.a, e2.b, g.l),
        (k, Bottom) if planar_top(k) => af_annulus(e1.a, e1.b, e2.a, e2.b, g.l),
        _ => 0.0, // coplanar
    }
}

fn top_to_band(r: f64, ann: &Elem, band: &Elem) -> f64 {
    af_annulus(ann.a, ann.b, 0.0, r, band.a) - af_annulus(ann.a, ann.b, 0.0, r, band.b)
}

fn bottom_to_band(g: &Geometry, ann: &Elem, band: &Elem) -> f64 {
    af_annulus(ann.a, ann.b, 0.0, g.r, g.l - band.b)
        - af_annulus(ann.a, ann.b, 0.0, g.r, g.l - band.a)
}

fn point_vf(g: &Geometry, e: &Elem) -> f64 {
    match e.kind {
        Kind::Wall => f_point_disk(g.r, g.l - e.b) - f_point_disk(g.r, g.l - e.a),
        Kind::Lid | Kind::Hole => f_point_disk(e.b, g.l) - f_point_disk(e.a, g.l),
        Kind::Bottom => 0.0,
    }
}

/// Mesh plus a factorised radiosity operator for one wall emissivity.
pub struct Solver {
    pub mesh: Mesh,
    pub eps: f64,
    lu: Lu,
}

pub struct Field {
    pub j: Vec<f64>, // radiosity of the wall elements (hole excluded)
    pub j_hole: f64,
}

impl Solver {
    pub fn new(mesh: Mesh, eps: f64) -> Solver {
        let n = mesh.n() - 1;
        let nn = mesh.n();
        let rho = 1.0 - eps;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = -rho * mesh.af[i * nn + j] / mesh.area[i];
            }
            a[i * n + i] += 1.0;
        }
        let lu = Lu::new(n, a);
        Solver { mesh, eps, lu }
    }

    /// Solve with per-element blackbody exitance e_b and a black environment
    /// of exitance e_env filling the aperture.
    pub fn solve(&self, e_b: &[f64], e_env: f64) -> Field {
        let m = &self.mesh;
        let (n, nn, h) = (m.n() - 1, m.n(), m.hole());
        let rho = 1.0 - self.eps;
        let rhs: Vec<f64> = (0..n)
            .map(|i| self.eps * e_b[i] + rho * m.af[i * nn + h] / m.area[i] * e_env)
            .collect();
        Field {
            j: self.lu.solve(&rhs),
            j_hole: e_env,
        }
    }

    /// Radiosity at the bottom centre (that point emitting at exitance e_p).
    pub fn point_radiosity(&self, f: &Field, e_p: f64) -> f64 {
        let m = &self.mesh;
        let irr: f64 =
            (0..m.n() - 1).map(|i| m.fp[i] * f.j[i]).sum::<f64>() + m.fp[m.hole()] * f.j_hole;
        self.eps * e_p + (1.0 - self.eps) * irr
    }

    /// Flux leaving through the hole per unit hole area.
    pub fn hole_exitance(&self, f: &Field) -> f64 {
        let m = &self.mesh;
        let (nn, h) = (m.n(), m.hole());
        (0..nn - 1).map(|i| m.af[i * nn + h] * f.j[i]).sum::<f64>() / m.area[h]
    }

    /// (hemispherical, normal-at-centre) effective emissivity, isothermal walls.
    pub fn effective_emissivity(&self) -> (f64, f64) {
        let ones = vec![1.0; self.mesh.n() - 1];
        let f = self.solve(&ones, 0.0);
        (self.hole_exitance(&f), self.point_radiosity(&f, 1.0))
    }

    /// Cold cavity lit diffusely through the hole: hemispherical reflectance.
    /// Kirchhoff requires eps_h = 1 - rho_h.
    pub fn hemispherical_reflectance(&self) -> f64 {
        let zeros = vec![0.0; self.mesh.n() - 1];
        let f = self.solve(&zeros, 1.0);
        self.hole_exitance(&f)
    }

    /// Brightness temperature an on-axis radiometer at wavelength lambda reads
    /// off the bottom centre, with element temperatures from temp(elem) and a
    /// blackbody environment at t_env seen through the hole.
    pub fn brightness_temp<F: Fn(&Elem) -> f64>(
        &self,
        lambda: f64,
        temp: F,
        t_bottom: f64,
        t_env: f64,
    ) -> f64 {
        let m = &self.mesh;
        let e_b: Vec<f64> = m.elems[..m.n() - 1]
            .iter()
            .map(|e| PI * planck::radiance(lambda, temp(e)))
            .collect();
        let f = self.solve(&e_b, PI * planck::radiance(lambda, t_env));
        let jp = self.point_radiosity(&f, PI * planck::radiance(lambda, t_bottom));
        planck::brightness_temp(lambda, jp / PI)
    }
}

/// Gouffe's approximation, the classic hand estimate:
///     eps0 = eps / (eps (1 - s/S) + s/S),  eps_eff = eps0 (1 + k),
///     k = (1 - eps)(s/S - s/S0)
/// s = aperture area, S = internal surface including the aperture,
/// S0 = surface of a sphere whose diameter equals the cavity depth.
pub fn gouffe(g: &Geometry, eps: f64) -> f64 {
    let s = g.hole_area();
    let big_s = g.surface();
    let s0 = PI * g.l * g.l;
    let e0 = eps / (eps * (1.0 - s / big_s) + s / big_s);
    e0 * (1.0 + (1.0 - eps) * (s / big_s - s / s0))
}
