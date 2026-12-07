// Astron Built this AP
// Project 085 | Thermal analysis | Blackbody calibration cavity: effective emissivity and brightness-temperature error
// Author: Aditya (aditya-astron)
// Date: 2026-12-07 IST
//
// Monte Carlo ray tracer, written independently of the view-factor model.
//
// By reciprocity, the effective emissivity of an isothermal cavity in a given
// set of directions equals its absorptance for radiation entering along the
// same set of directions. So rays are fired in through the aperture and the
// fraction absorbed is counted. Walls absorb with probability eps; otherwise
// they reflect specularly with probability s and diffusely (Lambertian) with
// probability 1 - s.
//
// The cavity is convex (cylinder, optionally capped by a cone), so the next
// hit is simply the nearest exit from each convex piece.

use std::f64::consts::PI;

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn add(a: V3, b: V3, t: f64) -> V3 {
    [a[0] + t * b[0], a[1] + t * b[1], a[2] + t * b[2]]
}
fn norm(a: V3) -> V3 {
    let n = dot(a, a).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

/// xoshiro256** seeded through splitmix64.
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Rng {
            s: [next(), next(), next(), next()],
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        let r = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }
    /// Uniform on [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Cosine-weighted direction about unit normal n.
fn lambertian(rng: &mut Rng, n: V3) -> V3 {
    let u1 = rng.uniform();
    let phi = 2.0 * PI * rng.uniform();
    let st = u1.sqrt();
    let (x, y, z) = (st * phi.cos(), st * phi.sin(), (1.0 - u1).sqrt());
    // orthonormal basis (Frisvad / Duff et al.)
    let sign = 1.0f64.copysign(n[2]);
    let a = -1.0 / (sign + n[2]);
    let b = n[0] * n[1] * a;
    let t1 = [1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]];
    let t2 = [b, sign + n[1] * n[1] * a, -n[1]];
    norm([
        x * t1[0] + y * t2[0] + z * n[0],
        x * t1[1] + y * t2[1] + z * n[1],
        x * t1[2] + y * t2[2] + z * n[2],
    ])
}

#[derive(Clone, Copy, Debug)]
pub struct Surface {
    pub eps: f64,
    pub spec: f64, // specular fraction of the reflected part
}

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    /// Aperture at z = 0, wall to z = l, then flat bottom (cone_h = 0) or a
    /// cone with apex at z = l + cone_h.
    Cylinder {
        r: f64,
        l: f64,
        ra: f64,
        cone_h: f64,
    },
    /// Sphere of radius r about the origin, hole is the cap z < -r cos(alpha).
    Sphere { r: f64, alpha: f64 },
}

#[derive(Clone, Copy, Debug)]
pub enum Source {
    /// Diffuse over the whole aperture: hemispherical effective emissivity.
    Hemispherical,
    /// Rays parallel to the axis, uniform over a central spot of this radius
    /// (0 = a single pencil on the axis): what a narrow-field radiometer sees.
    Axial { spot: f64 },
}

const T_MIN: f64 = 1e-9;

fn reflect(rng: &mut Rng, d: V3, n: V3, s: &Surface) -> Option<V3> {
    if rng.uniform() < s.eps {
        return None;
    }
    if rng.uniform() < s.spec {
        Some(norm(add(d, n, -2.0 * dot(d, n))))
    } else {
        Some(lambertian(rng, n))
    }
}

/// Largest root of a t^2 + b t + c = 0 in the forward direction (exit of a
/// convex quadric from inside), or infinity.
fn exit_root(a: f64, b: f64, c: f64) -> f64 {
    if a.abs() < 1e-14 {
        return if b.abs() > 0.0 && -c / b > T_MIN {
            -c / b
        } else {
            f64::INFINITY
        };
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return f64::INFINITY;
    }
    let q = -0.5 * (b + b.signum() * disc.sqrt());
    let (t1, t2) = (q / a, if q != 0.0 { c / q } else { 0.0 });
    let (lo, hi) = if t1 < t2 { (t1, t2) } else { (t2, t1) };
    if hi > T_MIN {
        if lo > T_MIN {
            lo
        } else {
            hi
        }
    } else {
        f64::INFINITY
    }
}

/// Trace one ray; true if absorbed.
fn trace_cylinder(
    rng: &mut Rng,
    mut p: V3,
    mut d: V3,
    r: f64,
    l: f64,
    ra: f64,
    cone_h: f64,
    s: &Surface,
) -> bool {
    let k2 = if cone_h > 0.0 {
        (r / cone_h).powi(2)
    } else {
        0.0
    };
    let za = l + cone_h;
    for _ in 0..100_000 {
        // infinite cylinder: we are inside, so the exit is the larger root
        let a = d[0] * d[0] + d[1] * d[1];
        let b = 2.0 * (p[0] * d[0] + p[1] * d[1]);
        let c = p[0] * p[0] + p[1] * p[1] - r * r;
        let t_cyl = if a > 1e-14 {
            let disc = (b * b - 4.0 * a * c).max(0.0);
            (-b + disc.sqrt()) / (2.0 * a)
        } else {
            f64::INFINITY
        };
        let t_top = if d[2] < 0.0 {
            -p[2] / d[2]
        } else {
            f64::INFINITY
        };
        let t_bot = if cone_h == 0.0 {
            if d[2] > 0.0 {
                (l - p[2]) / d[2]
            } else {
                f64::INFINITY
            }
        } else {
            // cone x^2 + y^2 = k^2 (za - z)^2, lower nappe only
            let w = za - p[2];
            let a = a - k2 * d[2] * d[2];
            let b = b + 2.0 * k2 * w * d[2];
            let c = c + r * r - k2 * w * w;
            let t = exit_root(a, b, c);
            if t.is_finite() && p[2] + t * d[2] <= za {
                t
            } else {
                f64::INFINITY
            }
        };
        let (t, which) = [(t_cyl, 0), (t_top, 1), (t_bot, 2)]
            .into_iter()
            .filter(|x| x.0 > T_MIN)
            .fold(
                (f64::INFINITY, 3),
                |acc, x| if x.0 < acc.0 { x } else { acc },
            );
        assert!(which < 3, "ray lost");
        p = add(p, d, t);
        let n: V3 = match which {
            0 => [-p[0] / r, -p[1] / r, 0.0],
            1 => {
                if p[0] * p[0] + p[1] * p[1] < ra * ra {
                    return false; // escaped through the aperture
                }
                [0.0, 0.0, 1.0]
            }
            _ => {
                if cone_h == 0.0 {
                    [0.0, 0.0, -1.0]
                } else {
                    norm([-p[0], -p[1], -k2 * (za - p[2])])
                }
            }
        };
        match reflect(rng, d, n, s) {
            None => return true,
            Some(nd) => d = nd,
        }
    }
    true
}

fn trace_sphere(rng: &mut Rng, mut p: V3, mut d: V3, r: f64, z_hole: f64, s: &Surface) -> bool {
    for _ in 0..100_000 {
        let b = dot(p, d);
        let c = dot(p, p) - r * r;
        let t = -b + (b * b - c).max(0.0).sqrt();
        p = add(p, d, t);
        if p[2] < z_hole {
            return false;
        }
        let n = [-p[0] / r, -p[1] / r, -p[2] / r];
        match reflect(rng, d, n, s) {
            None => return true,
            Some(nd) => d = nd,
        }
    }
    true
}

/// Fraction of rays absorbed and its binomial standard error.
pub fn effective_emissivity(
    shape: Shape,
    surf: Surface,
    src: Source,
    rays: u64,
    seed: u64,
) -> (f64, f64) {
    let mut rng = Rng::new(seed);
    let mut hits = 0u64;
    for _ in 0..rays {
        let (ap_r, z0) = match shape {
            Shape::Cylinder { ra, .. } => (ra, 0.0),
            Shape::Sphere { r, alpha } => (r * alpha.sin(), -r * alpha.cos()),
        };
        let (p, d) = match src {
            Source::Hemispherical => {
                let rr = ap_r * rng.uniform().sqrt();
                let ph = 2.0 * PI * rng.uniform();
                (
                    [rr * ph.cos(), rr * ph.sin(), z0],
                    lambertian(&mut rng, [0.0, 0.0, 1.0]),
                )
            }
            Source::Axial { spot } => {
                let rr = spot * rng.uniform().sqrt();
                let ph = 2.0 * PI * rng.uniform();
                ([rr * ph.cos(), rr * ph.sin(), z0], [0.0, 0.0, 1.0])
            }
        };
        let absorbed = match shape {
            Shape::Cylinder { r, l, ra, cone_h } => {
                trace_cylinder(&mut rng, p, d, r, l, ra, cone_h, &surf)
            }
            Shape::Sphere { r, alpha } => trace_sphere(&mut rng, p, d, r, -r * alpha.cos(), &surf),
        };
        hits += absorbed as u64;
    }
    let e = hits as f64 / rays as f64;
    (e, (e * (1.0 - e) / rays as f64).sqrt())
}

/// Exact effective emissivity of a diffuse spherical cavity. Every wall point
/// sees any patch with F = A_patch / (4 pi R^2), so with f the hole's share
///     eps_eff = eps / (1 - (1 - eps)(1 - f)),  f = (1 - cos alpha) / 2.
pub fn sphere_exact(eps: f64, alpha: f64) -> f64 {
    let f = 0.5 * (1.0 - alpha.cos());
    eps / (1.0 - (1.0 - eps) * (1.0 - f))
}
