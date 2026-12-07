// Astron Built this AP
// Project 085 | Thermal analysis | Blackbody calibration cavity: effective emissivity and brightness-temperature error
// Author: Aditya (aditya-astron)
// Date: 2026-12-07 IST
//
// Every view factor inside a coaxial cylinder reduces to one closed form: the
// exchange between two parallel coaxial disks. Annuli follow by superposition
// and wall bands by the "flux through a virtual disk" argument, so the whole
// matrix is exact (no quadrature) and reciprocity holds by construction.
//
// Quantities here are A_i F_ij ("exchange areas"), which are symmetric.

use std::f64::consts::PI;

/// A1 F12 between coaxial parallel disks of radii r1, r2 a distance h apart.
///
/// The textbook form F12 = (X - sqrt(X^2 - 4 (r2/r1)^2)) / 2 cancels badly when
/// the disks are far apart. Rationalising gives
///     A1 F12 = 2 pi r1^2 r2^2 / (W + sqrt(W^2 - 4 r1^2 r2^2)),  W = h^2 + r1^2 + r2^2
/// which is symmetric, stable, and reduces to pi min(r1, r2)^2 at h = 0.
pub fn af_disk(r1: f64, r2: f64, h: f64) -> f64 {
    if r1 <= 0.0 || r2 <= 0.0 {
        return 0.0;
    }
    let a = r1 * r1;
    let b = r2 * r2;
    let w = h * h + a + b;
    // W^2 - 4 r1^2 r2^2 = (h^2 + (r1 - r2)^2)(h^2 + (r1 + r2)^2), no cancellation
    let disc = (h * h + (r1 - r2).powi(2)) * (h * h + (r1 + r2).powi(2));
    2.0 * PI * a * b / (w + disc.sqrt())
}

/// Exchange area between coaxial parallel annuli [a0,a1] and [b0,b1], gap h.
pub fn af_annulus(a0: f64, a1: f64, b0: f64, b1: f64, h: f64) -> f64 {
    af_disk(a1, b1, h) - af_disk(a0, b1, h) - af_disk(a1, b0, h) + af_disk(a0, b0, h)
}

/// View factor from a differential area on the axis to a coaxial parallel disk
/// of radius r at distance h.
pub fn f_point_disk(r: f64, h: f64) -> f64 {
    if r <= 0.0 {
        return 0.0;
    }
    r * r / (r * r + h * h)
}

/// pi r^2 - D(h): what leaves a disk of radius r without reaching the equal
/// coaxial disk at distance h (i.e. what escapes through the tube wall).
/// With s = h / r, 1 - F = 2 s / (sqrt(s^2 + 4) + s), exact and free of the
/// cancellation that pi r^2 - D(h) suffers for thin bands.
pub fn escape_equal_disks(r: f64, h: f64) -> f64 {
    let s = h / r;
    PI * r * r * 2.0 * s / ((s * s + 4.0).sqrt() + s)
}

/// A F between two bands [a,b] and [c,d] (b <= c) on the inside of a cylinder
/// of radius r. What band 1 sends to band 2 is what crosses the disk at b
/// towards band 2 minus what already crossed the disk at a:
///     AF = D(c-b) - D(d-b) - D(c-a) + D(d-a),  D(h) = af_disk(r, r, h)
/// evaluated through G(h) = pi r^2 - D(h) (the pi r^2 terms cancel).
pub fn af_band_band(r: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    let g = |h: f64| escape_equal_disks(r, h);
    g(d - b) + g(c - a) - g(c - b) - g(d - a)
}

/// A F of a band of height hgt to itself: A - 2 G(hgt), equivalently
///     F = 1 + h - sqrt(1 + h^2),  h = hgt / 2r.
pub fn af_band_self(r: f64, hgt: f64) -> f64 {
    2.0 * PI * r * hgt - 2.0 * escape_equal_disks(r, hgt)
}
