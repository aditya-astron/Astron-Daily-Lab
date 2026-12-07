// Astron Built this AP
// Project 085 | Thermal analysis | Blackbody calibration cavity: effective emissivity and brightness-temperature error
// Author: Aditya (aditya-astron)
// Date: 2026-12-07 IST
//
// Planck spectral radiance (CODATA 2018 radiation constants) and its inverse.

pub const C1L: f64 = 1.191_042_972e-16; // 2 h c^2, W m^2 sr^-1
pub const C2: f64 = 1.438_776_877e-2; // h c / k, m K

/// Spectral radiance L_lambda(T), W m^-2 sr^-1 m^-1.
pub fn radiance(lambda: f64, t: f64) -> f64 {
    C1L / lambda.powi(5) / (C2 / (lambda * t)).exp_m1()
}

/// Brightness temperature of a spectral radiance.
pub fn brightness_temp(lambda: f64, l: f64) -> f64 {
    C2 / (lambda * (C1L / (lambda.powi(5) * l)).ln_1p())
}

/// dL/dT, used to turn small radiance errors into kelvin.
pub fn d_radiance_dt(lambda: f64, t: f64) -> f64 {
    let x = C2 / (lambda * t);
    radiance(lambda, t) * x / t / (1.0 - (-x).exp())
}
