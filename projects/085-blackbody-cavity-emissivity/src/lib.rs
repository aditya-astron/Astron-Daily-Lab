// Astron Built this AP
// Project 085 | Thermal analysis | Blackbody calibration cavity: effective emissivity and brightness-temperature error
// Author: Aditya (aditya-astron)
// Date: 2026-12-07 IST
//
// Cylindrical blackbody cavity for on-board IR radiometer calibration.
//
//   viewfactor  exact axisymmetric view factors (disk/annulus/band algebra)
//   cavity      diffuse radiosity model, isothermal and spectral non-isothermal
//   mc          independent Monte Carlo ray tracer (diffuse, specular, cone bottom, sphere)
//   planck      spectral radiance and brightness temperature
//   linalg      dense LU solve

pub mod cavity;
pub mod linalg;
pub mod mc;
pub mod planck;
pub mod viewfactor;
