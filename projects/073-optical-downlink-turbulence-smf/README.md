# 073 - LEO Optical Downlink Through Turbulence: Aperture Averaging vs SMF Coupling

**Domain:** Laser/optical communication  **Language:** Python (numpy, scipy)

## Problem

A 1550 nm LEO downlink lands on a sea-level ground station under the HV5/7
turbulence profile. How big should the receive telescope be? A bigger aperture
averages out scintillation, so a photon-bucket receiver (large APD, multimode
fiber) always gains. A receiver that couples into single-mode fiber (coherent
detection, EDFA preamp) loses coupling once D passes r0. Where is the best
aperture for SMF, what does a fast steering mirror buy, and how much do the
usual closed-form approximations get wrong?

## Approach

**Profile and path integrals** (`turbulence.py`). Hufnagel-Valley Cn2(h);
`r0 = [0.423 k^2 sec z int Cn2 dh]^(-3/5)`,
`theta0 = [2.914 k^2 sec^(8/3) z int Cn2 h^(5/3) dh]^(-3/5)`.

**Scintillation with aperture averaging.** Weak-fluctuation (Rytov) plane wave,
Kolmogorov spectrum, Airy-pattern aperture filter. Each layer's contribution is
`0.8644 (z/k)^(5/6) A(q)` with `q = k D^2 / 4z`:

    A(q) = q^(5/6)/C_PT * int x^(-8/3) (1 - cos(x^2/q)) [2 J1(x)/x]^2 dx
    C_PT = -Gamma(-5/6) cos(5 pi/12) / 2 = 0.8644   ->  8 pi^2 0.033 C_PT = 2.2523
    A(q) -> C_INF q^(-7/6),  C_INF = 2 int t^(-2/3) J1^2 dt / C_PT = 1.5277

The last integral is Weber-Schafheitlin in closed form. Averaged over a
uniform path the coefficient is `(11/18) C_INF = 0.9336`, which recovers the
1.062 in the textbook fit `[1 + 1.062 q]^(-7/6)` (`1.0606` from first
principles). Fades are lognormal: `ln I_th = -s^2/2 + s Phi^-1(p)`,
`s^2 = ln(1 + sigma_I^2)`.

**SMF coupling** (`coupling.py`). Pupil field `exp(i phi)` overlapped with the
back-imaged fiber Gaussian, `beta = R/w`. No turbulence:
`eta0 = 2(1 - e^-beta^2)^2 / beta^2`, 0.8145 at beta = 1.1209. The exact mean
over Kolmogorov phase reduces to a triple integral

    <eta> = (4 beta^2/pi) int int x1 x2 e^(-beta^2 (x1^2+x2^2))
            int_0^2pi exp(-3.44 (R/r0)^(5/3) |x1 - x2 e^it|^(5/3)) dt dx1 dx2

and the Dikmelik-Davidson quadratic approximation replaces the angle integral
with `2 pi e^(-A_R(x1^2+x2^2)) I0(2 A_R x1 x2)`.

**Monte Carlo** for what has no closed form: the coupling distribution and the
effect of removing tip/tilt. Instead of FFT screens (whose low-order power,
the tilt, needs subharmonics and still comes out biased), the piston-removed
phase on the pupil pixels is sampled exactly from `C = -1/2 P Dm P`,
`Dm = 6.88 (r/r0)^(5/3)`. One eigendecomposition serves every D/r0 since
phi scales as `(D/r0)^(5/6)`. Scintillation and coupling samples are combined
as independent and the 1 % quantile of `D^2 eta I` taken.

## Verification

`pytest test_downlink.py` (26 tests, ~8 s):

- HV5/7 gives r0 = 4.96 cm and theta0 = 6.89 urad at 0.5 um, zenith (its
  name says 5 cm and 7 urad); lambda^(6/5) and sec^(-3/5) scaling exact.
- Rytov constant 2.2523 and C_PT checked by QAWF quadrature; A(q) agrees with
  adaptive quadrature to 1e-6 for q from 0.01 to 1000.
- Weber-Schafheitlin closed form vs quadrature; A(q) q^(7/6) / C_INF -> 1 with
  the error shrinking exactly 10^(1/3) per decade (next term is q^(-1/3)).
- Uniform-path average reproduces the 1.062 fit coefficient to 0.2 %.
- eta0 = 0.8145 at beta = 1.1209 (Dikmelik and Davidson: 81.45 %, 1.121);
  numeric angle integral matches the I0 form to 1e-10; <eta> ~ (r0/D)^2 for D >> r0.
- Sampled phase reproduces 6.88 (r/r0)^(5/3); Monte Carlo mean coupling within
  sampling error of the exact triple integral.

## Run

    pip install numpy scipy pytest
    pytest -q test_downlink.py
    python study.py          # ~1 min, output in sample_output.txt

## Results (20 deg elevation, r0 = 10.1 cm at 1550 nm, 1 % outage)

| D [cm] | D/r0 | sigma_I^2 | scint fade [dB] | bucket [dB] | SMF+FSM [dB] | SMF, no FSM [dB] |
|---|---|---|---|---|---|---|
| 10 | 0.99 | 0.254 | 5.30 | -5.30 | -6.83 | -20.87 |
| 20 | 1.97 | 0.145 | 4.01 | +2.01 | -1.24 | -26.54 |
| 25 | 2.47 | 0.109 | 3.47 | +4.49 | **-0.32** | -26.51 |
| 30 | 2.96 | 0.081 | 3.00 | +6.55 | -0.62 | -26.05 |
| 40 | 3.95 | 0.047 | 2.27 | +9.77 | -3.09 | -25.05 |
| 60 | 5.92 | 0.021 | 1.48 | +14.08 | -10.65 | -24.62 |

(power at 1 % outage relative to a 10 cm photon bucket at its mean)

- **SMF with tip/tilt correction peaks at D = 25 cm, about 2.5 r0.** Past that
  the mean coupling keeps falling only as (r0/D)^2, which area would cancel, but
  the 1 % tail of the coupling falls much faster (speckle: 0.19 at 25 cm, 0.0025
  at 60 cm), so a bigger telescope makes SMF worse at outage.
- **Without an FSM, SMF is hopeless here:** tilt alone takes 14 dB at D = r0
  and 20+ dB beyond. A fast steering mirror is not optional for SMF downlinks.
- At the SMF optimum a photon bucket of the same size is 4.8 dB better; at
  60 cm it is 25 dB better. Going much past 2-3 r0 with SMF needs adaptive optics.
- The quadratic structure-function approximation is 5 % high at D/r0 = 0.5 and
  7-8 % low by D/r0 = 4-6; re-optimising beta for turbulence gains 0.2-9 %.
- Scintillation index at 20 deg (sigma_R^2 = 0.45) is near the edge of weak
  fluctuation theory; below about 15 deg use a strong-fluctuation model.

Assumptions: plane-wave downlink, Kolmogorov (no inner/outer scale), amplitude
scintillation and pupil phase treated as independent, no pointing jitter or
background, HV5/7 measured from the receiver.
