# 141 - Kane damper nutation decay of a spinning spacecraft

**Domain:** Attitude control

## Problem

A 60 rpm spin-stabilised probe (A = 380, C = 450 kg m^2) leaves the upper
stage with a couple of degrees of tip-off nutation. A Kane damper (a sphere in
a viscous shell) is the passive fix. How fast does it work, what viscous
coefficient is best, how big must the sphere be, and how far can the classic
energy-sink estimate be trusted? And what happens when the same damper sits
on a body spinning about its minor axis (the Explorer 1 case)?

## Approach

`nutation.py` models a rigid body plus a sphere of inertia `j` coupled by a
viscous torque `c (W - w)`:

    J w' + w x J w =  c (W - w)
    j (W' + w x W) = -c (W - w)

Total angular momentum is exact and `T' = -c |W - w|^2`.

- **Exact linear modes (axisymmetric).** In complex transverse rates the
  linearisation reduces to one quadratic,
  `A j p^2 + (A c + j c + i j (A n - mu)) p + mu (n j - i c) = 0`,
  `mu = (C - A) n`. `c = 0` gives body nutation `i mu/A` and the free sphere
  `-i n`; `c -> inf` locks the sphere (`i mu/(A + j)`, no dissipation).
- **Full 6x6 linearisation** (analytic Jacobian, checked by finite
  differences) for triaxial bodies and for spin about any axis.
- **Energy sink.** Dissipation of the sphere driven at `n C/A` relative to the
  body, combined with `dT/dtheta` at fixed H, gives
  `theta'/theta = -c j^2 (C - A) n^2 C / (A^3 (c^2 + j^2 n^2 C^2/A^2))`,
  optimal at `c* = j n C/A` with rate `-j n (C - A)/(2 A^2)`.
- **Nonlinear DOP853** runs (rtol 1e-11) for decay rates, invariants and the
  minor-axis flat-spin transition.

## Results (from `sample_output.txt`)

- Probe with j = 0.5 kg m^2: exact optimum c* = 3.715 N m s, time constant
  1315 s; the energy sink gives 3.720 N m s and 1313 s. The quadratic, the
  6x6 eigenvalue and a nonlinear run from 1 deg agree (fit within 1.2e-4).
  |H| holds to 3e-14 and T falls monotonically.
- Decay rate is symmetric in log c about the optimum: 0.1 c* and 10 c* both
  give 6641 s. A damper that is too viscous locks and does nothing, exactly
  like one that is too thin.
- The energy-sink error is first order in j/A with a constant coefficient
  (0.92 j/A for this body): 0.1 % at j/A = 1e-3, 9 % at 0.1. For any
  practical damper it is good enough to size from.
- Sizing: 2 deg to 0.05 deg within 1 h needs j = 0.673 kg m^2 (exact 0.674).
  Because the rate scales with C - A, a near-sphere body (C/A = 1.02) would
  need 6.2 kg m^2, a 1.5 ratio only 0.25.
- Triaxial (360, 400, 450): 6x6 eigenvalue matches the nonlinear fit to
  1.3e-4; the axisymmetric formula with A = sqrt(A B) is 1 % off.
- Minor-axis spinner (12, 10, 8 kg m^2 about z): nutation grows at
  7.3e-3 1/s, the axis passes 45 deg at 589 s, and the body ends spinning
  about x with the sphere co-rotating. Final energy equals the minimum
  H^2 / (2 (A_max + j)) to 10 digits; the final decay matches the
  linearisation about x to 8e-5.

## Run

    pip install numpy scipy pytest
    python3 study.py                 # about 15 s
    python3 -m pytest -q test_nutation.py

## Sample output (excerpt)

    energy sink : c* = 3.7203 N m s, rate -7.614664e-04 1/s, tau 1313.3 s
    exact root  : c* = 3.7150 N m s, rate -7.605435e-04 1/s, tau 1314.8 s
    nonlinear DOP853 from 1 deg: theta(3000 s) = 0.1021 deg, fitted rate -7.606386e-04 (eig -7.605435e-04, rel +1.2e-04)
    required rate 1.0247e-03 1/s: j = 0.6728 (energy sink) vs 0.6739 kg m^2 (exact)
    T: 36.907557 -> 24.809195890 J, minimum H^2/(2 (A + j)) = 24.809195890 J, |H| drift 8.4e-13
