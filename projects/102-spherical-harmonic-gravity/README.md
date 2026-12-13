# 102 - Spherical harmonic gravity: pole-safe normalized Cunningham recursion and omission error

## Problem

Every precise orbit propagator evaluates the geopotential

    U = GM/r * sum_n (R/r)^n sum_m Pbar_nm(sin phi) (Cbar_nm cos m lam + Sbar_nm sin m lam)

and its gradient, thousands of times per orbit. Two practical questions:

1. How to evaluate the acceleration so that it is exact everywhere, including
   on the polar axis (polar and sun-synchronous orbits cross it), and does not
   overflow at high degree.
2. What truncation degree a mission actually needs at its altitude for a
   given acceleration accuracy.

## Approach

**Normalized Legendre functions** by the forward column recursion
(Holmes and Featherstone 2002):

    Pbar_mm = c_m cos(phi) Pbar_{m-1,m-1},  c_1 = sqrt(3), c_m = sqrt((2m+1)/2m)
    Pbar_nm = a_nm t Pbar_{n-1,m} - b_nm Pbar_{n-2,m}
    a_nm = sqrt((2n-1)(2n+1)/((n-m)(n+m))),  b_nm = sqrt((2n+1)(n+m-1)(n-m-1)/((2n-3)(n+m)(n-m)))

**Method 1, spherical gradient.** Differentiate U in (r, phi, lam) with
dPbar_nm/dphi = sqrt(k(n-m)(n+m+1)) Pbar_{n,m+1} - m tan(phi) Pbar_nm
(k = 1/2 for m = 0) and rotate to Cartesian. The east component has a
1/cos(phi) and is undefined on the axis.

**Method 2, Cunningham V/W recursion** (Montenbruck and Gill, sec. 3.2) in
normalized form. V_nm = (R/r)^(n+1) P_nm cos m lam and its sine twin are
polynomials in x R/r^2, y R/r^2, z R/r^2 with no angles. Scaling them as
Vbar = N_nm V_nm makes Cbar Vbar = C V, and the recursions keep exactly the
Holmes-Featherstone coefficients above. The Cartesian acceleration is the
standard combination of degree n+1, orders m-1, m, m+1 terms; the needed
normalization ratios N_nm / N_{n+1,k} are formed with log-gamma so nothing
overflows (unnormalized sectoral terms carry (2m-1)!! and overflow a double
at m = 151; the conversion factors 1/N_nn overflow at the same order).

**Omission error.** With fully normalized harmonics (unit mean square on the
sphere) and mean |grad_s Y_n|^2 = n(n+1) mean Y_n^2, the RMS over a sphere
of radius r of the acceleration from degrees n >= N+1 is

    <|a|^2> = sum_{n>N} (GM/r^2)^2 (R/r)^(2n) (n+1)(2n+1) sum_m (Cbar_nm^2 + Sbar_nm^2)

checked against exact Gauss-Legendre quadrature of the computed field. For
the degree table, degrees >= 4 follow Kaula's rule (each coefficient RMS
1e-5/n^2); degrees 2-3 use EGM2008 values (rounded).

## Results (from `sample_output.txt`)

- Legendre: matches scipy `lpmv` (with the Condon-Shortley phase removed) to
  1e-14; Gram matrix on a Gauss grid equals the identity to 2e-12 at degree 360.
- Degree 120 at 300 km: the two methods agree to 1.7e-13 m/s^2 on a 2.7e-2
  m/s^2 perturbation; acceleration equals the central-difference gradient of
  the potential to 2e-7 m/s^2 (difference rounding), and the trace of the
  gravity gradient is 5e-10 of GM/r^3 (Laplace). Point mass and the J2
  closed form are reproduced to 1e-14.
- At the pole the V/W recursion is finite and continuous. The spherical
  method with cos(phi) taken from x, y is fine to 1 um off the axis and nan on
  it. Rebuilding cos(phi) as sqrt(1 - sin^2 phi), as many implementations do,
  is already off by 1e-6 (relative to the horizontal acceleration) at 100 m
  from the axis and breaks down at 1 cm.
- Omission formula vs quadrature over 29 768 points: agreement to 6e-16.
- Truncation degree for RMS omission below a target (ideal Kaula field):

  | altitude | 1e-5 m/s^2 | 1e-6 | 1e-7 | 1e-8 |
  |---|---|---|---|---|
  | 300 km | 46 | 89 | 135 | 182 |
  | 400 km | 34 | 67 | 102 | 137 |
  | 800 km | 17 | 34 | 51 | 70 |
  | 1500 km | 9 | 18 | 28 | 38 |
  | GNSS 20 200 km | 2 | 2 | 3 | 4 |
  | GEO | 2 | 2 | 2 | 3 |

  The power per degree is attenuated by (R/r)^(2n): at 400 km that is a
  factor ~e every 8 degrees, so each 10x in accuracy costs about 35 more
  degrees, and evaluation cost grows as N^2. Real fields depart from Kaula's
  rule, so treat the table as a sizing estimate, not a specification.

## Run

    python3 -m pytest -q        # 12 tests, ~3 s
    python3 study.py            # full study, ~25 s

Requires numpy and scipy.

## Files

- `gravity.py` - Legendre recursion, spherical and Cunningham accelerations,
  Kaula fields, omission error, Gauss sphere grid.
- `test_gravity.py` - scipy cross-check, orthonormality, point mass, J2,
  method agreement, gradient of potential, Laplace, pole continuity,
  axisymmetry, omission formula on a grid, degree-360 run.
- `study.py` / `sample_output.txt` - the study above.

## References

- O. Montenbruck, E. Gill, *Satellite Orbits*, Springer 2000, sec. 3.2.
- S. A. Holmes, W. E. Featherstone, "A unified approach to the Clenshaw
  summation and the recursive computation of very high degree and order
  normalised associated Legendre functions", J. Geodesy 76, 2002.
- W. M. Kaula, *Theory of Satellite Geodesy*, 1966.
