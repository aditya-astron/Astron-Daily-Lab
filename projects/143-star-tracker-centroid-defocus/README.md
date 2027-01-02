# 143 - Star tracker centroiding: pixel-phase bias, noise and optimal defocus

## Problem

A star tracker with 1024 px across a 20 deg field (70.3 arcsec/px) finds
star positions by centroiding. How far should the optics be defocused, and
how big should the centroid window be? A sharp PSF locks the centre of mass to
pixel centres (the S-curve bias). A wide PSF spreads the light over pixels
that add background and read noise, and the window cuts off its tails. The
study works this out for a bright star (30000 e-) and a dim star (3000 e-)
with 30 e-/px background and 15 e- read noise. It then compares the centre
of mass with a Gaussian maximum-likelihood fit and with an S-curve-corrected
3x3 centroid.

## Approach

The PSF is a Gaussian of width `s` (pixels) integrated over square pixels,
so pixel `k` gets `F_k = Phi((k + 1/2 - x0)/s) - Phi((k - 1/2 - x0)/s)`.

**Infinite-window bias.** Poisson summation of `sum k F_k`: the pixel sinc is
zero at every non-zero integer frequency, so the total flux has no ripple and
only the first moment does. This gives the exact series

    xc - x0 = sum_m (-1)^m / (pi m) exp(-2 pi^2 s^2 m^2) sin(2 pi m x0)

with RMS about `exp(-2 pi^2 s^2)/(pi sqrt 2)` from the first harmonic.

**Finite window.** The `w x w` window is centred on the brightest pixel.
Because the PSF is separable, the y truncation cancels in the ratio and the
bias is the 1-D windowed moment. The noise is the linearised centroid variance

    var = sum (k - xc)^2 (mu + sr^2) / S^2

which collapses to a 1-D sum by separability. Bias and noise are both
averaged over uniform sub-pixel phase. The optimum `s` comes from a grid
search refined with a bounded scalar search, because the 3x3 curve has two
minima.

**Bound and fit.** The Cramer-Rao bound on (x0, y0) uses the shifted-Poisson
model `n + sr^2 ~ Poisson(mu + sr^2)`. The Gaussian fit estimates (x, y, N)
by vectorised Fisher scoring under the same likelihood.

**S-curve correction.** `x = xc - b_w(x)` is solved by fixed-point iteration
with an assumed width. After correction the noise scales by `dx/dxc`.

## Verification (`test_centroid.py`, 20 tests)

- The series matches a 121-pixel direct sum to 1e-13 for s = 0.25 to 1.2 px.
  The s = 0.5 px first harmonic checks by hand: e^-4.935/pi = 2.289e-3 px.
- The bias is odd in x0 and tends to -x0 for a point-like PSF.
- The separable variance equals the direct 2-D sum to 1e-12. With no
  background it reduces to (s^2 + 1/12)/N.
- The CRLB tends to s^2/N for a well-sampled, shot-limited star (within 1 %).
- 40000-frame Monte Carlo of the centre of mass: variance within 3 % and mean
  within 4 standard errors of the predicted S-curve.
- The Gaussian fit reaches the CRLB within 6 %, unbiased. With the true width,
  the S-curve correction inverts the bias to 1e-10 px.
- `study.py` also checks each optimum by Monte Carlo (20000 frames at random
  phases). Centre-of-mass results agree to 0.5 % and the corrected estimator
  to 1 %.

## Results (from `sample_output.txt`)

Per-axis RMS error, in millipixels (1 mpx = 0.070 arcsec):

| Estimator | Bright star | Dim star |
|---|---|---|
| 3x3 centre of mass, best s | 11.2 at s = 0.43 | 19.8 at s = 0.42 |
| 5x5 centre of mass, best s | 5.3 at s = 0.53 (0.37 arcsec) | 39.8 at s = 0.47 |
| 7x7 centre of mass, best s | 8.3 at s = 0.53 | 76.0 at s = 0.47 |
| 3x3 with S-curve correction, width known to 10 % | - | 17.7 at s = 0.42 |
| CRLB minimum (Gaussian fit reaches it) | 2.5 at s = 0.26 | 11.3 at s = 0.30 |

- With an unbounded window the S-curve is negligible by s = 0.5 px
  (1.6 mpx RMS), and it falls off as exp(-2 pi^2 s^2). In a real window,
  truncation takes over instead. A 3x3 window never gets below 10.7 mpx of
  bias: the floor is at s = 0.427 px, where truncation and pixel locking
  partly cancel. A 5x5 window keeps the bias under 1 mpx from s = 0.53 to
  0.6 px.
- The best window depends on star brightness. For the bright star the
  5x5 window is best, because the bias limits the 3x3 window. For the dim
  star the 3x3 window is best by a factor of 2: each extra pixel adds
  sqrt(B + sr^2) = 16.0 e- of noise, and that dominates. The best defocus for
  the centre of mass is s = 0.42-0.53 px in every case.
- The CRLB is lowest at a sharper PSF (s = 0.26-0.30 px). A Gaussian fit
  reaches the bound, but only if it knows the width. A 10 % width error at
  s = 0.35 px costs 9-14 mpx of bias, which is more than the noise. At
  0.5-0.7 px the same error costs 0.2-3 mpx. So even for a fitting tracker
  s of about 0.5 px is the robust choice: 3.7 mpx against a bound of 2.5.
- The S-curve correction cuts the dim-star 3x3 error from 19.8 to 16.3 mpx
  if the width is known exactly. Allowing for a 10 % width uncertainty, it
  still gives 17.7 mpx at s = 0.42 px. A correction table for a width that is
  20 % off makes the error worse than no correction at s of 0.5 px or more.

## Run

    python3 -m pytest -q test_centroid.py
    python3 study.py

Needs numpy and scipy. The study runs in a few seconds.
