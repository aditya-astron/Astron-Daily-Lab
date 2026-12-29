# 135 - Farrow fractional-delay resampler: Lagrange vs least-squares design

## Problem

A ground-station demodulator samples at a fixed ADC rate (10 MS/s) but its
timing loop wants exactly 4 samples per symbol of a 2.3456 Msym/s downlink,
and a LEO pass adds a 23 ppm Doppler on the sample clock. Both need an
interpolator that produces x(n0 + mu) for a fractional phase mu that changes
every output. The Farrow structure does this with fixed FIR branches and a
Horner evaluation in mu. Which coefficients, how many taps N and what
polynomial order M give 60 dB interpolation SNR for the least multiplies,
and does the average-over-mu figure hold when Doppler makes mu dwell?

## Approach

Taps sit at offsets `x_k = k - (N/2 - 1)` and

    y(n0 + mu) = sum_k h_k(mu) x[n0 + x_k],   h_k(mu) = sum_m C[m,k] mu^m

so the cost is `N (M + 1) + M` multiplies per output. For a tone,
`E(w, mu) = sum_k h_k(mu) e^{j w x_k} - e^{j w mu}`, and for a flat spectrum
on `|w| < wp` with mu uniform the output error-to-signal ratio is

    J = (1/wp) int_0^wp int_0^1 |E|^2 dmu dw

- **Lagrange**: C from the expanded Lagrange basis (order N - 1). Leading
  error `(jw)^N / N! * prod_j (mu - x_j)`, so
  `J ~ wp^{2N} / ((2N + 1) N!^2) * int P(mu)^2`; for linear interpolation
  `J ~ wp^4 / 600`.
- **Least squares**: J is quadratic in C, so a Gauss-Legendre grid in
  (w, mu) turns it into one real least-squares problem in the N (M + 1)
  coefficients (built in `2 mu - 1` for conditioning). The design minimises
  exactly the error the resampler delivers on average.
- **Order limit**: with unlimited taps the best degree-M polynomial in mu is
  the per-frequency LS fit of `e^{j w mu}` on [0, 1]. Its residual
  (`mu_order_bound`) lower-bounds J for every N and, like a Legendre
  truncation, peaks at mu = 0 and 1.
- **Simulation**: an exactly periodic, equal-magnitude random-phase multitone
  whose value is known at any real t, so resampled output is compared with
  the true band-limited signal, not with another interpolator.

## Results

- Lagrange Farrow equals the product-form basis to 3e-16; J matches the
  asymptotic law to 0.1 % at wp = 0.02 pi and the linear hand estimate
  (47.90 vs 47.91 dB at 0.1 pi).
- With the same 8-tap, 7th-order structure, LS beats Lagrange by 26.3 dB at
  wp = 0.5 pi. Past M ~ N/2 extra order buys almost nothing (LS 8,4 at
  73.98 dB vs 8,7 at 74.07 dB).
- Cheapest 60 dB designs (worst-case mu): at 0.3375 pi (4 sps, RRC 0.35)
  LS N=6 M=3 at 27 multiplies vs Lagrange N=8 at 71; at 0.5 pi LS 8,4 at 44
  vs Lagrange 14 at 209; at 0.675 pi LS 12,4 at 64 vs Lagrange 28 at 811.
- Arbitrary-ratio resampling (ratio 1.065825, 23k outputs) measures within
  0.06 dB of prediction for every design, from 26.9 dB (linear) to 101.9 dB.
- Designs run out of taps first at mid-sample, but once N is large the
  polynomial order sets the error and it peaks at the sample instants:
  M = 3 is stuck at 72.1 dB at mu = 0 for N = 6, 8 and 12 alike, while its
  uniform-mu average reads 77-82 dB. M = 4 lifts that point to 97.6 dB.
- Doppler-only correction (23 ppm, mu crawling from 0): block SNR follows
  the SNR(mu) curve; LS 8,3 averages 81.6 dB but its worst block is 72.8 dB
  (72.7 predicted), so for near-unity ratios the design has to be checked at
  the worst mu, and even M is the better spend. Block-to-block scatter of up
  to 2 dB comes from cross-terms between neighbouring tones over 512-sample
  blocks; a single-tone test matches `|E(w, mu)|^2` sample for sample.

## Run

    python3 study.py               # full trade, writes the tables below
    python3 -m pytest -q test_farrow.py

Requires numpy; pytest for the tests. `study.py` takes about 10 s.

## Sample output

See `sample_output.txt`. Excerpt:

     wp/pi  criterion   Lagrange (N, mults, dB)    LS (N, M, mults, dB)
     0.3375  worst      N=8      71  69.70         N=6  M=3    27  72.12
     0.5000  worst      N=14    209  67.10         N=8  M=4    44  71.11
     0.6750  worst      N=28    811  60.05         N=12 M=4    64  67.55

     design      mults  uniform avg   min block meas   min block pred
     LS N=8 M=3     35      81.61          72.75            72.68
     LS N=8 M=4     44     101.93          98.66            98.42
