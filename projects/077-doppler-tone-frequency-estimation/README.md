# 077 - Doppler Tone Frequency Estimation: DFT Interpolators, MLE, CRB and the Threshold

**Domain:** Signal processing  **Language:** Go (standard library only)

## Problem

A ground station measures one-way Doppler on a spacecraft carrier by taking a
block of complex baseband samples, an FFT, and refining the peak. The
questions that decide the receiver design:

- How close do the cheap three-bin interpolators (Jacobsen, Candan, Quinn)
  get to the Cramer-Rao bound, and where in the bin do they lose?
- At what SNR does the estimator stop following the CRB and start producing
  outliers, and how well does the exact outlier probability predict it?
- On a LEO pass the Doppler is not constant: it sweeps up to ~3 kHz/s at
  X-band. How long can one coherently integrate before the sweep costs more
  than the extra samples buy, and what range-rate accuracy does that give?

## Approach and equations

**Model.** x[n] = A exp(j(w n + phi)) + w[n], n = 0..N-1, complex white noise
with E|w|^2 = sigma^2, eta = A^2/sigma^2 per sample. DFT bins of the noise are
uncorrelated with variance N sigma^2, so the post-FFT SNR is N eta.

**CRB.** From the 3x3 Fisher matrix in (A, w, phi):

    var(w) >= 6 / (eta N (N^2 - 1))          rad^2/sample^2

checked against a numerically inverted Fisher matrix. For large N in physical
units, sigma_f^2 >= 6 / ((2 pi)^2 (C/N0) T^3), independent of sample rate.

**Estimators** (delta in bins from peak bin k):

| name | formula |
|---|---|
| parabolic\|X\| | parabola through the three magnitudes |
| Jacobsen | Re[(X[k-1] - X[k+1]) / (2X[k] - X[k-1] - X[k+1])] |
| Candan | Jacobsen x tan(pi/N)/(pi/N) |
| Quinn-2 | one-sided estimates from Re(X[k+-1]/X[k]) combined with Quinn's tau() correction |
| MLE | maximiser of \|S(w)\|^2: 4x zero-padded FFT, then safeguarded Newton on P'(w) = 2 Re(S0* S1) |

**Delta-method variance.** For the interpolators, finite-difference gradients
over the six real components of the three bins, times N sigma^2/2. For the
MLE on an arbitrary signal s (used for the chirp), first order in the noise:

    dP' = 2 Re sum g_n w_n,  g_n = conj(S0)(-j t_n) e_n + conj(S1) e_n
    var(w_hat) = 2 sigma^2 sum |g_n|^2 / P''(w0)^2

For a pure tone this reproduces the CRB to 1e-10. At delta = 0 Jacobsen gives
var = 1/(4 N eta), i.e. pi^2/6 = 1.645 times the CRB.

**Threshold.** For a tone on bin k, |X_k| is Rician (nu^2 = N eta) and the
other N-1 bins Rayleigh, so

    P(correct) = int 2r exp(-(r^2+nu^2)) I0(2 r nu) (1 - exp(-r^2))^(N-1) dr

integrated with Simpson (I0 by periodic trapezoid, checked against scipy) and
cross-checked against the exact binomial series
sum C(N-1,k)(-1)^k exp(-k nu^2/(1+k))/(1+k) for small N. MSE model:
(1-q) CRB + q N^2/12 bins^2.

**Doppler rate.** A linear chirp exp(j pi beta t^2) over T has u = beta T^2.
Its periodogram at the centre frequency drops by (2/u)(C(z)^2 + S(z)^2),
z = sqrt(u/2) (Fresnel integrals). The centre-frequency CRB of a known-shape
chirp equals the tone CRB (frequency and rate decouple on a centred record),
so the delta-method ratio k(u) = var(tone MLE on chirp)/CRB is the price of
not modelling the sweep. At fixed beta, var ~ k(u)/T^3 = k(u) u^(-3/2) beta^(3/2),
minimised over u to give T* = sqrt(u*/beta).

## Results

- **Bias.** The magnitude parabola is off by up to 0.234 bin with a
  rectangular window and is dropped after section 2. Jacobsen and Candan bias
  both fall as 1/N^2; Candan removes it to first order in delta (1e-7 vs 4e-5
  bin at delta = 0.05, N = 64) but only by 3x at the bin edge. Noise-free,
  Quinn-2 coincides with Jacobsen to round-off (its one-sided estimates agree
  and the tau terms cancel).
- **Variance** (N = 64, 30 dB post-FFT). Delta method and 20k-trial Monte
  Carlo agree within 2.4 % (MC sd 1 %). Jacobsen/Candan go from 1.64x CRB at
  bin centre to 3.44x at delta = 0.45; Quinn-2 from 1.64x to 1.03x; the MLE
  sits at 1.00x everywhere.
- **Threshold** (N = 64). The exact q matches the FFT-peak outlier rate within
  2 sigma at every SNR. The MLE has 2-40 % more outliers than the FFT peak
  (growing toward the knee) because the continuous noise periodogram peaks
  higher between bins than on them; with
  the MLE's own outlier rate the model reproduces the MSE knee (403 vs 386 CRB
  at 12 dB), with q alone it is 37 % low. q = 1e-3 needs 13.0 dB post-FFT at
  N = 64, rising to 14.7 dB at N = 16384 (more noise bins to beat).
- **Chirp.** Fresnel gain matches a 4096-point discrete chirp to 3 decimals;
  the penalty k(u) matches Monte Carlo up to u = 4. The main lobe splits at
  u = 4.72; already at 4.5 the flat top lets noise push the MLE onto the
  emerging humps (MC 1097x CRB). Variance-optimal u* = 2.62 with k = 1.94,
  i.e. accept 1.68 dB peak loss, not the 1 dB rule of thumb.
- **X-band LEO** (550 km, 8.45 GHz, 45 dB-Hz). Peak Doppler rate 2948 Hz/s
  overhead: T* = 30 ms and 21 mm/s range rate. Removing a predicted rate to
  1 % leaves 29.5 Hz/s, T* = 0.30 s and 0.67 mm/s; sigma scales as beta^(3/4).

Not modelled: oscillator phase noise and Allan deviation (which cap T on a
real link), Earth rotation of the ground site, windowed DFTs.

## How to run

    go test -v .          # 12 checks, < 1 s
    go run .              # full study, ~50 s with 20000 trials
    go run . -trials 3000 # quicker

## Sample output (excerpt; full run in sample_output.txt)

    == 3. Variance / CRB vs offset, N = 64, post-FFT SNR N*eta = 30 dB, 20000 trials ==
     delta estimator     lin/CRB     MC/CRB   MC/lin-1     MC bias
      0.45 Jacobsen       3.4429     3.4367    -0.0021   -4.17e-04
      0.45 Quinn-2        1.0313     1.0392    -0.0020   -1.23e-03
      0.45 MLE            1.0000     0.9947    -0.0054   -7.40e-05

    periodogram main lobe splits at u = 4.723 (N = 1024); past it the MLE locks to a side hump
    variance-optimal record at fixed beta: u* = beta T*^2 = 2.624, penalty 1.943 (1.68 dB peak loss)

    case                                beta Hz/s         T   sigma_f Hz sigma_v mm/s
    raw, at closest approach               2948.5      30ms       0.5930       21.040
    predicted rate removed, 1% left          29.5     298ms       0.0188        0.665
