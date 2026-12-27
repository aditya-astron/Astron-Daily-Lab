# 129 - Photon-limited X-ray pulsar TOA estimation

X-ray pulsar navigation (XNAV) gets one range measurement per pulsar: the
offset between the pulse arrival predicted at an assumed position and the
arrival actually seen. Multiply that phase offset by c/f and you have the
position error along the pulsar's line of sight. The detector records single
photons, often only a few hundred per dwell. Two questions follow. How close
does a practical estimator get to the information limit? And at what photon
count does it stop working altogether?

This project estimates the phase from raw photon events by maximum
likelihood. It compares the result with the Cramer-Rao bound, predicts the
low-count breakdown with a saddle-point formula, and measures what epoch
folding and an unknown velocity cost.

## Model

Folded at the predicted frequency, photon events form a Poisson process with
rate `lambda(phi - delta)`, where

    lambda(phi) = beta + alpha * sum_i w_i vM(phi; mu_i, kappa_i)
    vM = exp(kappa cos 2 pi (phi - mu)) / I0(kappa)      (unit mean per cycle)

`alpha` is the pulsed rate and `beta` the unpulsed rate (background plus
nebula), both in counts/s. Von Mises peaks keep everything closed form: the
derivatives, the bin integrals (from the Fourier series
`vM = 1 + 2 sum (I_n/I_0) cos 2 pi n (phi - mu)`) and exact sampling.

**Cramer-Rao bound.** The Fisher information of a Poisson process in the
delay is `T J` with

    J = int_0^1 lambda'(phi)^2 / lambda(phi) dphi,   sigma_phi = 1/sqrt(T J),
    sigma_range = c sigma_phi / f

For one peak with no background, `J = alpha (2 pi)^2 kappa I1(kappa)/I0(kappa)`.
`c / (f sqrt J)` (m sqrt(s)) is the figure of merit for a pulsar and
detector.

**ML estimator.** `l(d) = sum_k log lambda(phi_k - d)`. Events are binned
into 4096 cells and correlated with `log lambda` by FFT. The strongest local
maxima are then refined by Newton steps on the exact unbinned likelihood.

**Low-count lock-on.** The expected log-likelihood
`int lambda(phi) log lambda(phi - d) dphi` has secondary maxima at offsets
`d_i`, the places where the main peak of the template sits on an interpulse.
`l(0) - l(d_i) = sum_k g(phi_k)` with `g = log(lambda(phi)/lambda(phi - d_i))`
is a Poisson sum. Its cumulant generating function is
`K(s) = T int lambda (e^{s g} - 1) dphi`. The Lugannani-Rice saddle point
gives `P[l(d_i) > l(0)]` without assuming the sum is Gaussian. It isn't
Gaussian with fewer than a few hundred photons. The predicted error is then

    MSE = (1 - sum P_i) CRLB^2 + sum P_i d_i^2

**Epoch folding.** If only an N-bin folded histogram is kept, the information
is `sum_j (d mu_j/d delta)^2 / mu_j`, where
`mu_j = T [Lambda(e_{j+1} - delta) - Lambda(e_j - delta)]`.

**Unknown frequency.** A velocity error `dv` adds `nu = f dv / c` cycles/s.
For the phase model `delta + nu t` with t over [0, T], the Fisher matrix is
`T J [[1, T/2], [T/2, T^2/3]]`. That makes `var(delta)` 4/(TJ) when it is
referenced to the start of the dwell and 1/(TJ) at mid-dwell, with
`var(nu) = 12/(T^3 J)`.

## Scenarios

The rates are assumed values for a detector of roughly 0.1 m^2. They are not
fitted to catalogue fluxes.

| | f (Hz) | pulsed / unpulsed (c/s) | peaks (w, mu, kappa) |
|---|---|---|---|
| Crab-like | 29.6 | 1000 / 2000 | (0.6, 0, 100), (0.4, 0.40, 60) |
| MSP-like | 641.9 | 0.2 / 1.0 | (0.55, 0, 80), (0.45, 0.47, 80) |

## Verification (`python3 -m pytest -q`, 10 tests)

- Derivatives against finite differences, and the Fourier cumulative against
  adaptive quadrature to 1e-11.
- Fisher integral against the von Mises closed form to 1e-12 for kappa 2, 20
  and 150.
- Sampler: a KS test of folded phases against the profile CDF. Offset and
  frequency shifts are exact.
- The FFT log-likelihood equals brute force to 1e-12 for events on bin
  centres.
- ML estimate: the score is zero at the estimate. RMSE/CRLB is within 0.07
  of 1 over 600 trials and the estimate is unbiased.
- Binned Fisher information rises with N and stays below J. Its loss falls
  as 1/N^2 (ratio 16 from 256 to 1024 bins). The binned ML matches its own
  bound.
- Saddle-point lock probability against 40 000 direct simulations of the
  pairwise event. The Gaussian tail overstates it by more than 10 %.
- The joint phase/frequency estimator reproduces the 4x / 1x phase variance
  and `12/(T^3 J)`.

## Results (`python3 study.py`, full output in `sample_output.txt`, ~3 min)

**Information limit.** Crab-like: J = 1.93e6 /s, so 7.29 km sqrt(s), or 1 km
in 53 s. MSP-like: J = 241 /s, so 30.1 km sqrt(s), or 1 km in 907 s. The
MSP's 22x higher frequency doesn't make up for 2500x fewer photons.

**Efficiency.** The ML estimator reaches the bound once there are about 150
photons. RMSE/CRLB is 1.037, 1.011 and 1.005 at 150, 600 and 3000 counts.
Below that, lock-on takes over: 3.25x at 90 counts and 6.1x at 60. The
saddle-point prediction gives 1.06e-2 and 2.90e-2 cycles there, against
1.35e-2 and 3.13e-2 from Monte Carlo.

**Lock-on sets the MSP dwell.** The MSP-like interpulse produces secondary
maxima at -0.479 and +0.485 cycles. The predicted lock rate tracks Monte
Carlo (4000 trials each):

| T (s) | counts | MC lock | predicted | MC RMSE (cyc) | predicted | CRLB |
|---|---|---|---|---|---|---|
| 120 | 144 | 0.0355 | 0.0277 | 8.7e-2 | 8.0e-2 | 5.9e-3 |
| 160 | 192 | 0.0105 | 0.0110 | 4.9e-2 | 5.1e-2 | 5.1e-3 |
| 240 | 288 | 0.0020 | 0.0018 | 2.2e-2 | 2.1e-2 | 4.2e-3 |
| 800 | 960 | 0 | 0.0000 | 2.29e-3 | 2.28e-3 | 2.28e-3 |

A 1e-3 lock probability needs 268 s: 321 counts, only 54 of them pulsed.
The bound at that dwell is already 1.8 km. So for any requirement looser
than about 2 km, the MSP dwell is set by the risk of locking onto the
interpulse, not by accuracy. A wrong lock costs 0.48 cycles, about 225 km.

**Epoch folding.** Fraction of the information kept:

| bins | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| Crab-like | 0.146 | 0.396 | 0.739 | 0.922 | 0.979 | 0.995 |

At 16 bins the binned ML RMSE is 1.26e-3 cycles (1.235e-3 predicted),
against 7.2e-4 unbinned. The variance is 3x the unbinned value, as if
only a third of the dwell had been kept. (It follows the mean of 1/I over
bin phase, not 1/mean(I).)
Peaks with kappa of 60-100 need at least 128 bins to lose less than 2 %.

**Velocity.** Referenced to the start of the dwell, phase variance is 4.02x
the known-frequency bound. At mid-dwell it is 1.00x, so estimating velocity
costs nothing in range. Over 1000 s the Crab-like source gives velocity to
0.8 m/s. Left unestimated, a 1 m/s error walks the phase by 4.3 sigma.

**Not modelled.** Pulsar timing noise and ephemeris error, the spacecraft
clock, barycentric and Shapiro corrections, and the cycle ambiguity of each
pulsar: the a priori position must already be good to a fraction of c/f,
which is 10 128 km for the Crab-like source and 467 km for the MSP-like one.

## Files

- `xnav.py`: profile model, Fisher bounds, ML / binned / joint estimators,
  saddle-point lock-on prediction
- `study.py`: the design study above
- `test_xnav.py`: verification
