# 124 - Schmidt consider filter for station-location errors in Doppler navigation

A single pass of two-way Doppler from one Deep Space Network station fixes a
spacecraft's angular position through the diurnal signature that Earth's
rotation puts on the range rate (Hamilton and Melbourne, 1966). The same
signature carries the station's spin radius and longitude, so their errors
alias directly into declination and right ascension, and more tracking data
cannot remove them. This project carries those errors, plus a zenith
troposphere error, as consider parameters and compares three filters: one
that ignores them, a Schmidt-Kalman consider filter, and a full augmented
Kalman filter.

Scenario: a station roughly at DSS-14 (spin radius 5203.997 km, z 3677.052 km,
243.11 deg E), a spacecraft at declination 20 deg and 1.5 AU, 60 s Doppler at
0.05 mm/s every 10 min above a 10 deg mask for 7 days, unmodelled radial
acceleration as a Gauss-Markov process (1e-9 m/s^2, 2-day correlation).
Consider sigmas: spin radius 0.5 m, longitude 0.5 m of arc, zenith delay 4 cm.

## Model

    rhodot = rdot + omega r_s cos(dec) sin(h),     h = omega t + lam - alpha
    troposphere: rho += zeta / sin(el)  ->  rhodot += zeta d(1/sin el)/dt

Estimated `x = [rdot, a, alpha, dec]`, considered `c = [d r_s, d lam, zeta]`.
Doppler sees declination only through `r_s cos(dec)` and right ascension only
through `lam - alpha`, so

    d(dec) = -d(r_s) / (r_s tan dec),     d(alpha) = -d(lam)

exactly, whatever the pass geometry. With full-day uniform sampling the noise
part is also closed form: `sigma_alpha = sigma sqrt(2/N) / (omega r_s cos dec)`,
`sigma_dec = sigma sqrt(2/N) / (omega r_s sin dec)`.

Filters (same measurement update, different gain):

- **naive**: Kalman filter on `x` only; its covariance ignores `c`.
- **Schmidt**: gain `K = (P_xx H' + P_xc Hc') / S` using the joint covariance,
  `c` never updated, `P_cc` held. Joseph-form update, valid for any gain.
- **augmented**: Kalman filter on `[x, c]`.

`true_covariance` propagates the exact covariance of `[x_hat - x, c]` for any
gain sequence (`e+ = (I - K H) e- + K Hc c + K v`), which is how the naive
filter's honesty is judged. Discrete process noise is from Van Loan's matrix
exponential.

## Verification (`test_consider.py`, 13 tests)

- Van Loan `Q` equal to the integrated Ornstein-Uhlenbeck closed form to 1e-9
  (series branch where the bracket cancels), stationary variance preserved.
- Doppler partials equal to central differences of the nonlinear model,
  troposphere partial to the numerical rate of `1/sin el`.
- Full-rotation information matrix equal to the Hamilton-Melbourne sigmas to 1e-12.
- Consider sensitivities exactly `-1/(r_s tan dec)` and `-1` for passes at
  3, 20 and 55 deg, so the declination floor is `sigma_rs / (r_s tan dec)`.
- Nonlinear Gauss-Newton fit with a 10 m spin-radius and 2 urad longitude
  error lands on `acos((r_s + d) cos dec / r_s)` and `alpha - d lam` to 1e-13;
  the second-order term `-eps^2 cot^3(dec)/2` is resolved.
- With no process noise: sequential naive covariance equals batch least
  squares, its true covariance equals the batch consider covariance
  `P + S Pcc S'` with cross block `S Pcc`, and the augmented filter equals GLS
  with `Hc Pcc Hc'` folded into the noise.
- Schmidt reported covariance equals its true covariance at every step.
- Perturbing the last Schmidt gain only ever adds a PSD term (stepwise optimal);
  the augmented filter dominates both others in the PSD sense.
- Monte Carlo (6000 runs, real filters on simulated data) within 7.5 % of the
  predicted variances; naive declination variance more than 20x its own.

## Results (`sample_output.txt`)

- The declination floor is 264 nrad, 59.2 km at 1.5 AU, from half a metre of
  spin radius; right ascension 96 nrad, 21.6 km. After 7 days the Schmidt
  filter reports 59.8 / 22.1 km and Monte Carlo agrees (ratios 0.98-1.01).
- The naive filter reports 5.9 km in declination while its true error is
  65.4 km: 11x optimistic after a week, 2.2x after one pass and 22.7x after
  28 days, because data shrink the noise term as roughly `1/sqrt(N)` and leave
  the floor untouched. Monte Carlo gives 10.9x and 5.0x (right ascension).
- The floor goes as `cot(dec)`: 617 km at 2 deg, 12.4 km at 60 deg, 7-10x
  the 7-day noise-only sigma at this station accuracy.
- The troposphere is where the gain matters. With only the zenith delay as a
  consider term, the naive filter's declination error is 53 / 28 / 15 km at a
  5 / 10 / 20 deg mask; Schmidt holds 8.2 / 8.5 / 11.3 km. Raising the mask
  is the naive filter's only defence and it throws away geometry; Schmidt
  keeps the low-elevation data and down-weights what the troposphere can
  corrupt. Without estimating the delay its error is only 2-26 % above the
  augmented filter's (worst at the 5 deg mask).
- Stepwise optimal is not globally optimal: with the troposphere considered,
  Schmidt's final range-rate is 13.1 um/s against 11.2 um/s for both the naive
  and the augmented filter. It trades range rate for declination at each
  update, which is the right trade for angular navigation but worth knowing
  if range rate at the end of the pass is what you hand to prediction.

## Run

    python3 -m pytest -q test_consider.py
    python3 study.py

Requires numpy and scipy.
