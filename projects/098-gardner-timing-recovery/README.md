# 098 - Gardner Symbol Timing Recovery for a QPSK Telemetry Demodulator

## Problem

An RRC-shaped QPSK downlink is sampled by a free-running ADC clock, so the
demodulator has to find the symbol instants itself. The usual choice is the
Gardner timing error detector driving a cubic Farrow interpolator through a
second-order loop. Goals:

- derive the detector S-curve and gain in closed form and check them
- work out the detector's self-noise exactly and see what it does to a
  closed loop (jitter floor and a steady-state bias)
- measure interpolator error for linear, piecewise parabolic and cubic
  interpolation at 2 and 4 samples per symbol
- compare closed-loop jitter with a linear-model prediction and with the
  modified Cramer-Rao bound over Es/N0 and roll-off
- choose a loop bandwidth near the threshold of a rate-1/2 coded link

Time is in symbol periods (T = 1). After the matched filter the pulse is a
raised cosine with p(0) = 1, each rail carries +-1 symbols, and the per-rail
noise variance is sigma^2 = N0/Es.

## Approach and equations

**Detector.** One on-time sample per symbol and one midway:

    e_k = I_mid (I_{k-1} - I_k) + Q_mid (Q_{k-1} - Q_k)

**S-curve.** Per rail S(eps) = sum_m p(m - 1/2 + eps)[p(m - 1 + eps) - p(m + eps)].
Poisson summation keeps only the +-1/T aliases, the DC terms cancel between
the two lags, and the result is an exact sinusoid:

    S(eps) = -4 I sin(2 pi eps),   I = int P(v) P(1 - v) sin(pi v) dv
           = sin(pi a / 2) / (pi (4 - a^2))

Only the roll-off band contributes, so the gain 8 pi I ~ pi a goes to zero
with the excess bandwidth.

**Self-noise.** At perfect timing the noise-free output is
s_k = y_mid,k (a_{k-1} - a_k). Every second-order statistic of the detector
and of its timing sensitivities is a sum of products of four linear forms in
the symbols, evaluated exactly with

    E[(u.a)(w.a)(x.a)(z.a)] = (u.w)(x.z) + (u.x)(w.z) + (u.z)(w.x) - 2 sum u w x z

(fourth cumulant -2 for +-1 symbols). The lag-0 value has the closed form
2 sum c_j^2 - 4 p(1/2)^2 per rail, c_j = p(j - 1/2). For a = 1,
y_mid = (a_{k-1} + a_k)/2 and the self-noise is identically zero.

**Loop.** eps_{k+1} = eps_k + K1 e_k + K2 sum e, gains from the standard
bilinear design for B_L T and zeta = 0.707. With h the response of eps to an
impulse in e and R(l) the detector noise autocorrelation, the linear-model
variance is

    var(eps) = sum_l R(l) r_h(l),   r_h(l) = sum_k h_k h_{k+l}

which does not assume the detector noise is white.

**Self-noise bias.** Linearising in the two strobe errors the detector reads,
e_k = s_k + gA_k eps_{k-1} + gB_k eps_k, where gA and gB depend on the data.
The integrator forces E[e] = 0, and eps_k = mean + sum_{l>=1} h_l s_{k-l}, so

    mean = (1/Kd) sum_l h_l (E[gA_k s_{k-1-l}] + E[gB_k s_{k-l}])

computed with the same fourth-moment formula.

**MCRB.** var >= B_L T / (8 pi^2 xi Es/N0) with
xi = 1/12 + a^2 (1/4 - 2/pi^2) for the RRC pulse.

**Signal model.** The noise-free matched-filter output is built from the
closed-form raised cosine at the exact (optionally drifting) symbol times,
so the interpolator error can be measured against the exact waveform. Noise
is white Gaussian through unit-energy RRC taps.

## Verification (test_gardner.py, 25 tests)

- RRC convolved with itself reproduces the raised cosine; Nyquist zeros
  hold to 1e-15.
- S-curve closed form equals the quadrature integral to 1e-12 and the
  direct time-domain sum to 1e-15 at every offset; xi closed form equals
  quadrature to 1e-12.
- Self-noise autocorrelation from the pairing-indicator sum and from the
  cumulant formula agree to 1e-12; lag 0 matches the closed form;
  sum_l R(l) vanishes (1e-16 in the study output).
- The summed timing sensitivity E[gA + gB] equals the S-curve slope to 1e-8.
- Open-loop detector variance at 3 dB, 10 dB and noise free matches the
  closed form (signal, Isserlis noise terms) within 1.5 %.
- a = 1 detector noise PSD at DC: 1.5 sigma^2 per rail by hand (each symbol's
  coefficient in sum_k e_k is n_{+1/2} - n_{-1/2} + n_{-1}/2 - n_{+1}/2 with
  rho(1/2) = 1/2 the only nonzero correlation), confirmed by batch means.
- Loop noise bandwidth from the impulse response within 2.5 % of the design.
- Noise-free closed loop with a 100 ppm clock offset: jitter and bias within
  6 % of the exact predictions; noisy loop within 8 % of the linear model.
- Cubic interpolation beats parabolic beats linear; cubic above 50 dB at 4 sps.

## Results (sample_output.txt)

| a | gain/rail | E[e^2] at lock, no noise | S_self(0) |
|---|-----------|--------------------------|-----------|
| 0.20 | 0.624 | 0.418 | 0 |
| 0.35 | 1.078 | 0.239 | 0 |
| 0.50 | 1.508 | 0.118 | 0 |
| 1.00 | 2.667 | 0 | 0 |

- **Self-noise has a spectral null at DC.** The loop sees only its tail
  above DC, so the noise-free jitter goes as B_L T (log-log slope 1.04),
  not as sqrt(B_L T). At a = 0.35 it is 0.0064 T at B_L T = 0.01 against a
  prediction of 0.0060; the gap shrinks to 3 % at 0.0025.
- **Self-noise biases the loop.** Data-dependent detector gain correlates
  with the loop's own jitter and the strobes settle late by 0.0036 T at
  B_L T = 0.01 (0.0037 predicted), proportional to bandwidth. Noise adds to
  it at low SNR, and at a = 0.2 the bias reaches 0.02 T.
- **Interpolation.** At 4 sps the cubic Farrow error sits 54 dB below the
  signal with a 4e-5 T detector bias. Linear and parabolic interpolation at
  4 sps, or anything at 2 sps, give 21-34 dB with detector biases up to
  0.014 T and noticeably distorted self-noise.
- **Against the MCRB** (B_L T = 0.01): 5.5-6 dB above for a = 0.5 at
  10-20 dB, 7-8.7 dB for a = 0.35, 11-15 dB for a = 0.2, rising at high SNR
  where self-noise dominates. Even a = 1, which has no self-noise, sits
  3.38 dB above the bound by closed form (3.31 dB simulated at 30 dB): two
  samples of the matched-filter output are not a derivative-matched filter.
- **Lock.** At B_L T = 0.01, a = 0.2 slips cycles below 10 dB, a = 0.35
  below 6 dB, a = 0.5 below 3 dB.
- **Bandwidth near threshold** (a = 0.35, Es/N0 = 2 dB, sigma <= 0.02 T):
  B_L T = 0.00072, confirmed at 0.0197 T in closed loop with a 100 ppm clock
  offset and no slips in 3e5 symbols. The detector noise PSD at DC is 1.28
  against R(0) = 6.35, so a white-noise model would have chosen a loop 4.9x
  narrower than needed.

## How to run

    pip install numpy scipy pytest
    python study.py            # about a minute, prints sample_output.txt
    python -m pytest -q        # about 10 s

## Files

- `gardner.py`: pulses, S-curve and MCRB closed forms, exact self-noise
  statistics, signal generator, interpolators, detector and loop
- `study.py`: sections A-E
- `test_gardner.py`: verification
- `sample_output.txt`: output of `study.py`
