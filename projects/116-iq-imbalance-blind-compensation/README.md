# 116 - Blind IQ imbalance compensation for a low-IF receiver

A low-IF downconverter puts the wanted channel at +f_IF and whatever sits at
-f_IF (an adjacent carrier, an interferer) on its mirror. Gain and phase
mismatch between the I and Q branches leaks that mirror into the wanted band.
Analog matching gives 25-35 dB of image rejection, which is not enough when the
image is 40 dB stronger than the wanted signal. The fix is digital: estimate
the imbalance from the received samples alone and cancel it.

Goal: for a 0.5 dB / 3 deg front end with a +40 dB image blocker, get the
wanted QPSK channel back to its thermal-noise SINR, and know how many samples
the estimator needs.

## Model and compensator

    y_I = x_I,  y_Q = g (x_Q cos phi - x_I sin phi)
    y = mu x + nu x*,  mu = (1 + g e^{-j phi})/2,  nu = (1 - g e^{j phi})/2
    IRR = |mu|^2/|nu|^2 = (1 + 2g cos phi + g^2)/(1 - 2g cos phi + g^2)

`z = y + w y*` cancels the image for `w = -nu/conj(mu)`. Radio signals are
proper (E[x^2] = 0) and the imbalance is what makes `y` improper, so `w` is
chosen to make `z` proper again. `E[z^2] = 0` is a quadratic in `w`; its small
root is

    w = -m2 / (P + sqrt(P^2 - |m2|^2)),  m2 = E[y^2],  P = E|y|^2

and equals `-nu/conj(mu)` exactly with population moments. An LMS version
`w <- w - step z^2` tracks drift.

## How many samples

With N samples the residual image coefficient is `r ~= -c m2x_hat/(2P)`, so the
residual IRR is `4P^2 / E|m2x_hat|^2`. For Gaussian input, Isserlis gives
`E|m2x_hat|^2 = (1/N^2) sum_ij 2 R(i-j)^2`. That is `R^2`, not `|R|^2`, and its
large-N limit is

    IRR_res ~= 2N / gamma,   gamma = int S(f) S(-f) df / (int S)^2

Estimation noise comes only from where the spectrum overlaps its own mirror.
For a flat band centred on DC that fills a fraction beta of fs, `gamma = 1/beta`
and the floor is `2N beta`. That is the textbook zero-IF case. In a low-IF
receiver the wanted channel and the blocker are each other's mirrors, so the
overlap is wanted x blocker plus noise, and the estimate converges orders of
magnitude faster.

LMS, linearised with independent circular samples of kurtosis kappa:

    E|w - w0|^2 = step |c|^4 kappa P / (2a - step a^2 kappa P),  a = 2(|mu|^2 - |nu|^2)
    tau = 1 / (step a P)

which has the same floor as a block of 2 tau samples.

## Results (`sample_output.txt`)

- IRR closed form, `|mu/nu|^2` and an FFT tone test agree to 1e-9: 28.20 dB.
- Block estimator, 2000 Gaussian trials per case: the finite-N formula is
  within 0.1 dB of Monte Carlo for a white band, a DC-centred band at 1/4 of fs,
  a band offset by 0.1 fs (40.1 dB vs 33.0 dB centred, same N), and an offset
  band with a -30 dB white floor (65.6 vs 65.7 dB).
- BPSK is improper, so the blind estimate cancels the signal (1.2 dB residual
  IRR). A carrier offset of 0.0123 cycles/sample makes it proper on average,
  which gives 56 dB.
- LMS floor matches 400 parallel Monte Carlo runs to 0.03 dB (35.74 vs
  35.77 dB for QPSK, 32.75 vs 32.76 dB for Gaussian at step 1e-3). The mean
  error at t = tau is 0.356, vs e^-1 = 0.368. The floor equals the block value
  at N = 2 tau.
- Low-IF case (QPSK RRC 0.35, 8 sps, IF = 2 Rs, +40 dB image blocker,
  Es/N0 20 dB): analog SIR is -11.8 dB. Reaching 55 dB of image rejection takes
  1.15e6 samples by the symmetric-spectrum rule but only about 230 by the
  composite spectrum's gamma = 1.48e-3. Monte Carlo on real QPSK gives 52.2 /
  63.6 / 73.0 dB at N = 256 / 2048 / 16384. The finite-N Gaussian formula gives
  51.7 / 63.8 / 73.4 dB. At N = 256 the 2N/gamma asymptote is 3.7 dB
  optimistic because of edge leakage from the rectangular window.
- End to end, the matched-filter SINR is -11.6 dB uncompensated, 19.92 dB with
  ideal `w`, and 19.84 dB from a 20 000-sample block estimate. A causal LMS with
  tau = 2363 samples gives 19.35 dB.

Limitations: the model is frequency-flat. I/Q filter mismatch makes the
imbalance frequency-dependent and needs a widely linear FIR in place of the
single tap `w`. DC offset is assumed removed upstream.

## Run

    python3 iqcomp.py          # ~15 s, writes the tables above
    python3 -m pytest -q       # 10 checks, ~5 s

Requires numpy.
