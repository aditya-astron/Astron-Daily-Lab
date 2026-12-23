# 125 - Charge-pump PLL sampling limit for a frequency synthesizer

An integer-N synthesizer loop is normally designed as if the phase detector
were continuous: gain `Icp / (2 pi)`, filter impedance `Z(s)`, crossover and
phase margin read off a Bode plot. The phase-frequency detector and charge
pump only act once per reference period, so that model gets worse as the
crossover `wc` approaches the reference `w_ref`. The common rule is to keep
`wc` below `w_ref / 10`. This project measures how much margin the sampling
actually costs, where the loop goes unstable, and where the standard sampled
model (Gardner, 1980) stops matching a real tri-state PFD.

Scenario: an S-band local oscillator with a 1 MHz PFD, N = 2200 (2.2 GHz),
Kv = 2 pi x 40 MHz/V, Icp = 2 mA. The passive third-order filter (C1 shunt,
R + C2 series) is designed for 50 deg phase margin with the usual formulas.

## Model

    L(s)  = Icp Kv Z(s) / (2 pi N s)
    Z(s)  = (1 + s tau2) / (s Ct (1 + s tau1)),  tau2 = R C2,  tau1 = R C1 C2 / Ct
    tau1  = (sec PM - tan PM) / wc,   tau2 = 1 / (wc^2 tau1)   (phase peak at wc)

Sampled loop, with charge `q_n = Icp T e_n / (2 pi)` delivered as an impulse
at reference edge `n`:

    x_{n+1} = Phi (x_n + b q_n),        Phi = exp(A T)
    L_d(z)  = K1 c (zI - Phi)^-1 Phi b,  K1 = Icp T / (2 pi)
    L_d(e^{jwT}) = sum_k L(j(w + k w_ref)) - K1 c b / 2       (Poisson)

The aliased images add a real negative term, `-(K tau2/tau1) pi^2 / (3 w_ref^2)`
to leading order. The filter puts the phase peak at `wc`, so moving the
crossover costs nothing to first order, and the margin loss is

    dPM ~ (pi^2 / 3) (sec PM + tan PM) sin PM (wc / w_ref)^2      [rad]

which is quadratic in `wc / w_ref`, not the linear `wc T / 2` of a half-sample delay.

For the second-order R-C filter the characteristic polynomial is
`z^2 + (a + b - 2) z + (1 - a)` with `a = K tau2 T`, `b = K T^2`. Jury's test
gives `2a + b < 4`, which is Gardner's limit `wn^2 < w_ref^2 / (pi (pi + w_ref tau2))`.

`PFDSim` checks the sampled model against an event-driven simulation of the
real circuit: tri-state PFD with instant reset, ideal pump, exact
matrix-exponential propagation between edges, and divider edges found by
root-finding the divided phase.

## Verification (`test_pll.py`, 13 tests)

- Design formulas: unit gain at `wc`, the requested margin to 1e-9 deg and a
  flat phase at `wc` for both filters. State-space gain equals the transfer
  function to 1e-11.
- `L_d` equals the Poisson aliasing sum (2 x 10^5 images) to 2e-5 for both
  filters, including the `-K1 c b / 2` jump term of the R-C filter.
- R-C filter: `np.poly(M)` equals `z^2 + (a + b - 2) z + (1 - a)`, and the
  numerical stability boundary equals Gardner's closed form to 1e-9 with a
  root at `z = -1`.
- The margin-loss formula is the right asymptote: within 0.2 % at
  `w_ref / 160`, and its own error falls 4x per halving of `wc`.
  At `w_ref / 400` the sampled margin is within 0.003 deg of the continuous one.
- Third-order event simulation equals the sampled model to 8.6e-5 of a 1 mrad
  step, and the gap falls 10x per decade of step size (second order). Near the
  boundary the simulated growth per cycle matches the spectral radius to 2e-3.
- R-C filter: an UP pulse ends after `lag / (1 + a)` to 1e-5, a DN pulse keeps
  its full width to 1e-9, and the gap to the impulse model does not shrink
  with amplitude.

## Results (`sample_output.txt`)

- Margin loss from sampling at 50 deg design: 0.25 / 1.00 / 4.06 / 11.8 /
  31.4 deg at `w_ref` / 40 / 20 / 10 / 6 / 4. The quadratic formula gives
  0.25 / 0.99 / 3.97 / 11.0 / 24.8. The half-sample-delay rule (4.5 / 9 / 18 /
  30 / 45 deg) overstates the loss 18x at `w_ref / 40` and 4.4x at
  `w_ref / 10`.
- At the `w_ref / 10` rule the loop is a 46 deg loop, not a 50 deg one. The
  phase-step overshoot is 31 % against 28 % predicted. Settling to 1 % takes
  13 cycles in both models. At `w_ref / 5` the overshoot is 63 % against 26 %.
  At `w_ref / 4` it is 124 %, while the continuous model still reports 50 deg
  and 28 %.
- The third-order loop goes unstable at `wc = 0.273 w_ref` (0.273-0.284 over
  PM 30-70 deg, lowest at 50) through a real root at `z = -1`. With the same margin the R-C
  filter goes unstable at 0.250, matching Gardner exactly.
- To get 50 deg of sampled margin you can design for 54.9 deg at
  `w_ref / 10`, 58.9 deg at `/8` or 73.3 deg at `/6`. Above `w_ref / 5` it
  cannot be done below 80 deg.
- Event-driven PFD (third order, `w_ref / 10`): within 8.4e-3 / 8.6e-4 /
  8.6e-5 of the sampled model for 100 / 10 / 1 mrad steps. The continuous
  model is 26 % off in transient shape at any amplitude: that error is first
  order in `wc / w_ref`, while the margin error is second order. At
  0.97 / 1.03 x the boundary the simulation grows by 0.8891 / 1.1113 per
  cycle, equal to the spectral radius.
- The R-C filter breaks the impulse model. The `Icp R` step during an UP
  pulse raises the divided frequency by `1 + a`, with `a = 2 pi (wc/w_ref) sin PM`,
  so the pulse cuts itself short (0.675 of the lag at `w_ref / 10`). A DN pulse
  ends on the fixed reference edge and keeps its full width. The loop is
  piecewise linear, and at `w_ref / 40` the true decay is 0.943 per cycle
  against 0.938 from the impulse model. The real loop settles in 78 cycles,
  as the continuous model predicts, not in 61. `a` reaches 1 at
  `wc = 0.208 w_ref`, where a DN pulse would push the VCO below zero frequency.
  Gardner's 0.250 limit is therefore outside what this filter can physically
  do. The shunt C1 removes the problem: its voltage changes only in proportion
  to the pulse width, which is second order.

## Run

    python3 -m pytest -q
    python3 study.py

Requires numpy, scipy and pytest. The study takes about a second.

## Files

- `pll.py`: filter design, continuous and sampled loop models, event-driven PFD simulation
- `study.py`: the sweeps above
- `test_pll.py`: verification
- `sample_output.txt`: output of `study.py`
