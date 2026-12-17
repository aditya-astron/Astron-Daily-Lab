# 111 - Truncated Gaussian laser transmit beam under pointing jitter

## Problem

A small 1550 nm terminal (40 mm aperture, 20 % linear central obscuration,
lambda/D = 38.75 urad) points its transmit beam by steering the whole
spacecraft, so it carries 2-20 urad of jitter per axis and some static bias.
A narrow beam has more peak gain but fades deeply whenever the pointing
wanders. The link has to hold its rate 99.9 % of the time, so the figure
of merit is the gain beaten with probability 1 - p, not the peak or the
mean. Which beam maximises it, and how much do the usual designs give up?

- Klein-Degnan: alpha = a/w = 1.12 (1.0745 with this obscuration), which
  ignores pointing.
- The untruncated-Gaussian rule th_d = 2 sigma sqrt(ln 1/p).
- Maximising mean received power.

## Approach

**Far field** of a Gaussian of 1/e^2 radius w, cut by an aperture of radius
a with obscuration gamma a and an optional defocus phase psi r^2:

    g(alpha, gamma, psi, X) = 2 alpha^2 | int_{gamma^2}^1 e^{-(alpha^2 + i psi) u} J0(X sqrt u) du |^2
    G = (4 pi A / lambda^2) g,      X = pi D theta / lambda

Spillover and blocked power both count as loss. On axis,
g = 2 alpha^2 |(e^{-beta gamma^2} - e^{-beta}) / beta|^2 with
beta = alpha^2 + i psi. The integral uses 160-point Gauss-Legendre in r.

**Pointing.** Bias b plus isotropic jitter sigma per axis makes theta
Rician, (theta/sigma)^2 ~ noncentral chi-square(2, b^2/sigma^2). The outage
gain g_p solves P(g(theta) < g_p) = p. When g falls monotonically through
the p-quantile angle this is just g(theta_p), but obscured beams and
overfilled jitter put the p-quantile past a null, where the shortcut is
wrong. The general routine finds every interval with g < t on a grid out
to the 1e-15 pointing tail, refines each crossing with Brent, sums the
Rician mass, and solves for t.

**Untruncated reference.** For G = (2/alpha^2) exp(-X^2/2alpha^2) the
quantile angle does not depend on the beam, so max over alpha of G(X_p)
gives alpha = X_p/sqrt 2 and a pointing loss of exactly 1/e (4.34 dB) for
any pointing distribution. With zero bias, X_p = X_sigma sqrt(2 ln 1/p),
which is the th_d = 2 sigma sqrt(ln 1/p) rule. Under Rayleigh pointing the
fade is power-law, P(L < l) = l^(th_d^2 / 4 sigma^2).

**Small jitter.** J0(z) = 1 - z^2/4 gives g(X) = g(0)(1 - c X^2) with
c = Re(I2/I0)/2 from the first two moments of the aperture field, so the
loss at fixed beam is c X_p^2 nepers.

## Verification (`test_beam.py`)

- The J0 Hankel integral against an independent projection-slice route
  (y-integral in closed form with complex erf, then a 1D cosine transform
  with substitutions that remove the square-root edges): agreement to
  1e-13 of peak for obscured and defocused beams, X up to 35.
- Klein-Degnan optimum reproduced: alpha 1.1209, g 0.81453 (published 1.12,
  0.8145); their obscuration fit holds to 0.003 at gamma 0.2, 0.008 at 0.3.
- Limits: wide aperture equals the untruncated Gaussian to 1e-12; alpha to
  0 gives 2 alpha^2 times the Airy pattern; g is even in psi.
- Curvature c matches a Richardson finite difference to 1e-6.
- Rician quantiles and the l^(th_d^2/4 sigma^2) fade law against 1-2
  million samples; mean gain quadrature against sampling.
- Large-jitter optimum equals the untruncated rule (alpha within 1e-6,
  loss e^-1 to 1e-7).
- KD beam at 15 urad, where the 1e-3 angle lies past the first null: the
  interval-summing outage matches 4 million samples, while g(theta_p)
  would give over 3x the outage.

## How to run

    pip install numpy scipy pytest
    python3 -m pytest -q test_beam.py
    python3 study.py            # about 3 minutes

## Results (p = 1e-3)

- Below about 4 urad (X_sigma 0.32) Klein-Degnan is optimal to 0.01 dB; the
  loss is c X_p^2 with c = 0.217 (0.94 X_p^2 dB), matching exact values to
  0.6 % at 2 urad.
- From 6 to 10 urad the optimum shrinks the waist (alpha 1.20 to 1.79),
  and Klein-Degnan costs 0.08 to 1.80 dB. With bias equal to sigma the same
  happens sooner: 5.1 dB at 10 urad.
- At 15-20 urad the 1e-3 angle passes Klein-Degnan's first null and it
  falls 23-33 dB short. Designing for mean power is almost as bad (alpha
  stays near 1.1, 21-32 dB short), because the mean is set by the many good
  samples and ignores the fades.
- The untruncated rule is close (0.02-0.77 dB) once X_sigma > 0.4 but
  points to an overfilled, spillover-limited aperture at small jitter
  (4.1 dB worse at 2 urad).
- **Obscuration breaks waist-only broadening.** Shrinking w pushes power
  into the 20 % secondary (65 % blocked at alpha 3.6) and the annular field
  has a narrow main lobe and -13 dB sidelobes. From about 10 urad defocus
  is the better knob: alpha stays near 1.14 with psi 4.7-5.8 rad at the rim,
  worth 0.4 dB at 11 urad, 3.5 dB at 15 and 7.5 dB at 20. Even so the
  obscured terminal sits 2.1-2.9 dB below an unobscured one there.
- Design point, sigma 8 urad and bias 4 urad: alpha 1.463, 90.33 dBi held
  99.9 % of the time vs 89.76 for Klein-Degnan (0.57 dB). A 4-million-draw
  Monte Carlo gives outage 0.001007 (z = +0.46). The designed beam has
  0.61 dB less mean gain than Klein-Degnan and still wins on outage. At
  p = 1e-5 defocus takes over (alpha 1.584, psi 3.61) and Klein-Degnan is
  3.4 dB short.

Scalar paraxial far field, uniform phase apart from defocus, no wavefront
error, spider vanes or point-ahead; jitter is treated as quasi-static over
a codeword (no interleaving or fade averaging).

## Sample output

See `sample_output.txt`.
