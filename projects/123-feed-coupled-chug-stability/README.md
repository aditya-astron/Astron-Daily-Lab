# 123 - Feed-coupled chug stability of a pressure-fed engine

Chugging is the low-frequency (tens to a few hundred Hz) combustion
instability where chamber pressure and injector flow chase each other
through the combustion time lag. The usual rule of thumb is an injector
drop of 15-20 % of chamber pressure; the chamber-only theory asks for up to
50 %. This project works out how much drop a 1.5 MPa, 5 kg/s pressure-fed
engine actually needs once the feed line is in the loop, and shows that a
lumped (inertance) line model can be badly optimistic.

Engine: L* = 1.2 m, c* = 1750 m/s, gamma = 1.2, time lag tau = 2.5 ms.
Feed: 25 mm line, wave speed 1000 m/s, 0.3 L manifold with 1 GPa effective
bulk modulus, tank-end drop 3 % of p_c. Treated as one equivalent
propellant branch (mixture ratio held fixed).

## Model

Normalised by the operating point (`phi` chamber, `psi` manifold pressure,
`mu` flow perturbations):

    chamber    theta_g phi' = mu_i(t - tau) - phi       theta_g = L* / (c* Gamma^2) = 1.630 ms
    injector   mu_i = (psi - phi) / (2 delta)           delta = dp_inj / p_c
    manifold   theta_m psi' = mu_l - mu_i               theta_m = C p_c / mdot = 81 us
    line       psi = -Z_l(s) mu_l

    D(s) = (theta_g s + 1)(2 delta + Z_f(s)) + exp(-s tau) = 0,   Z_f = Z_l / (1 + theta_m s Z_l)

Line impedance looking back to the tank, with `r = 2 delta_l`:

- rigid: `Z_f = 0`, which reduces to `theta_g s + 1 + exp(-s tau)/(2 delta) = 0`
- lumped: `Z_l = theta_l s + r`, `theta_l = (l/A) mdot / p_c`
- distributed (lossless line, tank orifice): `Z_l = z_c (r + z_c tanh sT)/(z_c + r tanh sT)`,
  `z_c = (a/A) mdot/p_c`, `T = l/a`; it tends to the lumped form as `T -> 0`
  with `z_c T = theta_l`.

**Rigid feed in closed form.** On `s = iw`, `w tau = pi - atan(theta_g w)` and
`delta_crit = 1 / (2 sqrt(1 + (theta_g w)^2))`. The rightmost root is the
principal Lambert W branch:
`s = W0(-(tau/(2 delta theta_g)) e^(tau/theta_g)) / tau - 1/theta_g`.

**Stability count.** `2 delta + Z_f` is positive real for any passive feed, so
the open loop `L = exp(-s tau)/((theta_g s + 1)(2 delta + Z_f))` has no RHP
poles and the number of unstable roots is `-Delta arg(1 + L(iw)) / pi` over
`w >= 0`. The same fact gives a theorem: `|2 delta + Z_f| >= 2 delta`, so
`|L(iw)| < 1` everywhere when `delta >= 0.5`, and no passive feed can
destabilise an engine with half of p_c across the injector.

**Independent check.** `simulate()` integrates the nonlinear model (square-root
injector, line by the method of characteristics with a nonlinear tank
orifice, delayed burning) and the growth rate and frequency are read off
the peaks.

## Results (`sample_output.txt`)

- Rigid feed: the engine (tau/theta_g = 1.53) needs delta = 0.287, chugging
  at 139 Hz. The closed form and a Nyquist bisection agree to 1e-5 from
  tau/theta_g = 0.25 (0.072) to 10 (0.481); the limit is 0.5.
  At the 0.15 design drop the root is +203 + 919i 1/s; Lambert W, Newton
  and the nonlinear simulation agree to the printed digits.
- A 2 m line with a lumped model says the engine is stable down to 1 %
  drop. The distributed model agrees the chamber mode is damped but finds a
  500 Hz mode at the line's second half-wave that needs delta = 0.062.
- Sweeping line length 0.5-8 m: the lumped model is stable down to 0.01 at
  every length. The distributed model needs up to 0.266 (4 m line), close
  to the rigid 0.287, whenever a half-wave resonance (w T / pi = 1.00 or
  2.00) sits near the chamber's chug band. A half-wave line presents zero
  impedance at the manifold, so the injector sees a rigid feed exactly
  where the lag closes the loop.
- With a lossless line and no tank-end drop the 4 m line needs 0.297,
  more than a rigid feed. A tank-end drop of 0.2 p_c brings it to 0.091
  and 0.3 p_c to below 0.01, at the cost of tank pressure. A larger
  manifold (accumulator) does not help: at 1000x the compliance both
  models return to the rigid answer (0.2855).
- 400 random passive feeds at delta = 0.5: none unstable, max |L(iw)| =
  0.9988. The same feeds at 0.15: 138 unstable.
- Nonlinear simulation vs linear roots across five cases: growth rate
  within 0.12 1/s and frequency within 0.08 %.

Not modelled: separate oxidiser and fuel branches with mixture-ratio
sensitivity, pressure-dependent (Crocco n-tau) lag, line friction along
the length, and cavitating venturis.

## Run

    python3 -m pytest -q test_chug.py   # 16 tests, a few seconds
    python3 study.py                    # full study, about 15 s

Requires Python 3 with numpy and scipy.

## Sample output (abridged)

```
  tau/theta_g   delta_crit   f_chug*theta_g   (closed form; Nyquist bisection)
      1.5334     0.28739        0.22659         0.28739
     10.0000     0.48069        0.04556         0.48069

  feed          rightmost root [1/s]    f [Hz]  RHP roots  delta_crit
  rigid          +203.43 +   919.0i    146.3       2     0.2874
  lumped         -204.43 +    67.0i     10.7       0     <0.01
  distributed     -12.06 +  3144.4i    500.4       0     0.0617

  l [m]   lumped   distributed   critical mode [Hz]   w T / pi
   4.0     <0.01     0.2660            125.9          1.007
   8.0     <0.01     0.2654            125.5          2.007

  case                     linear root            sim sigma   sim w     err sigma  err w
  distrib 4 m 0.20          +4.45 +   791.1i     +4.485    790.61    +0.032  -0.057 %
```
