# 072 - Kepler's Equation Near the Parabolic Limit

**Domain:** Numerical methods / Orbital mechanics  **Language:** C11 (libm only)

## Problem

Every two-body propagator inverts `M = E - e sin E`. For ordinary orbits any
Newton loop works. As `e -> 1` with `M` small (a long-period comet near
perihelion, a highly eccentric transfer near periapsis) two things go wrong:
the iteration needs a good starting guess or it wanders off, and the textbook
residual `E - e sin E - M` loses digits to cancellation, so even a converged
answer carries an error floor. How bad are the common starters, where exactly
is the floor, is it the problem or the formula, and what does it cost in
position?

## Approach

**Starters** (all on the reduced problem `M in [0, pi]`, using `E(-M) = -E(M)`
and `E(M + 2 pi k) = E(M) + 2 pi k`):

- `E0 = M`. At `e -> 1`, `f' = 1 - e cos M` is tiny there, so the first step
  throws E far away and the iteration can wander across branches.
- `E0 = pi`. `f` is convex on `(0, pi)` (`f'' = e sin E >= 0`) and `f(pi) = pi - M >= 0`,
  so Newton from the right end converges monotonically for every `e < 1`.
- Danby's `E0 = M + 0.85 e`, with Newton and with Halley.
- Markley (1995): a cubic in E fitted at `M = 0` and `M = pi`, solved in
  closed form, then one fifth-order correction. No loop.

**Error floor of the textbook residual.** Rounding in `E - e sin E - M` is
about `eps (E + e sin E + M) ~ 3 eps E`. Newton converges to wherever that
noise crosses zero, so the relative error in E is about

```
dE / E ~ eps / f'(E),     f'(E) = 1 - e cos E = (1 - e) + 2 e sin^2(E/2)
```

which grows like `eps / (1 - e)` near `E = 0`.

**The problem is well conditioned.** The relative condition number of
`E(M)` is `(M / E) / f'(E)`. With `M = (1 - e) E + e (E - sin E)`, and
`E - sin E <= E^3/6 <= E (1 - cos E)`, this is at most 1 on `[0, pi]`. So the
floor is an artifact of evaluating `f` badly, not of the equation.

**Cancellation-free residual** (`kep_solve`):

```
f  = (1 - e) E + e (E - sin E) - M
f' = (1 - e) + 2 e sin^2(E/2)
```

`1 - e` is exact for `e in [0.5, 1]` (Sterbenz), both terms are non-negative,
and `E - sin E` comes from its Taylor series for `|E| < 1`. The iteration is
Newton from Markley's cubic starter inside a `[0, pi]` bracket, bisecting if a
step leaves it. The step size is tested before the bracket so a sub-ulp final
step sitting on the bracket edge does not cause a spurious bisection (an early
version did exactly that and took up to 55 iterations).

**Reference.** The same algorithm in `long double` (64-bit mantissa).

**Checks.** Vallado Ex 2-1, Curtis Ex 3.5 (hyperbolic), series against
independent long double values, branch and symmetry handling, and a fixed-step
RK4 integration of the two-body problem compared with the Kepler position.

## Build and run

```
make            # builds ./study and ./test_kepler
make test       # 18 checks
./study         # full study, also in sample_output.txt
```

## Results

Starters on the textbook residual, mean/worst Newton iterations to
`|dE| <= 1e-12`, 2400 points per `e` (uniform on `(0, pi]` plus a log tail
to `M = 1e-12`). `!` = mean / number of points that never converged in 50:

| e | 0.1 | 0.9 | 0.99 | 0.999 | 0.999999 |
|---|---|---|---|---|---|
| Newton, E0 = M | 3.54/4 | 5.18/8 | 29 fail | 61 fail | 95 fail |
| Newton, E0 = pi | 4.70/5 | 5.80/9 | 6.23/12 | 6.59/14 | 7.27/23 |
| Newton, E0 = M + 0.85e | 3.58/4 | 4.76/7 | 5.22/9 | 5.52/12 | 6.24/20 |
| Halley, E0 = M + 0.85e | 2.99/3 | 3.84/5 | 4.03/6 | 4.27/8 | 4.64/13 |
| Bracketed, accurate f | 2.63/3 | 2.73/3 | 2.90/4 | 2.95/4 | 3.05/4 |

The `E0 = M` failures are not slow convergence: at `e = 0.99, M = 0.086` the
iterates go 6.3, -607, -290, 51, -243 ... and end near -7e9.

Accuracy, max relative error in E against the reference:

| 1 - e | naive Newton | eps/f' bound | Markley | bracketed |
|---|---|---|---|---|
| 1e-1 | 1.6e-15 | 2.2e-15 | 1.6e-15 | 2.2e-16 |
| 1e-3 | 1.7e-13 | 2.2e-13 | 1.7e-13 | 2.1e-16 |
| 1e-5 | 1.7e-11 | 2.2e-11 | 1.9e-11 | 2.6e-16 |
| 1e-7 | 1.5e-9 | 2.2e-9 | 1.2e-9 | 2.4e-16 |
| 1e-13 | 6.5e-9 | 1.3e-8 | 7.7e-9 | 2.0e-16 |

- The naive error sits at 1.0-1.2x the `eps / f'` estimate at every `e`, so
  the floor model is right. Down to `1 - e = 1e-7` the bound is
  `eps / (1 - e)`; below that it saturates at `eps / (E_min^2 / 2) = 1.35e-8`
  because the smallest grid point `M = 1e-12` gives `E_min = (6M)^(1/3)`.
- Markley's correction step uses the same residual, so it inherits the same
  floor. It is excellent below `e ~ 0.9` and as accurate as converged Newton
  above.
- The bracketed solver stays at one ulp for every `e`, including
  `1 - e = 1e-13`, in at most 4 iterations.

Position cost for a sungrazing Oort-cloud comet, `q = 0.0055 AU`,
`e = 0.999999` (`a = 5500 AU`): the textbook solver is off by 2 mm to 18 cm
over the first 10 days after perihelion, Markley by up to 7 cm, the bracketed
solver by under 4 um. For a single ephemeris that is harmless. It matters when
positions are differenced (finite-difference partials, state transition
matrices, closest-approach searches), where a relative error of `1e-10` in E
becomes the noise floor of the derivative.

RK4 against Kepler at `e = 0.7`, `t = 4`: 2.0e-9, 1.2e-10, 7.7e-12, 5.2e-13
for 2500 to 20000 steps (ratios 16.3, 16.1, 14.6, i.e. fourth order until
round-off).

Cost on this machine for `e` up to 0.99: Markley ~100 ns, Newton with the
Danby start ~130 ns, bracketed solver ~185 ns.

## Sample output

```
3. Accuracy against the long double reference, max |E - Eref| / Eref over the grid
   1 - e       naive Newton   floor bound       Markley     bracketed      ratio
   1e-1           1.58e-15      2.22e-15      1.61e-15      2.17e-16       1.01
   1e-2           1.64e-14      2.22e-14      1.99e-14      2.32e-16       1.12
   1e-3           1.71e-13      2.22e-13      1.66e-13      2.13e-16       1.05
   1e-5           1.70e-11      2.22e-11      1.89e-11      2.55e-16       1.05
   1e-7           1.53e-09      2.22e-09      1.23e-09      2.35e-16       1.09
   1e-9           4.98e-09      1.43e-08      8.68e-09      2.04e-16       1.08
   1e-11          5.36e-09      1.35e-08      5.61e-09      2.08e-16       1.03
   1e-13          6.50e-09      1.34e-08      7.69e-09      2.01e-16       1.17
```

Full output in `sample_output.txt`.

## References

- F. L. Markley, "Kepler equation solver", Celest. Mech. Dyn. Astron. 63, 101-111 (1995).
- J. M. A. Danby, *Fundamentals of Celestial Mechanics*, 2nd ed., Willmann-Bell (1988).
- D. A. Vallado, *Fundamentals of Astrodynamics and Applications*, Example 2-1.
- H. D. Curtis, *Orbital Mechanics for Engineering Students*, Example 3.5.
