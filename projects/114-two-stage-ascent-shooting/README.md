# 114 - Two-stage ascent to a 200 km circular orbit

**Problem.** A generic two-stage kerosene/LOX launcher (535.5 t at liftoff, T/W 1.44, 18 t payload) lifts off due east from 28.5 deg latitude. The upper stage has to cut off exactly on a 200 km circular orbit. Two questions follow:

- Which pitch-over angle leaves the most stage-2 propellant?
- Where do the roughly 1.4 km/s of losses between the ideal and the delivered delta-v actually go?

## Approach

The model is a planar point mass in inertial polar coordinates `(r, phi, vr, vt, m)` with inverse-square gravity. Earth rotation enters in two places: the launch site's initial speed `omega cos(lat) R` and the co-rotating air used for drag.

- **Atmosphere.** US Standard Atmosphere 1976 to 86 km, using geopotential layers and `R = R*/M0`. The tests check it against the NOAA table at every layer base.
- **Drag.** `Cd(M)` is a transonic-peaked table, applied to a 3.7 m reference diameter.
- **Engines.** Thrust is `T = Tvac - p_a Ae`, with `Ae` taken from the quoted sea-level thrust. Mass flow is `Tvac / (Isp_vac g0)`.
- **Stage 1.** Vertical rise for 10 s, then a constant-attitude pitch-over at angle `delta`. Once the air-relative velocity has tilted to `delta` (event), the stage flies a zero-alpha gravity turn to burnout. Angle of attack therefore stays continuous at the hand-over.
- **Staging.** Drop the stage-1 dry mass, then coast 4 s.
- **Stage 2.** Linear-tangent steering `tan(theta) = a - b t`, with theta measured from local horizontal. `(a, b, t_burn2)` are shot onto `r = r_t`, `vr = 0`, `vt = sqrt(mu/r_t)`:
  - The solver is trust-region least squares with per-variable scaling, bounded by the tank.
  - Plain Newton diverged at the larger pitch-over angles, even though solutions exist there.
- **Trade.** The pitch-over angle is swept, then refined with Brent to maximise leftover propellant. The maximum payload is the root of the re-shot margin.
  - For that root search, stage 2 may "overburn" into fictitious propellant, so the margin stays continuous through zero.

**Loss budget.** These integrals are carried as extra ODE states and split the inertial speed change exactly:

```
v_f - v_0 = int Tvac/m dt                       (ideal, = sum of Isp g0 ln(m0/mf))
          - int (Tvac - T)/m dt                 (back-pressure loss)
          - int T/m (1 - cos alpha) dt          (steering, alpha: thrust vs inertial V)
          - int (D . V/|V|)/m dt                (drag)
          - int g sin(gamma) dt                 (gravity)
```

## Verification (`test_ascent.py`, 18 tests)

| Check | Reference | Result |
|---|---|---|
| US76 T and p at 0, 11, 20, 32, 47, 51, 71 km | NOAA-S/T 76-1562 | p within 2e-6 relative, T within 1 mK |
| Gravity-turn integrator (flat Earth, constant T/W = n, no drag) | `v = C tan^n(b/2)/sin b`, `t = int v/(g sin b) db` | 1e-9 relative for n = 1.5, 2, 3 |
| Unpowered orbit above the atmosphere | Kepler energy, angular momentum, period | 1e-10 / 1e-10 / 1e-8 |
| Integrated ideal delta-v | Tsiolkovsky, both stages | within 1e-5 m/s |
| Loss budget closure | identity above | 5e-9 m/s |
| Back-pressure loss | `Ae int p_a/m dt` re-integrated by quadrature from dense output | 1e-7 relative |
| Cutoff orbit | 200 km circular | perigee and apogee within 1 cm |
| Pitch-over hand-over | velocity angle = delta | within 1e-8 deg |

Hand check of the nominal case:

- Stage 1: `3049.9 ln(535.5/140.5) = 4080.8` m/s.
- Stage 2: `3412.7 ln(114.5/28.67) = 4725.6` m/s.
- The sum is 8806.4 m/s against 8807.1 integrated; the difference is rounding in the hand numbers.
- Leftover propellant: `92 t - 273.68 kg/s x 313.63 s = 6.17 t`.
- A parabola through the 3.50 / 3.75 / 4.00 deg rows peaks at 3.87 deg with about 6.16 t, which matches the Brent result.

## Results

- **Best pitch-over: 3.87 deg.** Stage 1 separates at 67 km, and the upper stage burns 313.6 s.
- **Payload margin.** The 18 t payload leaves 6.16 t of stage-2 propellant. Re-shooting puts the maximum at about 23.5 t.
  - The stage-2-only mass-ratio estimate gives +8.2 t. It ignores the stage-1 delta-v lost to the heavier stack, which is why it is too optimistic.
- **Where the 8807 m/s ideal goes:**
  - 7375 m/s of inertial speed gained (the other 409 m/s comes from Earth rotation)
  - gravity 807 m/s
  - steering 534 m/s
  - back-pressure 66 m/s
  - drag 24 m/s
- **Steering loss.** 501 m/s of the steering loss comes from stage 1. This is inherent to inertial accounting: at liftoff the thrust points up while the inertial velocity is the 409 m/s eastward rotation, so `cos alpha` starts at zero. The upper stage only spends 33 m/s on steering.
- **The pitch-over trade.** A shallower kick lofts the trajectory, which raises gravity loss and low-altitude steering loss. A steeper kick saves gravity loss but flattens out low in dense air, which raises drag, max-q and steering loss. Past about 5 deg, max-q exceeds 53 kPa and the margin collapses.
- **Max-q.** At the optimum, max-q is 45 kPa. A real vehicle would throttle through it. Throttling is not modelled here.

## Run

```
pip install numpy scipy pytest
python3 -m pytest -q test_ascent.py     # ~2 s
python3 study.py                        # ~40 s, output in sample_output.txt
```

## Sample output (excerpt)

```
 kick  h_sep    max-q  t_qmax  tb2     ideal  grav  steer  drag  press  left_prop
 3.50   74.6     42.8   61.4  315.1   8855.2   857    536  21.6   65.5      5762
 3.75   69.6     44.2   61.7  313.8   8812.3   823    525  23.3   65.9      6120
 4.00   64.7     45.7   62.0  313.8   8813.1   791    555  25.3   66.3      6113

Best pitch-over 3.872 deg  (shooting 6 trajectory evaluations)
  stage-2 law: tan(theta) = 0.51068 - 0.001815 t,  burn 313.63 s
  cutoff t = 464.5 s, perigee 200.0000 km, apogee 200.0000 km, e = 2.26e-16
  loss budget: ideal 8807.1 = (v_f - v_0) 7375.5 + grav 807.0 + steer 534.3 + drag 24.2 + press 66.1   (closure 4.7e-09 m/s)
  re-shot maximum payload at this pitch-over: 23480 kg (+5480 kg)
```

## Limits

- The model is planar, assumes a due-east launch, and does not model throttling, a fairing jettison, or a structural limit on angle of attack.
- `Cd(M)` is a representative table, not wind-tunnel data.
- Linear-tangent steering is optimal for flat-Earth vacuum flight, so on a round Earth it is a near-optimal parametrisation, not the true optimum.
