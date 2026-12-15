# 107 - Propellant Slosh vs Attitude Control: Pendulum Model, Stability Band, Damping and Notch Design

**Domain:** Attitude control

## Problem

An upper stage burns at 30 kN with a 2 m diameter LOX tank. Its pitch loop
steers through a gimballed engine 4 m aft of the CG, with a PD law and a
50 ms actuator lag. The liquid sloshes at 0.4-0.6 Hz, and at mid-burn
roughly 1.5 t of it moves as one mode. The TVC loop can feed energy into
that mode as well as damp it.

Questions:

1. Which tank stations does the loop destabilise, and does the controller
   tuning change that?
2. If the slosh mass sits in a bad place, how much liquid damping (baffles)
   is needed?
3. Over the burn the slosh frequency moves. Can a fixed notch filter cover
   that instead of baffles, and what does it cost the rigid-body loop?

## Approach

**Tank** (upright cylinder, linear potential flow, Abramson SP-106 / Dodge):
`xi_n` are the zeros of `J1'`.

    w_n^2   = (a xi_n / R) tanh(xi_n h/R)
    m_n / m = 2 tanh(xi_n h/R) / (xi_n (xi_n^2 - 1) h/R)
    L_n     = R / (xi_n tanh(xi_n h/R))                 pendulum length

**Vehicle** (pitch plane): a rigid body (dry stage plus the liquid that does
not slosh) carries a pendulum of mass `m1` and length `L1`. Thrust acts
along `e(theta + delta)` at the gimbal. There is a viscous hinge damper for
liquid damping. Coordinates are `q = (X, Y, theta, phi)`. The nonlinear EOM is
`M(q) qdd + m Jp^T a_v = Jg^T F e(theta+delta) + ...`, assembled from the
pendulum Jacobian.

**Linear lateral model** about the steady burn (`Xdd = a`). This is the
full model, not a hand-derived approximation, and it is checked against the
nonlinear Jacobian:

    [M+m      m d        -mL     ] [Ydd ]   [0  -F        0   ] [Y ]   [ F      ]
    [m d      I + m d^2  mL(L-b) ] [thdd] + [0  ma(L-b)   maL ] [th] = [-le F   ] delta
    [-mL      mL(L-b)    mL^2    ] [phdd]   [0  maL       maL ] [ph]   [ 0      ]
                                                         (d = b - L, + c phd on row 3)

**Controller**: `delta = Kp theta + Kd thetad`, rigid-body design
`Kp = Itot wc^2/(F lg)` and `Kd = 2(0.7) Itot wc/(F lg)`. The command passes
through an optional notch `(s^2 + 2 zz wn s + wn^2)/(s^2 + 2 zp wn s + wn^2)`
and then the actuator lag `1/(tau s + 1)`. Stability comes from the
closed-loop eigenvalues. The required liquid damping is found by bisection on
`max Re`. The phase margin is measured with the loop broken at the gimbal
command.

## Verification (`test_slosh.py`, 15 tests)

- Zeros of `J1'`, `g/L_n = w_n^2`. The shallow-tank identity
  `sum 2/(xi_n^2 - 1) = 1` (all the liquid sloshes) holds to 1e-6 over 4000
  zeros with a tail estimate. Deep-tank limits `m1 h/(m R) -> 0.4545` and
  `L1 -> R/xi_1` are reproduced.
- Nonlinear EOM vs a sympy Lagrangian at random states: 1e-10.
- Free flight conserves energy, momentum and angular momentum to 1e-9. With
  the damper, the energy lost equals `int c phid^2` to 1e-8. Under thrust,
  the momentum change equals the thrust impulse.
- Linear matrices vs the finite-difference Jacobian of the nonlinear EOM: 1e-6.
- Pendulum limits: `w^2 = a/L` on an immovable body, and
  `w^2 = (a/L)(1 + m/M)` with rotation locked: 1e-8.
- The notch state space matches its transfer function. Without slosh, the
  closed-loop pitch poles sit at `wc` with damping 0.7.
- Band edges (below) hold for 4 random vehicles and 2 controllers to 1e-9.
  PBH checks: at one edge the slosh mode is unobservable in `theta`, at the
  other it is uncontrollable from `delta`.
- Nonlinear closed-loop simulation reproduces the linear slosh growth rate to
  0.2 % (study: 4 cases, 4e-6 to 2e-4).

## Results

At mid-burn (h = 1 m, m1 = 1549 kg, rigid M = 4035 kg, L1 = 0.571 m), with
no liquid damping:

| slosh mass station xm | wc = 0.5 | wc = 1.0 | wc = 2.0 rad/s |
|---|---|---|---|
| -1.0 m | +2.3 % | +5.0 % | +10.2 % |
| -0.3 m | -0.21 % | -0.44 % | -0.85 % |
| 0 (at CG) | -0.39 % | -0.82 % | -1.65 % |
| +0.2 m | -0.25 % | -0.53 % | -1.09 % |
| +1.0 m | +1.6 % | +3.4 % | +7.8 % |

**The unstable band has exact edges.** The loop destabilises the slosh mode
only when the slosh mass lies between two stations:

- **lower edge**, `xm = -L M/(M+m) = -0.4127 m`: the pendulum hinge sits on
  the rigid-body CG. The rod force then puts no torque on the body, so the
  attitude sensors cannot see the slosh mode.
- **upper edge**, `xm = Itot/(Mtot lg) = +0.3714 m`: the slosh mass sits at
  the centre of percussion of the gimbal force. A gimbal kick gives no
  lateral acceleration there, so the actuator cannot excite the mode.

Both edges match bisection to 1e-6 m. They are the same for every bandwidth
and lag tried (0.3-2 rad/s, 0-200 ms), because each edge is a point where the
loop drops out of the slosh mode. Gain and lag only set how fast the mode
grows inside the band and how fast it is damped outside.

| requirement | value |
|---|---|
| liquid damping needed at xm = 0, wc 0.5 / 1.0 / 2.0 | 0.33 / 0.70 / 1.44 % |
| same, worst case over the burn (h 2.0 -> 0.2 m) | 0.87 % (wc 0.5), 1.81 % (wc 1.0) |
| open-loop slosh frequency over the burn | 2.71-3.95 rad/s (46 % spread) |
| notch tuned exactly to the slosh pole | slosh damping 0.12 % vs liquid 0.10 %: the pumping stops, but almost no damping is added |
| fixed notch at 3.27 rad/s, zeta_l = 0.1 %, wc 0.5 | needs zp >= 0.5; phase margin 63.6 -> 48.9 deg |
| same, wc 1.0 | needs zp = 0.8; phase margin 61.4 -> 20.2 deg |

Takeaways:

- The burn-wide damping requirement is set by the end of the burn, not by
  the nominal fill. The shallow tank puts 80 % of the liquid into the
  pendulum, and the lighter vehicle has a higher acceleration.
- A deep notch tuned to the slosh frequency stops the loop pumping the
  liquid. It does not damp the mode.
- Over the burn the frequency moves too much for a fixed notch. At
  wc = 0.5 rad/s a wide notch works for about 15 deg of phase margin. At
  wc = 1 rad/s the crossover is only about 2x below the slosh frequency, and
  the notch wide enough to cover the drift leaves 20 deg.
- For the faster loop, the realistic options are baffles giving about 2 %,
  or a notch scheduled with fill level.

## Run

    pip install numpy scipy sympy pytest
    python3 study.py          # ~16 s
    python3 -m pytest -q      # 15 tests, ~5 s

Files: `slosh.py` (tank model, nonlinear and linear vehicle, controller,
stability tools), `study.py`, `test_slosh.py`, `sample_output.txt`.

## Sample output (excerpt)

    2. unstable band edges (bisection) against the two geometric points
       wc   tau s   lower edge    hinge at rigid CG   upper edge   gimbal percussion pt
      0.3   0.00    -0.412718    -0.412718          +0.371367     +0.371367
      1.0   0.05    -0.412718    -0.412718          +0.371367     +0.371367
      2.0   0.05    -0.412718    -0.412718          +0.371367     +0.371367
      1.0   0.20    -0.412718    -0.412718          +0.371367     +0.371367

    4. Nonlinear planar simulation vs linear slosh eigenvalue (phi0 = 1 deg, wc = 1, envelope fit 10-60 s)
       xm m  zeta_l   linear Re     nonlinear rate   rel diff
      +0.0  0.000  +0.029729   +0.029723        1.8e-04
      +0.0  0.020  -0.054809   -0.054810        3.5e-06
      +2.0  0.000  -0.557647   -0.557638        1.5e-05
      -0.3  0.005  -0.006028   -0.006028        1.0e-04

## Assumptions

- Pitch plane only, with first slosh mode only (modes 2+ carry under 7 % of
  the slosh mass).
- Rigid structure with no bending. The actuator is a first-order lag with no
  rate or angle limits.
- The slosh mass station is a free parameter. In section 5 it is held at the
  CG for the whole burn so that the frequency drift is studied on its own.
  On a real stage the station moves as the tank drains and the CG shifts.
- Gains are rescheduled with mass. Vehicle numbers are representative, not
  from a specific stage.

References: H. N. Abramson (ed.), NASA SP-106 (1966); F. T. Dodge, The New
"Dynamic Behavior of Liquids in Moving Containers", SwRI (2000).
