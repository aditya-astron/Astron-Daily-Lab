# 142 - Gridded ion thruster Isp selection for a power-limited cargo tug

## Problem

A 3000 kg solar-electric tug has to deliver 7 km/s of delta-v in one year of
thrusting using 30 cm NSTAR-class xenon thrusters. The power plant costs
35 kg/kW and each thruster string (thruster, PPU and gimbal) costs 27 kg. What
beam voltage should the thrusters run at, how many strings does that take,
and how far is the textbook Stuhlinger optimum from the real one?

## Approach

**Thruster.** Beam current `Ib` at net voltage `Vb` with a doubly charged
fraction `r = I++/I+` and divergence factor `Ft` (Goebel and Katz, ch. 2):

    v_b   = sqrt(2 e Vb / M)
    T     = gamma (M/e) Ib v_b,   gamma = Ft (1 + r/sqrt2)/(1 + r)
    mdot  = (M/e) Ib alpha_m / eta_m,   alpha_m = (1 + r/2)/(1 + r)
    P_in  = Ib (Vb + eps_B) + P_fixed
    eta   = T^2 / (2 mdot P_in)

The model uses eps_B 180 W/A, P_fixed 40 W, r 0.10, Ft 0.98. It checks out
against the NSTAR functional-test points (flows from Sovey et al., 1997). With
P_fixed = 0 it reduces exactly to the loss-velocity form
`eta = eta_max / (1 + vL^2/c^2)`, with `vL = k_c sqrt(2 e eps_B / M)` and
`c = k_c v_b`.

**Beam current limit.** Space-charge limited extraction gives
`Ib,max = P V_T^1.5` at total voltage `V_T = Vb / R`. The net-to-total ratio R
is held at or above 0.70 to protect the accel grid and stop electron
backstreaming. The discharge chamber also caps the beam at 1.76 A. The
perveance P is set so that NSTAR's full-power point (1.76 A at 1280 V total)
sits exactly on the limit. That puts a knee at Vb = 896 V (Isp 2958 s).
Below the knee, thrust per thruster falls as Vb^2, so low Isp needs many
thrusters.

**Mission.** Thrust time t, initial mass m0 and delta-v are fixed. Then:

    m_p     = m0 (1 - exp(-dv/c))
    n       = (m_p / t) / mdot_thruster        (rounded up, current throttled)
    P       = n P_in
    payload = m0 - m_p (1 + k_tank) - alpha P - n m_string

The classical check is constant eta, no thruster mass and no tankage. This is
`f = e^-x - (c/vc)^2 (1 - e^-x)` with `vc = sqrt(2 eta t / alpha)`. Its
delta-v ceiling of `0.8047 vc` at `c = 0.5050 vc` comes out of a root solve.
The optimiser scans on a grid and then refines within the best cell, because
the integer string count makes the payload piecewise.

## Results (from `sample_output.txt`)

| Check | Model | Reference |
|---|---|---|
| NSTAR 1.76 A / 1100 V / 29.5 sccm | 91.9 mN, 3252 s, 2293 W, eta 0.639 | 92-93 mN, 3110-3300 s, 2.31 kW, 0.62-0.66 |
| NSTAR 0.50 A / 650 V / 10.2 sccm | 20.1 mN, 2054 s, 455 W, eta 0.444 | 21-22 mN, 2140-2240 s, 0.49 kW, 0.42-0.46 |
| Stuhlinger ceiling | 0.8047 vc at 0.5050 vc | 0.805 at 0.505 |

At the low-power point the model reads about 5 % low, because eps_B rises at
low discharge current. That point is not used for sizing.

Optimum for the tug (m0 3000 kg, dv 7 km/s, 1 yr, 35 kg/kW, 5 % tankage):

| Model | Vb | Isp | strings | P kW | payload kg |
|---|---|---|---|---|---|
| constant eta 0.644, any c | - | 3196 | - | 14.5 | 1861.5 |
| eta(Vb), no string mass | 1447 | 3759 | 5.75 | 16.7 | 1870.7 |
| + 27 kg/string, fractional | 1849 | 4250 | 5.14 | 18.6 | 1724.0 |
| + integer strings | 1966 | 4383 | 5 | 19.1 | 1723.5 |
| integer, Vb <= 1800 V | 1426 | 3732 | 6 | 16.6 | 1708.3 |
| integer, NSTAR 1100 V | 1100 | 3278 | 7 | 14.9 | 1671.5 |

- Efficiency that rises with Isp moves the optimum up by 560 s over the
  constant-eta answer. String mass adds another 490 s.
- With integer strings the optimum lands on the lowest Vb where five strings
  are enough (n = 5.00). It stays there for every string mass from 15 to
  70 kg. A sixth string costs more than the extra power saves.
- The payload curve is flat. Anywhere from 1400 to 2400 V comes within
  1.3 % of the optimum payload. Flying
  NSTAR's 1100 V costs 52 kg (3 %) and two extra strings.
- Below the 896 V knee the string count grows fast: 8 at 896 V, 16 at
  600 V, 59 at 300 V. At 300 V there is no payload left. This is why
  gridded ion engines are poor at low Isp, and why Hall thrusters win there.
- The optimum Isp grows with thrust time, because `vc` goes as sqrt(t). With
  integer strings it runs from 3283 s at half a year (13 strings) to 5572 s
  at two years (2 strings).

## Run

    python3 study.py                 # prints sample_output.txt
    python3 -m pytest -q test_ion.py

The tests cover unit conversions and v_b against a hand calculation, the
doubles-factor limits, the NSTAR full-power point, the efficiency identity and
the exact loss-velocity form, the perveance knee, the Stuhlinger ceiling
(root solve and brute force), mission sizing against the closed form, flow
conservation with throttled integer strings, and the optimiser against a dense
60k-point scan.

## Limits

The model uses one fixed eta_m and eps_B at all throttle levels. Grid
erosion life, which would cap propellant throughput per string, is not
modelled. Neither are solar distance or array degradation, so power is
constant.
