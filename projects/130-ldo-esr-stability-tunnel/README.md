# 130 - LDO output-capacitor ESR stability tunnel

A PMOS low-dropout regulator has a high-impedance output, so its output
capacitor sets a load pole that moves by three decades between no load and
full load. With an error amplifier pole of its own the loop has two
low-frequency poles. It needs the capacitor's ESR zero to put phase back
before crossover. Too little ESR (a bare ceramic) and it oscillates at
heavy load. Too much and the zero pushes crossover out into the amplifier's
parasitic poles. That band is the "ESR tunnel" in every LDO datasheet. This
project computes it exactly for a 3.3 V to 1.8 V, 300 mA design, picks a
capacitor and ESR that hold margin across the whole load range, and checks
the choice with nonlinear load-step transients.

## Model

Loop gain, broken at the error-amplifier feedback input:

    T(s) = gm_ea Hm(s) Ze(s) Hb(s) gm_p Zo(s) beta

    Hm = 1/(1 + s Cm/gm_m)          EA mirror pole        3.98 MHz
    Ze = Ro/(1 + s Ro Ce)           EA output pole        15.9 kHz, A0 = 200
    Hb = 1/(1 + s Cg/gm_b)          gate buffer pole      1.59 MHz
    Zo = Rp || (ESR + 1/(s Cout))   Rp = ro || RL || (R1 + R2)
    beta = R2/(R1 + R2) = 2/3

The pass device is a square-law PMOS (`kp = 2 A/V^2`, `Vt = 0.7 V`,
`lambda = 0.05/V`). `gm_p = kp Vov (1 + lambda Vsd)` and
`ro = 1/(lambda kp Vov^2 / 2)` follow the load current. At 300 mA that gives
Vov = 0.528 V, gm_p = 1.136 S, Rp = 5.54 ohm and a load pole at 2.9 kHz with
10 uF. At 0.1 mA, Rp = 14.8 kohm and the pole is at 1.1 Hz.

The edges come from two independent routes:

- **Phase margin.** Each unity crossover is found on a log grid and refined
  by Brent's method. The phase is summed factor by factor, so it never wraps.
  The tunnel edges are where PM at the highest crossover equals 0 (or 45 deg).
- **Closed-loop poles.** These are the roots of `D(s) + N(s)`. Separately,
  the circuit is written as a modified nodal analysis netlist, and its poles
  are the generalized eigenvalues of `-G v = s C v`. The MNA open-loop
  transfer function also gives a second loop gain.

**Hand approximation.** Well above the load pole, the EA pole and the zero,
with ESR << Rp, the output impedance is just ESR. Then

    |T| ~ A0 gm_p beta ESR (f_e/f) / sqrt((1 + (f/fb)^2)(1 + (f/fm)^2))

which does not depend on Cout, and `PM ~ atan(fc/fz) - atan(fc/fb) - atan(fc/fm)`.

**Nonlinear transient.** The EA and buffer have output-current limits
(20 uA and 2 mA, which slew-limit the gate). The PMOS has triode and
saturation regions, and the load is resistive. The output node has no
capacitance of its own because Cout sits behind its ESR. So vo is solved
from KCL by Newton at every step, and LSODA integrates the four remaining
states.

## Results

Run `python3 study.py`. Output is in `sample_output.txt`.

- The analytic loop gain matches the MNA netlist to 2.6e-11. The PM = 0
  edges match the closed-loop pole edges to all printed digits (1e-8 in the
  tests).
- **The tunnel moves with load.** With 10 uF the stable band runs from no
  lower limit up to 122 ohm at 0.1 mA, and from 6.1 mohm to 4.05 ohm at
  300 mA. Light load needs no ESR at all because the load pole is already
  dominant. For PM >= 45 deg the window at 300 mA is only 0.085 to 0.52 ohm.
- The hand approximation lands within 2-12 % on the high edge up to
  20 mA. It drops to 2.3 vs 4.05 ohm at 300 mA, where ESR is no longer
  small next to Rp = 5.5 ohm.
- **Full-range design.** Intersecting the windows from 0.1 mA to 300 mA:

  | Cout   | PM >= 0         | PM >= 30       | PM >= 45       |
  |--------|-----------------|----------------|----------------|
  | 1 uF   | 0.126-3.92 ohm  | none           | none           |
  | 2.2 uF | 0.052-4.00      | 0.40-0.85      | none           |
  | 4.7 uF | 0.021-4.03      | 0.19-0.91      | 0.40-0.47      |
  | 10 uF  | 0.006-4.05      | 0.087-0.94     | 0.19-0.52      |
  | 22 uF  | 0-4.06          | 0.039-0.95     | 0.086-0.54     |

  At 45 deg the low edge is set near 0.45 mA, where the load pole and the
  zero sit closest together. The high edge is always set at full load,
  where gm_p is largest and crossover runs furthest out. A larger capacitor
  lowers the low edge roughly as 1/Cout and barely moves the high one.
  Fixing the high edge takes faster EA or buffer poles, not more
  capacitance.
- **Load step, 1 mA to 300 mA in 1 us, 10 uF.**

  | ESR (ohm) | PM at 300 mA | undershoot | settled p-p |
  |-----------|--------------|------------|-------------|
  | 0.005     | -0.8 deg     | 40 mV      | 84 mV limit cycle |
  | 0.03      | 16 deg       | 32 mV      | 0           |
  | 0.1       | 50 deg       | 35 mV      | 0           |
  | 0.3       | 56 deg       | 49 mV      | 0           |
  | 1.0       | 28 deg       | 81 mV      | 0           |
  | 8.0       | -8.4 deg     | 311 mV     | 0.6 V limit cycle |

  A bare ceramic settles into a 176 kHz limit cycle, close to the linear RHP
  pole at 195 kHz. Too much ESR oscillates at 2.5 MHz against a linear
  2.9 MHz. Both frequencies drop as slew limiting adds lag. Margin and
  transient pull in different directions: undershoot grows with ESR, and the
  smallest undershoot sits at the low-margin edge. The practical choice is a
  10 uF ceramic with about 0.3 ohm in series. That holds at least 55.9 deg
  at every load from 0.1 mA to 300 mA, for a 49 mV undershoot.

## Run

    pip install numpy scipy pytest
    pytest -q            # 21 checks, about 1 s
    python3 study.py     # about 20 s

The tests cover hand-computed operating points and pole frequencies, loop
gain against MNA, closed-loop poles against MNA, PM-defined edges against
pole-defined edges, and the nonlinear simulator against the linear
closed-loop output impedance for a 0.1 % load step (within 0.5 %). They also
check that the unstable and stable cases actually oscillate and settle.

## Files

- `ldo.py`: analytic model, MNA netlist, margins, tunnel edges, nonlinear simulator
- `test_ldo.py`: verification
- `study.py`: tunnel tables, full-range design, load-step study
