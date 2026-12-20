# 118 - Pierce crystal oscillator startup margin

Every MCU clock, transceiver reference and spacecraft OCXO driver starts as a
Pierce oscillator: an inverter, two load capacitors and a crystal. Field
failures are almost always "does not start" or "starts slowly when cold", and
the usual rule of thumb (gain margin = |negative resistance| / ESR >= 5) is
only useful if the negative resistance is computed correctly. More gm does not
always help.

Goal: for a given crystal, load capacitors and amplifier, compute the
negative resistance, critical gm, startup time, frequency pulling and steady
amplitude, and check each against an exact linear model and a transient
simulation.

## Model

Crystal: Butterworth-Van Dyke, motional R1-L1-C1 in parallel with C0.
Amplifier: transconductance gm, output conductance Go, bias resistor Rf,
large-signal current `Isat tanh(gm v / Isat)`.

Impedance seen by the motional arm (C0 included), with Go = 1/Rf = 0
(Vittoz 1988):

    Re Zc = -gm Cg Cd / [ (gm C0)^2 + w^2 Cs^2 ],   Cs = Cg Cd + C0 (Cg + Cd)

- peaks at gm = w Cs / C0, value `Cg Cd / (2 w C0 Cs)`. A crystal with R1
  above this never starts, at any gm.
- `Re Zc = -R1` is a quadratic in gm; the small root is gm_crit, and the
  large root is where too much gm (C0 shorting the loop) kills it again.
- Loop pole: `sigma ~= -(R1 + Re Zc) / (2 L1)`, frequency from
  `w L1 - 1/(w C1) + Im Zc(w) = 0`. Im Zc depends on gm, so the amplifier
  pulls the crystal; the datasheet formula `fs (1 + C1 / 2(C0 + CL))` is only
  the gm -> 0 limit.
- Exact reference: eigenvalues of the 4-state linear model
  (vg, vd, i_m, v_C1), including Go and Rf.
- Amplitude: describing function `gm_eff(A)` of the tanh; the oscillation
  settles where gm_eff(A) puts the pole on the jw axis.

## Run

    python3 pierce.py            # report (sample_output.txt)
    python3 -m pytest -q         # 16 checks, ~2 s

Needs numpy, scipy, pytest.

## Results

20 MHz AT-cut (R1 = 30 ohm, C1 = 15 fF, C0 = 4 pF), 22 pF loads, gm = 5 mA/V:

    Re Zc = -326 ohm, margin 10.9
    Rneg max = 729 ohm at gm = 20.7 mA/V
    gm_crit = 0.427 mA/V (upper root 1008 mA/V)
    sigma = 3.507e4 1/s (estimate within 0.02 %), 1 uV -> 1 V in 0.39 ms
    pulling +579 ppm vs +500 ppm from the gm-free formula

The 79 ppm gap is amplifier pulling. It matters when trimming a reference to a
few ppm, and it moves with gm over temperature and supply.

Aged crystal (R1 = 150 ohm, C0 = 7 pF) with 33 pF loads: Rneg max drops to
399 ohm, gm_crit rises to 5.4 mA/V, and even 50 mA/V only gives a margin of
2.3. Bigger load capacitors and a larger C0 cut the available negative
resistance faster than extra gm can recover it.

4 MHz ceramic resonator (Q ~ 800), RK4 transient of the nonlinear circuit:

    simulated growth 8.609e4 1/s vs linear pole 8.619e4 (-0.11 %)
    steady gate amplitude 1075.9 mV vs describing function 1076.5 mV (-0.06 %)

## Checks (test_pierce.py)

- nodal Zc equals the Vittoz closed form to 1e-10 over four decades of gm,
  and the small-gm hand approximation to 1e-3
- Rneg max and its gm match a numerical maximisation
- both gm_crit roots give Re Zc = -R1; the eigenvalue crossing of the full
  model matches gm_crit to 1e-4; Go and Rf raise it
- R1 slightly above Rneg max: no root, and the pole stays in the left half
  plane for gm from 0.1 mA/V to 10 A/V
- pole frequency tends to the datasheet pulling formula as gm -> 0, and
  shifts by more than 20 ppm between 1 and 10 mA/V
- tanh describing function tends to gm (small signal) and 4 Isat / (pi A)
  (hard limit)
- transient: growth rate, settled amplitude and zero-crossing frequency
  agree with the linear pole and describing function to 0.5 %, 0.5 % and
  200 ppm
