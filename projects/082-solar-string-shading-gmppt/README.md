# 082 - Partially Shaded Solar String and Global MPPT

**Domain:** Spacecraft power systems  **Language:** C++17

## Problem

A 16-cell string of 30 cm^2 GaInP/GaAs/Ge cells, one bypass diode per cell,
feeds an MPPT converter. In some attitudes a boom or antenna throws a shadow
across a few cells. Questions for the power subsystem:

- What single-diode model does the cell's datasheet actually pin down?
- With k cells shaded to irradiance fraction G, where are the peaks of the
  string P-V curve, and which one is global?
- A perturb-and-observe (P&O) tracker starting from Voc (e.g. on eclipse
  exit) climbs the first hill it meets. For which (k, G) does it settle on the
  wrong peak, and how much power does that cost?

## Approach and equations

**Cell model.** Single diode with modified ideality a = n k T / q:

    I = Iph - I0 [exp((V + I Rs)/a) - 1] - (V + I Rs)/Rsh

Both I(V) and V(I) are explicit through Lambert W (Jain and Kapoor):

    I(V) = (Rsh (Iph + I0) - V)/(Rs + Rsh) - (a/Rs) W(theta)
    V(I) = a (ln W(psi) - ln(I0 Rsh / a)) - I Rs,
    psi  = (I0 Rsh / a) exp(Rsh (Iph + I0 - I) / a)

psi is of order exp(1e4) for a kilo-ohm shunt, so W is computed in the log
domain: u = ln W(e^L) solves u + e^u = L by Newton (convex, monotone after
one step). Writing V(I) through ln W also removes the cancellation between
two ~2.6 kV terms in the textbook form.

**Extraction.** Datasheet key points Isc, Voc, (Vmp, Imp) give four
equations: the curve passes through the three points and dP/dV = 0 at the
MPP. A fifth, the short-circuit slope dI/dV = -1/Rsh0, closes the system.
Given (a, Rs, Rsh), the short- and open-circuit equations are linear in
(Iph, I0), so Newton runs on three log-unknowns only.

**Bypass pair and string.** For a string current I each cell/diode pair sits
at the V solving I_cell(V) + I_d(-V) = I (bracketed Newton). The string
voltage is the sum, monotone in I, so P(I) peaks are P(V) peaks; they are
found on a grid and refined by golden section.

**Trackers.** P&O on the voltage reference (0.2 V step, 300 steps, mean of
the last 60). The fix compared against it is a coarse 1 V scan from 0 to Voc
before handing over to P&O.

**Crossover estimate.** Treat the two peaks as decoupled: the low-voltage
peak is (Ns - k) Pmp - k Vbypass Imp; the high-voltage peak has the shaded
cells at their own MPP current Ig with the sunlit cells carrying Ig on their
own curve. Equating the two gives G* without building the string.

## Verification

`make test` checks:

- W(1), W(e), W(10), W(1e-3) to 1 ulp, and u + e^u = L from L = -800 to 1e5
  at the conditioning floor ulp(u)(1 + e^u)
- Lambert W current against plain bisection on the implicit equation
  (< 1e-13 A) and V(I(V)) round trip (< 1e-10 V) for three family members
- extraction recovers a known cell from its own key points (Iph to 1e-9,
  a, I0, Rs, Rsh to 1e-7), dP/dV = 0 at the MPP, Voc residual by hand
- bypass clamp matches -n Vt ln(Id/Is) by hand and KCL holds to 1e-13 A
- uniform string: Voc and Pmp equal 16x the cell, one peak
- shaded string: two peaks, low peak within 0.2 % of the hand estimate,
  no point on a 20001-point grid above the refined global peak, P&O lands on
  the high-voltage peak and scan + P&O on the global one

The 3-of-16 shaded case was also reproduced independently with scipy
(nested brentq on the implicit equations, no Lambert W): 14.65625 W at
29.2155 V and 8.48409 W at 41.1393 V.

## How to run

    make test    # all checks, ~1 s
    make run     # design study, ~35 s, output as in sample_output.txt

## Findings (sample_output.txt)

- The datasheet point gives Pmp 1.2125 W, FF 0.864, 29.4 % at AM0. With
  Rsh0 = 5 kOhm: a = 0.0771 V (n = 0.99 per junction), Rs = 43 mOhm.
- The four datasheet points leave a one-parameter family: Rsh0 from 500 Ohm
  to 100 kOhm moves n per junction from 0.71 to 1.02 and Rs from 158 to
  31 mOhm, the curves differ by up to 43 mA between the key points, and Voc
  at 10 % light by 50 mV, yet the shaded-string MPP changes by 0.2 mW.
  Key points are enough for MPP work, not for low-light or reverse behaviour.
- 3 cells at 40 %: global peak 14.66 W at 29.2 V (shaded cells bypassed at
  -0.73 V, 0.22 W in each diode), second peak 8.48 W at 41.1 V. P&O from Voc
  gets 57.8 % of the available power; a 1 V scan (42 samples) recovers it.
- The trap is worst for few shaded cells: one cell at 20 % costs 75 % of the
  string power, and G* falls from 0.86 (k = 1) to 0.18 (k = 10). The
  decoupled estimate tracks G* within 0.02 over the whole range.

## Sample output (abridged)

    3 cells at 40 % (boom shadow): Voc 42.9876 V
      peak  V  29.2155  I 0.50166  P  14.6563 W
      peak  V  41.1393  I 0.20623  P   8.4841 W
      P&O from Voc:        8.4722 W at 41.19 V (57.8 % of global)
      1 V scan, then P&O:  14.6511 W at 29.20 V (100.0 % of global)

      k     20%     30%     40%     50%     60%     70%     80%     90%   G* exact  G* decoupled
      1   24.4    36.5    48.5    60.1    72.0    83.3    94.0    99.8      0.8575    0.8760
      3   29.0    43.5    57.8    71.9    85.9    99.4    99.9    99.9      0.7035    0.7117
      6   41.5    62.3    83.0    99.9    99.9    99.9    99.9   100.0      0.4828    0.4836
     10  100.0   100.0   100.0   100.0   100.0   100.0   100.0   100.0      0.1828    0.1794
