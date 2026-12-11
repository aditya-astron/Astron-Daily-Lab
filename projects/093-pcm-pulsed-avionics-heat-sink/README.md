# 093 - Phase-change heat sink for a pulsed avionics load

**Problem.** A payload box draws 5 W continuously and 105 W for 15 minutes
once per 95-minute orbit (a transmitter or laser pass). The radiator is sized
for the 20.8 W orbit average, so during the pulse something has to soak up the
excess. The base plate must stay at or below 32 C. How much n-octadecane
(Tm 28.2 C) in an aluminium fin matrix does it take, how much fin is right, and
what does a plain aluminium block weigh for the same job?

## Model

Thermal network per orbit:

    P(t) -> base node (600 J/K) -> contact 5e-4 m^2K/W -> finned PCM slab (200 x 200 mm)
         -> link 1.5 W/K -> radiator node (360 J/K) -> eps A sigma T^4 to space, 10 W absorbed

The slab is 1-D conduction in enthalpy form, finite volume, explicit:

    dH_i/dt = (q_{i-1/2} - q_{i+1/2}) / dx,   q = k_f (T_{i-1} - T_i) / dx,  k_f harmonic mean
    H = Cs (T - Tm)         solid
    H in [0, Lv], T = Tm    mushy, liquid fraction f = H / Lv
    H = Lv + Cl (T - Tm)    liquid

Fins of volume fraction phi run across the slab, so along the heat path the
metal and PCM conduct in parallel (k = phi k_Al + (1-phi) k_PCM), capacities
add by volume and latent heat scales by (1-phi). This assumes each PCM gap
tracks its fin temperature; section 5 of the study checks what fin pitch that
takes. The step sits at 0.9 of the explicit limit set by the sensible
capacities (mushy cells have unbounded apparent capacity). Each step conserves
energy to round-off, and the pulse load is averaged exactly over each step so
the orbit energy is exact for any step size. Orbits repeat until the base
temperature at orbit start and the peak both repeat to 1e-5 K.

Verification uses the Neumann two-phase solution: half-space solid at Ti, face
held at Tw, front s = 2 lambda sqrt(al t) with

    Stl / (e^{l^2} erf l) - Sts / (nu e^{nu^2 l^2} erfc(nu l)) = l sqrt(pi),
    Stl = cl (Tw - Tm)/L,  Sts = cs (Tm - Ti)/L,  nu = sqrt(al/as)

Material data: n-octadecane from Humphries and Griggs, NASA TP-1074 (1977);
Al 6061 rho 2700, c 896, k 167.

## Verification (`make test`)

| Check | Result |
|---|---|
| T(H(T)) round trip, phi = 0, 0.07, 1 | 3e-14 K |
| one-phase lambda for St = 0.1 / 0.5 / 1.0 vs tabulated 0.2200 / 0.4648 / 0.6201 | within 4e-5 |
| Neumann solution differentiated numerically: rho L ds/dt = flux jump | 3e-6 relative |
| enthalpy solver vs Neumann melted thickness (Tw = Tm+20, Ti = Tm-10, 1 h) | 0.167 / 0.098 / 0.045 / 0.022 mm at N = 200..1600, first order |
| temperature profile away from the front, N = 1600 | 0.047 K |
| constant flux into a semi-infinite solid vs 2q sqrt(t / (pi k rho c)) | 0.001 K |
| slab energy vs integrated boundary flux | 9e-12 relative |
| one-cell aluminium slab vs an independent RK4 of the 3-node network | 0.016 K, 0.0033 K at 1/4 the step (first order) |
| periodic orbit energy closure (in - radiated - dU) | 1e-13 to 2e-11 relative |
| finned PCM peak, 10 vs 20 cells | 0.0007 K |

## Results (`make run`, about 45 s, full output in `sample_output.txt`)

**Aluminium block alone** needs 48.95 mm, **5.29 kg**, to hold 32 C. Half
that (24 mm, 2.6 kg) still peaks at 37.6 C.

**Finned PCM.** Lightest slab meeting both the 32 C limit and a 15 % latent
reserve (peak melt fraction <= 0.85):

| phi | k_eff W/m/K | thickness | mass | PCM |
|---|---|---|---|---|
| <= 0.03 | <= 5.4 | conduction-limited, no thickness works | | |
| 0.04 | 7.0 | 7.34 mm | **0.261 kg** | 0.230 kg |
| 0.10 | 17.0 | 7.75 mm | 0.311 kg | 0.227 kg |
| 0.30 | 50.4 | 9.50 mm | 0.524 kg | 0.216 kg |

The chosen design (phi = 0.04, 7.34 mm) peaks at 31.77 C on 10 cells, 31.76 C
on 20 and 31.75 C on 40.

- The optimum sits right at the conduction cliff: below about 4 % aluminium
  the drop from base to melt front under the 2.6 kW/m^2 pulse flux (1.3 K of
  it across the contact alone) exceeds the 3.8 K between Tm and the limit, and
  no thickness helps. Above it, extra fin is dead
  weight; the latent reserve, not temperature, is the active constraint.
- The PCM module is **20x lighter** than the aluminium block (0.26 vs 5.29 kg,
  before container and the ~10 % melt expansion void).
- The PCM fully refreezes each orbit (melt fraction 0.00 to 0.85) and the base
  bottoms out at 7.3 C, so no heater is needed for the cold side.
- The quick estimate latent duty = (P_peak - P_avg) t_pulse gives 75.8 kJ;
  the simulated latent swing is 47.5 kJ. The radiator rising during the pulse
  and the sensible capacity of base and radiator take the rest, so the hand
  number oversizes the PCM by about 60 %.

**Fin pitch.** PCM in a gap melts sideways from the fin walls. The Neumann
front with the fin 2 K above Tm melts a 0.43 mm half-gap in 60 s, so at
phi = 0.04 the pitch must be at most 0.89 mm with 36 um foil walls to keep
the homogenised model honest. A standard 3.2 mm (1/8 in) honeycomb cell lags
about 840 s, nearly the whole pulse: in that matrix the PCM behaves as if it
were thicker and the base runs hotter than this model predicts. Fine-pitch
foil, metal foam or a graphite matrix are the right construction for this
duty.

## Run

    make test    # verification
    make run     # sizing study

Needs only a C++17 compiler.
