# 076 - Mars Approach B-Plane Targeting for an Entry Corridor

**Domain:** Navigation / Orbital mechanics  **Language:** Python (numpy, scipy)

## Problem

A lander arrives at Mars with v_inf = 3.0 km/s on an asymptote at RA 140 deg,
dec -20 deg (Mars equator). It must cross the 125 km entry interface at an
inertial flight-path angle of -15.5 deg +- 0.25 deg (MSL-class) on a 40 deg
inclination orbit. Where in the B-plane do we aim, how wide is the corridor
in kilometres, how far off is the two-body aim once J2 and the solar tide act
over the last two days, and what navigation delivery accuracy keeps 3-sigma
inside the corridor?

## Approach

**B-plane** (`bplane.py`). With incoming asymptote S and T = S x k / |S x k|
(in the Mars equator), R = S x T. From a state:

    h = r x v = v_inf B x S,   B_hat = S x h_hat,   |B| = h / v_inf
    S = e_hat/e + sqrt(e^2 - 1)/e (h_hat x e_hat)
    |B| = (mu / v_inf^2) sqrt(e^2 - 1)

and the inverse map puts periapsis on the B side,
`e_hat = S/e + sqrt(1 - 1/e^2) B_hat`, and places the state on the incoming
leg at any radius.

**Entry closed forms.** Energy fixes `v_EI = sqrt(v_inf^2 + 2 mu / r_EI)`,
angular momentum gives `|B| v_inf = r_EI v_EI cos(gamma)`, so

    |B| = r_EI v_EI cos(gamma) / v_inf
    d|B|/dgamma = -r_EI v_EI sin(gamma) / v_inf

Since h is along B x S, `h_hat = sin(theta) T - cos(theta) R` for clock angle
theta, and `cos i = cos(theta) cos(dec)`: inclination fixes the direction of
B, entry angle fixes its length.

**Targeting** (`targeting.py`). Aim (B.T, B.R) at fixed v_inf is converted
to a start state at 500 000 km (about half the Hill radius) by the conic map,
then integrated (DOP853, rtol 1e-12) with J2 and the solar tide
`mu_s [(r_s - r)/|r_s - r|^3 - r_s/|r_s|^3]` (Sun on a circular orbit tilted
by Mars's 25.19 deg obliquity) to the first crossing of r_EI. Newton with a
central-difference Jacobian solves (B.T, B.R) -> (gamma_EI, i_EI).

## How to run

    python3 study.py          # tables below, ~7 s
    python3 -m pytest -q      # 36 tests, ~1 s

## Verification

- B-plane round trip (4 aim points x 3 radii) to 1e-8 km; frame orthonormal,
  right-handed, T in the equator; `|B| = a sqrt(e^2-1)`, `h = |B| v_inf`,
  periapsis on the B side.
- Hand numbers: v_EI = 5.7729 km/s, |B| = 6529.4 km, 31.60 km/deg.
- Two-body integration to EI reproduces gamma (1e-9 rad), inclination,
  v_EI, and time of flight from the hyperbolic Kepler equation (1e-10).
- `cos i = cos(theta) cos(dec)` for both branches over 20-160 deg;
  inclinations below |dec| rejected.
- Flyby at 300 km: outgoing asymptote turned by `2 asin(1/e)` to 1e-10 rad.
- J2 acceleration equals the numerical gradient of the potential; energy
  conserved under J2; solar term matches the quadrupole tide to O(r/d).
- Newton converges to 1e-11 rad in 4-5 iterations with the full model;
  full-force d gamma/dB agrees with the conic gradient to 0.1 %.
- Conic Monte Carlo sigma_gamma within 1 % of the linear map.

## Sample output (abridged, full in `sample_output.txt`)

    |B|  = r_EI v_EI cos(gamma) / v_inf       = 6529.36 km
    grazing |B| (gamma = 0)                   = 6775.80 km
    d|B|/dgamma = -r_EI v_EI sin(gamma)/v_inf = 31.60 km/deg
    +-0.25 deg corridor  ->  +-7.90 km along B

     force model          gamma_EI(conic aim)  inc_EI    dB.T [km]  dB.R [km]
     two-body                -15.5000      40.0000      0.000      0.000
     J2                      -15.5534      39.9804     -0.154      3.130
     Sun tide                -14.5169      39.7583    -43.406      9.270
     J2 + Sun tide           -14.5734      39.7386    -43.560     12.400

    linear sigma_gamma = 0.1262 deg  (3-sigma 0.3785)
    conic MC (200k):   mean -15.4994, sigma 0.1261 deg, P(outside +-0.25) = 0.0476
    3-sigma inside +-0.25 deg needs sigma along B_hat <= 2.63 km; this ellipse gives 3.98 km

## Takeaways

- The whole +-0.25 deg corridor is +-7.9 km wide in a B-plane where the aim
  point sits 6500 km out; skip-out (gamma = 0) is only 246 km further.
- J2 alone moves the aim by ~3 km, already 40 % of the corridor half-width.
- The solar tide at 500 000 km is ~7 % of Mars gravity. Treating the state
  there as a Mars conic misses by -0.5 to +2.5 deg depending on Sun geometry
  (13-76 km of re-aim), far outside the corridor. Approach targeting has to
  be done in the full force model, not from an osculating conic far out.
- Faster arrivals narrow the corridor: 9.1 km at 2.5 km/s, 5.3 km at 6 km/s.
- A 4 x 1.5 km delivery ellipse projects to 3.98 km along B_hat, giving
  sigma_gamma = 0.126 deg and a 4.8 % chance of leaving the corridor; the
  final approach solution has to deliver 2.6 km along B_hat.

Assumptions: inertial flight-path angle, spherical entry interface, no
atmosphere above 125 km, no Phobos/Deimos, Sun on a circular orbit.
