# 120 - Deployable radiator view factors by contour integration

A two-sided deployable radiator hinged on the bottom edge of a spacecraft
side wall loses rejection capacity to whatever body surface it can see. The
front face sees the side wall, the back face sees the bottom panel, and the
split between them is set by the deployment angle. Which angle rejects the
most heat, how much does it matter when the body is cold MLI, and how much
when the wall is sunlit?

That needs accurate view factors between arbitrary planar polygons, so the
project builds a contour-integral view factor routine and checks it three
independent ways before using it.

## View factors

`viewfactor.py`:

- **Contour integration** (Stokes' theorem twice, Sparrow):

      A1 F12 = 1/(2 pi) sum_i sum_j (a_i . b_j) int_0^1 int_0^1 ln|p_i + s a_i - q_j - t b_j| ds dt

  with each polygon counter-clockwise about its own active normal. The inner
  integral is the closed form of `int 0.5 ln(u^2 + h^2) du`, so only the
  outer one is numerical (adaptive Gauss-Kronrod, told where edges come
  closest). Shared and collinear edges are handled because `ln r` is
  integrable; the perpendicular distance is formed as `|c - t0 b|` rather
  than `|c|^2 - t0^2 |b|^2`, which would lose half the digits at contact.
  Valid for unobstructed pairs where each surface lies in front of the other.
- **Monte Carlo**: uniform points, cosine-weighted (Malley) directions,
  ray/convex-polygon hits, `sigma = sqrt(F(1-F)/N)`.
- **Closed forms**: opposed and perpendicular rectangles and coaxial disks
  (Howell catalog), and Hottel's crossed strings for long hinged strips,
  `F = 1 - sin(th/2)` for equal widths.

## Radiator model

`radiator.py`: hinge 1.0 m, radiator 0.8 m wide, side wall 1.2 m, bottom
panel 1.0 m. `th` is the included angle between wall and radiator (90 =
horizontal, 180 = hanging down); the front face sees the wall at `th` and
the back face sees the bottom at `270 - th`. A radiator face, one body panel
and 3 K space form a gray radiosity network solved directly:

    J_r = eps_r E_r + (1 - eps_r)(F_rb J_b + F_rs E_s)
    J_b = F_br J_r + F_bs E_s                (adiabatic MLI, q_b = 0)
    J_b = eps_b E_b + (1 - eps_b)(...)       (panel held at T_b)

Radiator at 290 K, eps 0.85. Cold case: wall and bottom adiabatic. Hot
case: wall held at 330 K (sunlit Kapton outer layer, eps 0.8), radiator
shaded.

## Verification

`test_viewfactor.py` (27 tests, about 2 s):

- contour equals the opposed and perpendicular closed forms to 1e-12,
  including a 100:1 aspect ratio, and the catalog values 0.1998 / 0.2000
- an offset, tilted pair equals a 48^4-point Gauss-Legendre area integral to 1e-8
- hinged plates at 100/120/150 deg and a triangle pair within 4 sigma of 1e6-ray Monte Carlo
- reciprocity `A1 F12 = A2 F21` to 1e-11
- a 2000:1 hinge tends to the crossed-strings value from below
- 64-gon disks within 2e-5 of the coaxial-disk formula
- radiosity solve equals the re-radiating-surface resistance network to 1e-12,
  is independent of the adiabatic panel's emissivity, puts all rejected heat
  into space, and is unchanged when the panel is pinned at its own adiabatic
  temperature
- free face equals `eps sigma A (T^4 - Ts^4)` by hand
- with wall = bottom the optimum is 135 deg to 1e-3 deg

## Run

    pip install numpy scipy pytest
    python3 radiator.py          # about 5 s
    python3 -m pytest -q

## Results (`sample_output.txt`)

- Contour vs closed form: differences of 1e-16. Monte Carlo agrees within
  2.2 sigma at 1e6 rays.
- Finite hinge length matters: at 90 deg and equal widths, a square hinge
  gives 0.2000 against the 2D 0.2929 (32 % lower); L/W = 20 is still 1.9 % low.
- Cold case: rejection runs from 536.4 W (90 deg, F to wall 0.241) through a
  maximum of 544.3 W at 134.3 deg to 535.5 W (180 deg, F to bottom 0.230),
  against 545.4 W in free space. An adiabatic body only costs 0.2-1.8 %,
  because the MLI sends back most of what it receives (the wall settles at
  177 K at 90 deg and 124 K at 135 deg).
- Hot case: a 330 K wall cuts the 90 deg rejection to 455 W (83.5 %). The
  optimum moves out to 166.9 deg (538.5 W); left at the cold-case angle the
  radiator gives 522.7 W.
- Sizing for 300 W at 290 K on a 1 m hinge: 0.440 m in free space; with
  the hot wall 0.548 m at 90 deg, 0.466 m at 134 deg and 0.446 m at 167 deg.
  The hot case sets the deployment angle, not the cold one.
