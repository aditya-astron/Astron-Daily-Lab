# Astron Built this AP
# Project 094 | Navigation | Horizon-based optical navigation by Cholesky-style whitening
# Author: Aditya (aditya-astron)
# Date: 2026-12-11 IST
"""
Study: Earth horizon OPNAV for a cislunar spacecraft with a 1024 px, 20 deg
camera and 0.25 px edge noise, one limb sample per pixel of lit arc.

1. Noise-free recovery of the WGS84 ellipsoid centre (exactness check).
2. Linearised covariance vs Monte Carlo, plus the closed-form full-limb
   sphere result as a hand check.
3. Range and lateral 1-sigma vs distance and lit-arc span.
4. Bias from modelling Earth as a sphere of mean radius, vs latitude.
"""
import numpy as np
import opnav as o

SIGMA_PX = 0.25
CAM = o.Camera(n_px=1024, fov_deg=20.0)
RADII = np.array([o.WGS84_A, o.WGS84_A, o.WGS84_C])


def measure(pos, T, radii, span, centre=0.0, rng=None, n=None):
    if n is None:
        n = o.points_per_pixel(CAM, pos, radii, span)
    phi = o.limb_angles(n, span, centre)
    uv = CAM.project(o.limb_points(pos, T, radii, phi))
    if rng is not None:
        uv = uv + rng.normal(0.0, SIGMA_PX, uv.shape)
    return uv


def range_lateral(err, r_true):
    """Split position errors (M,3) into along-LOS and cross-LOS parts."""
    u = r_true / np.linalg.norm(r_true)
    along = err @ u
    cross = err - np.outer(along, u)
    return along, cross


def monte_carlo(pos, T, span, trials, rng, centre=0.0):
    U = o.whitening(T, RADII)
    r_true = -T @ pos
    uv0 = measure(pos, T, RADII, span, centre)
    _, n0, _ = o.solve_horizon(CAM.los(uv0), U)
    P = o.covariance(uv0, CAM, U, n0, SIGMA_PX)
    errs = np.empty((trials, 3))
    for t in range(trials):
        uv = uv0 + rng.normal(0.0, SIGMA_PX, uv0.shape)
        errs[t] = o.solve_horizon(CAM.los(uv), U)[0] - r_true
    return errs, P, r_true, len(uv0)


def section_exactness():
    print("1. Noise-free recovery, WGS84 ellipsoid, arbitrary roll")
    print("   range km   lat deg  arc deg   points   |r err| km      rel err")
    for rho, lat, span in [(42164.0, 0.0, 360), (100000.0, 37.0, 120),
                           (250000.0, -62.0, 60), (384400.0, 80.0, 360)]:
        pos, T, _ = o.scene(rho, lat, lon_deg=25.0, roll=1.1)
        uv = measure(pos, T, RADII, span)
        r, _, _ = o.solve_horizon(CAM.los(uv), o.whitening(T, RADII))
        e = np.linalg.norm(r + T @ pos)
        print(f"   {rho:9.0f}  {lat:7.1f}  {span:7.0f}  {len(uv):7d}   {e:11.3e}  {e / rho:11.3e}")
    print()


def section_covariance(rng, trials=4000):
    print(f"2. Linearised covariance vs Monte Carlo ({trials} trials, sigma = {SIGMA_PX} px)")
    print("   case                       N   sig_rng lin  sig_rng MC   sig_lat lin  sig_lat MC  "
          " mean NEES")
    for label, rho, lat, span in [("GEO, full limb", 42164.0, 0.0, 360),
                                  ("100 Mm, full limb", 1.0e5, 20.0, 360),
                                  ("100 Mm, 120 deg arc", 1.0e5, 20.0, 120),
                                  ("lunar dist, full limb", 384400.0, 5.0, 360),
                                  ("lunar dist, 90 deg arc", 384400.0, 5.0, 90)]:
        pos, T, _ = o.scene(rho, lat, roll=0.4)
        errs, P, r_true, N = monte_carlo(pos, T, span, trials, rng)
        u = r_true / np.linalg.norm(r_true)
        along, cross = range_lateral(errs, r_true)
        Pc = P - np.outer(P @ u, u) - np.outer(u, u @ P) + (u @ P @ u) * np.outer(u, u)
        lat_lin = np.sqrt(np.trace(Pc) / 2.0)
        lat_mc = np.sqrt((cross**2).sum(axis=1).mean() / 2.0)
        nees = np.einsum("ij,jk,ik->i", errs, np.linalg.inv(P), errs).mean()
        print(f"   {label:24s} {N:5d}  {np.sqrt(u @ P @ u):10.3f}  {along.std():10.3f}"
              f"   {lat_lin:10.4f}  {lat_mc:10.4f}   {nees:7.3f}")
    print("   (km; NEES should be 3 for a consistent covariance; MC mean range bias reported in 2b)")
    print()

    print("2b. Full-limb sphere (R = 6371 km): closed form vs linearised vs Monte Carlo")
    print("   range km     N   closed rng  lin rng   MC rng   MC bias   closed lat  lin lat   MC lat")
    sph = np.full(3, o.EARTH_MEAN_R)
    for rho in (42164.0, 1.0e5, 384400.0):
        pos, T, _ = o.scene(rho, 0.0, roll=0.4, radii=sph)
        U = o.whitening(T, sph)
        r_true = -T @ pos
        N = o.points_per_pixel(CAM, pos, sph, 360)
        uv0 = CAM.project(o.limb_points(pos, T, sph, o.limb_angles(N, 360)))
        _, n0, _ = o.solve_horizon(CAM.los(uv0), U)
        P = o.covariance(uv0, CAM, U, n0, SIGMA_PX)
        errs = np.array([o.solve_horizon(CAM.los(uv0 + rng.normal(0, SIGMA_PX, uv0.shape)), U)[0]
                         - r_true for _ in range(trials)])
        along, cross = range_lateral(errs, r_true)
        u = r_true / rho
        # angular noise at the limb: dtheta = cos^2(theta) * dr_img / f
        cos2 = 1.0 - (o.EARTH_MEAN_R / rho) ** 2
        s_rng, s_lat = o.full_limb_sphere_sigma(rho, o.EARTH_MEAN_R, SIGMA_PX * cos2 / CAM.f, N)
        Pc = P - np.outer(P @ u, u) - np.outer(u, u @ P) + (u @ P @ u) * np.outer(u, u)
        print(f"   {rho:9.0f} {N:5d}  {s_rng:9.3f}  {np.sqrt(u @ P @ u):8.3f} {along.std():8.3f}"
              f"  {along.mean():8.3f}   {s_lat:9.4f}  {np.sqrt(np.trace(Pc) / 2):8.4f}"
              f" {np.sqrt((cross**2).sum(1).mean() / 2):8.4f}")
    print()


def section_trade():
    print("3. 1-sigma range / lateral error (km) vs distance and lit-arc span, linearised")
    spans = (360, 180, 120, 90, 60, 30)
    print("   range km   " + "".join(f"{s:>16d}" for s in spans) + "   (arc deg)")
    for rho in (42164.0, 1.0e5, 2.0e5, 384400.0):
        pos, T, _ = o.scene(rho, 10.0, roll=0.4)
        U = o.whitening(T, RADII)
        r_true = -T @ pos
        u = r_true / rho
        row = []
        for span in spans:
            uv = measure(pos, T, RADII, span)
            _, n0, _ = o.solve_horizon(CAM.los(uv), U)
            P = o.covariance(uv, CAM, U, n0, SIGMA_PX)
            Pc = P - np.outer(P @ u, u) - np.outer(u, u @ P) + (u @ P @ u) * np.outer(u, u)
            row.append(f"{np.sqrt(u @ P @ u):8.2f}/{np.sqrt(np.trace(Pc) / 2):<7.3f}")
        print(f"   {rho:9.0f}  " + "".join(f"{c:>16s}" for c in row))
    print()


def section_sphere_bias():
    print("4. Bias from a spherical Earth (R = 6371.0088 km) vs WGS84 truth, noise-free")
    print("   range km  sub-lat deg   range err km   lateral err km   range 1-sigma km")
    sph = np.full(3, o.EARTH_MEAN_R)
    for rho in (42164.0, 1.0e5, 384400.0):
        for lat in (0.0, 30.0, 60.0, 90.0):
            pos, T, _ = o.scene(rho, lat, roll=0.4)
            uv = measure(pos, T, RADII, 360)
            r_true = -T @ pos
            r_sph, _, _ = o.solve_horizon(CAM.los(uv), o.whitening(T, sph))
            along, cross = range_lateral((r_sph - r_true)[None, :], r_true)
            _, n0, _ = o.solve_horizon(CAM.los(uv), o.whitening(T, RADII))
            P = o.covariance(uv, CAM, o.whitening(T, RADII), n0, SIGMA_PX)
            u = r_true / rho
            print(f"   {rho:9.0f}  {lat:10.0f}   {along[0]:12.2f}   {np.linalg.norm(cross[0]):14.3f}"
                  f"   {np.sqrt(u @ P @ u):14.2f}")
    print()


def main():
    rng = np.random.default_rng(94)
    section_exactness()
    section_covariance(rng)
    section_trade()
    section_sphere_bias()


if __name__ == "__main__":
    main()
