# Astron Built this AP
# Project 094 | Navigation | Horizon-based optical navigation by Cholesky-style whitening
# Author: Aditya (aditya-astron)
# Date: 2026-12-11 IST
import numpy as np
import pytest
import opnav as o

CAM = o.Camera(n_px=1024, fov_deg=20.0)
RADII = np.array([o.WGS84_A, o.WGS84_A, o.WGS84_C])


def make(rho, lat, span=360, n=400, radii=RADII, lon=25.0, roll=1.1):
    pos, T, _ = o.scene(rho, lat, lon_deg=lon, roll=roll, radii=radii)
    uv = CAM.project(o.limb_points(pos, T, radii, o.limb_angles(n, span, 40.0)))
    return pos, T, uv


@pytest.mark.parametrize("rho,lat,span", [(42164.0, 0.0, 360), (1e5, 45.0, 90),
                                          (3e5, -70.0, 45), (384400.0, 90.0, 360)])
def test_limb_points_are_tangent_surface_points(rho, lat, span):
    pos, T, _ = o.scene(rho, lat, roll=0.7)
    s = o.limb_points(pos, T, RADII, o.limb_angles(50, span))
    x = s @ T + pos                                   # planet-fixed surface points
    assert np.allclose(((x / RADII) ** 2).sum(1), 1.0, atol=1e-12)
    normal = x / RADII**2
    los_p = s @ T
    cosang = np.einsum("ij,ij->i", normal, los_p) / (
        np.linalg.norm(normal, axis=1) * np.linalg.norm(los_p, axis=1))
    assert np.abs(cosang).max() < 1e-12             # LOS lies in the tangent plane


@pytest.mark.parametrize("rho,lat,span", [(42164.0, 0.0, 360), (1e5, 37.0, 120),
                                          (2.5e5, -62.0, 60), (384400.0, 80.0, 30)])
def test_noise_free_recovery_is_exact(rho, lat, span):
    pos, T, uv = make(rho, lat, span)
    r, _, _ = o.solve_horizon(CAM.los(uv), o.whitening(T, RADII))
    assert np.linalg.norm(r + T @ pos) / rho < 1e-10


def test_any_square_root_of_shape_matrix_gives_same_answer():
    # Christian-Robinson use the Cholesky factor of A_C; D T^T differs from it
    # only by an orthogonal factor, which cancels in r = U^-1 r'.
    pos, T, uv = make(1e5, 33.0, 180)
    rng = np.random.default_rng(1)
    uv = uv + rng.normal(0, 0.3, uv.shape)
    A_C = T @ np.diag(1 / RADII**2) @ T.T
    U_chol = np.linalg.cholesky(A_C).T                # A_C = U^T U, U upper triangular
    r1, _, _ = o.solve_horizon(CAM.los(uv), o.whitening(T, RADII))
    r2, _, _ = o.solve_horizon(CAM.los(uv), U_chol)
    assert np.allclose(r1, r2, rtol=1e-12, atol=1e-8)


def test_covariance_matches_finite_difference_jacobian():
    pos, T, uv = make(1e5, 20.0, 150, n=60)
    U = o.whitening(T, RADII)
    _, n0, _ = o.solve_horizon(CAM.los(uv), U)
    P = o.covariance(uv, CAM, U, n0, 1.0)
    h = 1e-4
    J = np.zeros((3, uv.size))
    flat = uv.ravel()
    for k in range(uv.size):
        p, m = flat.copy(), flat.copy()
        p[k] += h
        m[k] -= h
        J[:, k] = (o.solve_horizon(CAM.los(p.reshape(-1, 2)), U)[0]
                   - o.solve_horizon(CAM.los(m.reshape(-1, 2)), U)[0]) / (2 * h)
    assert np.allclose(P, J @ J.T, rtol=1e-5)


@pytest.mark.parametrize("rho", [42164.0, 1e5, 384400.0])
def test_full_limb_sphere_closed_form(rho):
    R = o.EARTH_MEAN_R
    radii = np.full(3, R)
    pos, T, _ = o.scene(rho, 0.0, roll=0.4, radii=radii)
    N = 720
    uv = CAM.project(o.limb_points(pos, T, radii, o.limb_angles(N, 360)))
    U = o.whitening(T, radii)
    _, n0, _ = o.solve_horizon(CAM.los(uv), U)
    sigma = 0.25
    P = o.covariance(uv, CAM, U, n0, sigma)
    u = -T @ pos / rho
    cos2 = 1 - (R / rho) ** 2
    s_rng, s_lat = o.full_limb_sphere_sigma(rho, R, sigma * cos2 / CAM.f, N)
    assert np.sqrt(u @ P @ u) == pytest.approx(s_rng, rel=1e-3)
    Pc = (np.eye(3) - np.outer(u, u)) @ P @ (np.eye(3) - np.outer(u, u))
    assert np.sqrt(np.trace(Pc) / 2) == pytest.approx(s_lat, rel=1e-3)


def test_monte_carlo_nees_consistent():
    pos, T, uv0 = make(42164.0, 15.0, 240, n=800)
    U = o.whitening(T, RADII)
    _, n0, _ = o.solve_horizon(CAM.los(uv0), U)
    P = o.covariance(uv0, CAM, U, n0, 0.25)
    Pinv = np.linalg.inv(P)
    rng = np.random.default_rng(7)
    trials = 1500
    nees = np.empty(trials)
    for t in range(trials):
        e = o.solve_horizon(CAM.los(uv0 + rng.normal(0, 0.25, uv0.shape)), U)[0] + T @ pos
        nees[t] = e @ Pinv @ e
    # mean of chi-square(3) over 1500 trials: sd = sqrt(6/1500) = 0.063
    assert abs(nees.mean() - 3.0) < 0.25


def test_polar_view_sphere_bias_matches_hand_calculation():
    # Viewed along the polar axis from distance d the WGS84 limb is a circle
    # with tan(theta) = a / sqrt(d^2 - c^2). A sphere of radius R reproduces
    # that cone at rho = (R/a) sqrt(d^2 - c^2 + a^2).
    a, c, R = o.WGS84_A, o.WGS84_C, o.EARTH_MEAN_R
    for d in (42164.0, 1e5, 384400.0):
        pos, T, uv = make(d, 90.0, 360)
        r_sph, _, _ = o.solve_horizon(CAM.los(uv), o.whitening(T, np.full(3, R)))
        expect = R / a * np.sqrt(d**2 - c**2 + a**2)
        # lunar-distance conditioning leaves ~1e-6 km of round-off
        assert np.linalg.norm(r_sph) - d == pytest.approx(expect - d, abs=1e-5)


def test_camera_round_trip():
    s = np.array([[0.01, -0.02, 1.0], [-0.1, 0.05, 1.0]])
    assert np.allclose(CAM.los(CAM.project(s)), s)
