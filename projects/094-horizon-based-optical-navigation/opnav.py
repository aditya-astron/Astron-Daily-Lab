# Astron Built this AP
# Project 094 | Navigation | Horizon-based optical navigation by Cholesky-style whitening
# Author: Aditya (aditya-astron)
# Date: 2026-12-11 IST
"""
Horizon-based OPNAV: recover the camera-to-planet-centre vector from points
on the lit limb of a triaxial ellipsoid, given camera attitude.

Model. Planet surface in planet-fixed coordinates: x^T A_P x = 1 with
A_P = diag(1/a^2, 1/b^2, 1/c^2) = D^2. Camera frame x_C = T x_P, so a camera
frame vector maps into the "whitened" space where the planet is a unit sphere
by U = D T^T (U^T U = T A_P T^T = A_C, the camera-frame shape matrix).

For a unit sphere seen from distance |r'| > 1 every horizon line of sight
s' makes the same angle with the centre direction r':

    s'_hat . r' = sqrt(r'^T r' - 1)          (tangent cone)

so with n = r' / sqrt(r'^T r' - 1) each horizon point gives one linear
equation s'_hat . n = 1. Stack them as H n = 1, solve by least squares, then

    r' = n / sqrt(n^T n - 1),     r_C = U^-1 r'

No iteration and no initial guess (Christian and Robinson).
"""
import numpy as np


WGS84_A = 6378.137          # km, equatorial radius
WGS84_C = 6356.752314245    # km, polar radius
EARTH_MEAN_R = 6371.0088    # km, IUGG mean radius (used by the sphere baseline)


class Camera:
    """Ideal pinhole camera, focal length and principal point in pixels."""

    def __init__(self, n_px=1024, fov_deg=20.0):
        self.n_px = n_px
        self.cx = self.cy = (n_px - 1) / 2.0
        self.f = (n_px / 2.0) / np.tan(np.radians(fov_deg) / 2.0)

    def project(self, s):
        """Camera-frame LOS vectors (N,3) -> pixel coordinates (N,2)."""
        s = np.atleast_2d(s)
        return np.column_stack((self.cx + self.f * s[:, 0] / s[:, 2],
                                self.cy + self.f * s[:, 1] / s[:, 2]))

    def los(self, uv):
        """Pixel coordinates (N,2) -> camera-frame LOS vectors (N,3), z = 1."""
        uv = np.atleast_2d(uv)
        return np.column_stack(((uv[:, 0] - self.cx) / self.f,
                                (uv[:, 1] - self.cy) / self.f,
                                np.ones(len(uv))))


def pointing_dcm(cam_pos_p, roll=0.0, north=(0.0, 0.0, 1.0)):
    """Planet-to-camera DCM T with the boresight (+z) on the planet centre.

    `roll` rotates the image about the boresight so tests are not tied to a
    convenient axis alignment."""
    z = -np.asarray(cam_pos_p, float)
    z /= np.linalg.norm(z)
    ref = np.asarray(north, float)
    if abs(z @ ref) > 0.99:
        ref = np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    cr, sr = np.cos(roll), np.sin(roll)
    xr, yr = cr * x + sr * y, -sr * x + cr * y
    return np.vstack((xr, yr, z))          # rows are camera axes in planet frame


def whitening(T, radii):
    """U = D T^T, mapping camera-frame vectors into unit-sphere space."""
    return np.diag(1.0 / np.asarray(radii, float)) @ T.T


def limb_points(cam_pos_p, T, radii, phi):
    """Exact horizon points of the ellipsoid for limb angles phi (rad).

    In whitened space the horizon is the circle of tangency on the unit
    sphere: centre y_c/|y_c|^2, radius sqrt(1 - 1/|y_c|^2), in the plane
    normal to the camera position y_c. Returns camera-frame LOS vectors."""
    D = np.diag(1.0 / np.asarray(radii, float))
    yc = D @ np.asarray(cam_pos_p, float)
    d2 = yc @ yc
    k = yc / np.sqrt(d2)
    # in-plane basis tied to the camera x axis so phi is an image angle
    e1 = D @ T[0]
    e1 -= (e1 @ k) * k
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(k, e1)
    rho = np.sqrt(1.0 - 1.0 / d2)
    y = yc / d2 + rho * (np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2))
    x_p = y / np.diag(D)                    # back to planet-fixed coordinates
    return (x_p - cam_pos_p) @ T.T          # LOS from camera, camera frame


def solve_horizon(s_cam, U):
    """Non-iterative horizon solution. s_cam: (N,3) camera-frame LOS.

    Returns r_C, the planet centre relative to the camera in the camera
    frame, plus n and H for the covariance step."""
    sp = s_cam @ U.T
    H = sp / np.linalg.norm(sp, axis=1, keepdims=True)
    n, *_ = np.linalg.lstsq(H, np.ones(len(H)), rcond=None)
    nn = n @ n
    if nn <= 1.0:
        raise ValueError("degenerate horizon fit: n^T n <= 1")
    r_white = n / np.sqrt(nn - 1.0)
    return np.linalg.solve(U, r_white), n, H


def covariance(uv, cam, U, n, sigma_px):
    """First-order covariance of r_C for independent pixel noise sigma_px.

    Perturbing row i of H by d(s'_hat_i) changes the residual by
    n^T d(s'_hat_i) = g_i^T d(uv_i). At the noise-free solution (H n = 1)
    least squares gives dn = -(H^T H)^-1 sum_i h_i g_i^T d(uv_i), so

        P_n = sigma^2 (H^T H)^-1 [sum_i |g_i|^2 h_i h_i^T] (H^T H)^-1
        dr' / dn = k I - k^3 n n^T,  k = (n^T n - 1)^-1/2
        P_r = U^-1 J P_n J^T U^-T
    """
    s = cam.los(uv)
    w = s @ U.T
    wn = np.linalg.norm(w, axis=1)
    h = w / wn[:, None]
    # d(s)/d(u,v) = [e_x, e_y] / f, d(h)/d(w) = (I - h h^T)/|w|
    ds = np.zeros((3, 2))
    ds[0, 0] = ds[1, 1] = 1.0 / cam.f
    dw = U @ ds                                    # (3,2), same for all points
    proj_n = n[None, :] - (h @ n)[:, None] * h     # (I - h h^T) n for each point
    g = (proj_n / wn[:, None]) @ dw                # (N,2)
    HtH_inv = np.linalg.inv(h.T @ h)
    M = (h * (g * g).sum(axis=1)[:, None]).T @ h
    P_n = sigma_px**2 * HtH_inv @ M @ HtH_inv
    k = 1.0 / np.sqrt(n @ n - 1.0)
    J = k * np.eye(3) - k**3 * np.outer(n, n)
    Ui = np.linalg.inv(U)
    return Ui @ J @ P_n @ J.T @ Ui.T


def full_limb_sphere_sigma(rho, R, sigma_ang, N):
    """Closed-form 1-sigma range and lateral errors for a sphere, full limb.

    With N points evenly spread on the limb and radial angular noise
    sigma_ang, least squares is an equal-weight circle fit: the cone half
    angle theta has variance sigma^2/N and each centre axis 2 sigma^2/N.
    rho = R / sin(theta) gives d(rho)/d(theta) = -rho^2 cos(theta) / R."""
    cos_t = np.sqrt(1.0 - (R / rho) ** 2)
    sig_range = rho**2 * cos_t / R * sigma_ang / np.sqrt(N)
    sig_lat = rho * sigma_ang * np.sqrt(2.0 / N)
    return sig_range, sig_lat


def scene(rho_km, lat_deg, lon_deg=0.0, roll=0.3, radii=(WGS84_A, WGS84_A, WGS84_C)):
    """Camera at range rho over planetocentric (lat, lon), pointed at centre."""
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    pos = rho_km * np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    T = pointing_dcm(pos, roll)
    return pos, T, np.asarray(radii, float)


def limb_angles(n_points, span_deg, centre_deg=0.0):
    """Evenly spaced limb angles over an arc (full circle when span = 360)."""
    span = np.radians(span_deg)
    if span_deg >= 360.0:
        return np.radians(centre_deg) + np.arange(n_points) * 2.0 * np.pi / n_points
    return np.radians(centre_deg) + np.linspace(-span / 2, span / 2, n_points)


def points_per_pixel(cam, pos, radii, span_deg):
    """One limb sample per pixel of arc length, as an edge detector gives."""
    theta = np.arcsin(np.mean(radii) / np.linalg.norm(pos))
    r_img = cam.f * np.tan(theta)
    return max(8, int(round(r_img * np.radians(span_deg))))
