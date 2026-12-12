# Astron Built this AP
# Project 096 | Orbital Mechanics | Continuous global coverage: polar streets of coverage vs Walker delta patterns
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""Verification of the geometry, both coverage-radius engines, Rider's
street relations and the Walker search against closed forms and published
values. Run: python -m pytest -q"""
import numpy as np
import pytest

from coverage import (altitude_for_cap, cap_half_angle, coverage_radius_hull,
                      coverage_radius_triples, elevation_for_cap,
                      polar_streets, positions, rider_design,
                      rider_planes_needed, street_half_width, walker_delta,
                      walker_optimise, worst_coverage_radius)

d, r = np.degrees, np.radians


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_cap_angle_hand_calc():
    # GEO at 0 deg mask: arccos(6378.137/42164.137) = 81.30 deg
    assert d(cap_half_angle(35786.0, 0.0)) == pytest.approx(81.2992, abs=1e-3)
    # inverse relations round-trip
    th = cap_half_angle(1200.0, r(10.0))
    assert altitude_for_cap(th, r(10.0)) == pytest.approx(1200.0, abs=1e-8)
    assert d(elevation_for_cap(th, 1200.0)) == pytest.approx(10.0, abs=1e-10)


def test_platonic_solids():
    # largest empty cap = angle from a face centre to its vertices
    tet = unit([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    octa = np.vstack([np.eye(3), -np.eye(3)])
    g = (1 + 5 ** 0.5) / 2
    ico = unit([[0, a, b * g] for a in (1, -1) for b in (1, -1)] +
               [[a, b * g, 0] for a in (1, -1) for b in (1, -1)] +
               [[a * g, 0, b] for a in (1, -1) for b in (1, -1)])
    expect = {"tet": d(np.arccos(1 / 3)),            # 70.529
              "oct": d(np.arccos(1 / np.sqrt(3))),   # 54.736
              "ico": 37.37736814}
    for name, V in [("tet", tet), ("oct", octa), ("ico", ico)]:
        assert d(coverage_radius_hull(V)) == pytest.approx(expect[name], abs=1e-6)
        assert d(coverage_radius_triples(V)) == pytest.approx(expect[name], abs=1e-6)


def test_engines_agree_and_match_grid():
    rng = np.random.default_rng(7)
    n = 400_000
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    phi = np.pi * (1 + 5 ** 0.5) * k
    G = np.stack([np.sqrt(1 - z * z) * np.cos(phi),
                  np.sqrt(1 - z * z) * np.sin(phi), z], axis=1)
    spacing = np.sqrt(4 * np.pi / n)
    for N in (5, 8, 12):
        V = unit(rng.normal(size=(N, 3)))
        while coverage_radius_hull(V) >= np.pi / 2:   # exact regime only
            V = unit(rng.normal(size=(N, 3)))
        R1 = coverage_radius_hull(V)
        R2 = float(coverage_radius_triples(V))
        assert R1 == pytest.approx(R2, abs=1e-12)
        Rg = np.arccos(np.clip((G @ V.T).max(axis=1), -1, 1)).max()
        assert Rg <= R1 + 1e-12          # the grid can only under-estimate
        assert R1 - Rg < spacing


def test_hemisphere_case_is_bounded():
    # all points in the northern cap: true R = 180 - 30 = 150 deg, set by
    # the antipode of the cap centre; engines give a value in [90, 150]
    az = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    V = np.stack([np.sin(r(30)) * np.cos(az), np.sin(r(30)) * np.sin(az),
                  np.full(6, np.cos(r(30)))], axis=1)
    V = np.vstack([V, [0, 0, 1]])
    for R in (coverage_radius_hull(V), float(coverage_radius_triples(V))):
        assert np.pi / 2 <= R <= r(150) + 1e-12


def test_triples_vectorised_over_time():
    c = walker_delta(7, 7, 5, r(55.7))
    du = np.linspace(0, c[3], 17)
    batch = coverage_radius_triples(positions(c, du))
    single = [coverage_radius_hull(positions(c, x)) for x in du]
    assert np.allclose(batch, single, atol=1e-12)


def test_iridium_street_geometry():
    th = cap_half_angle(780.0, r(8.2))
    c = street_half_width(th, 11)
    assert d(th) == pytest.approx(19.925, abs=1e-3)
    assert d(c) == pytest.approx(11.527, abs=1e-3)
    assert d(th + c) == pytest.approx(31.6, abs=0.2)      # flown spacing
    assert rider_planes_needed(th, 11) == 6


@pytest.mark.parametrize("p,s", [(3, 7), (6, 11)])
def test_rider_is_exact(p, s):
    th, c, dr, seam = rider_design(p, s)
    assert d((p - 1) * dr + seam) == pytest.approx(180.0, abs=1e-10)
    assert seam == pytest.approx(2 * c, abs=1e-12)
    w, _ = worst_coverage_radius(polar_streets(p, s, dr), 240)
    assert w == pytest.approx(th, abs=1e-9)
    # removing the half-spacing phase offset must open gaps
    w0, _ = worst_coverage_radius(polar_streets(p, s, dr, phase=0.0), 240)
    assert w0 > th + r(1.0)


def test_walker_5_5_1_reference():
    # Walker RAE TR 82116 / Ballard: 5/5/1, i = 43.7 deg, R = 69.2 deg
    R, inc = walker_optimise(5, 5, 1)
    assert d(R) == pytest.approx(69.2, abs=0.05)
    assert d(inc) == pytest.approx(43.7, abs=0.1)


def test_walker_10_5_2_reference():
    R, inc = walker_optimise(10, 5, 2)
    assert d(R) == pytest.approx(52.2, abs=0.05)
    assert d(inc) == pytest.approx(57.1, abs=0.1)
