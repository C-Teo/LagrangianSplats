"""GT-free beta estimate from smoke kinematics (analysis/beta_range_estimate.py)."""

import math

import numpy as np
import pytest
import torch

from analysis.beta_range_estimate import beta_estimates, fit_kinematics, plume_profile


def column_with_cap(h=2.0, shape=(30, 40, 30), radius=6.0, top=60.0, cap=10.0):
    """Density grid (node i at i*h): a thin column of density 1 up to `top`, a cylinder of radius
    `radius` and density 3 in its top `cap`, and a faint background of 0.02 everywhere."""
    i, j, k = torch.meshgrid(*(torch.arange(n, dtype=torch.float64) for n in shape), indexing='ij')
    x, y, z = i * h, j * h, k * h
    r = ((x - 30) ** 2 + (z - 30) ** 2).sqrt()
    rho = torch.full(shape, 0.02, dtype=torch.float64)
    rho[(r <= 2) & (y <= top)] = 1.0
    rho[(r <= radius) & (y <= top) & (y > top - cap)] = 3.0
    return rho


def test_plume_profile_front_and_cap():
    rho = column_with_cap()
    prof = plume_profile(rho, 2.0, threshold=0.5, band=8.0)
    # top layer above threshold is y = 60 (density 3), the next (62) is background 0.02:
    # crossing at 60 + 2 * (3 - 0.5) / (3 - 0.02)
    assert prof['front'] == pytest.approx(60 + 2 * 2.5 / 2.98)
    assert prof['cap_radius'] == pytest.approx(6.0, rel=0.15)                # footprint of the cylinder
    assert prof['rho_cap'] == pytest.approx(3.0)                             # band stays inside the cap
    assert plume_profile(rho, 2.0, threshold=0.01, band=8.0)['front'] == pytest.approx(78)  # background
    assert plume_profile(rho, 2.0, threshold=5.0, band=8.0) is None


def test_plume_profile_up_axis_and_scale():
    """The profile follows the up axis, and scaling the density with the threshold changes only rho_cap."""
    rho = column_with_cap()
    p1 = plume_profile(rho, 2.0, 0.5, 8.0)
    p2 = plume_profile(rho.permute(1, 0, 2), 2.0, 0.5, 8.0, up=0)
    assert p1 == pytest.approx(p2)
    p3 = plume_profile(10 * rho, 2.0, 5.0, 8.0)
    assert p3['front'] == pytest.approx(p1['front']) and p3['cap_radius'] == pytest.approx(p1['cap_radius'])
    assert p3['rho_cap'] == pytest.approx(10 * p1['rho_cap'])


def test_fit_kinematics_recovers_motion():
    t = np.arange(0, 20, 2.0)
    h = 5 + 0.3 * t + 0.5 * 0.02 * t ** 2
    k = fit_kinematics(t, h)
    assert k['a'] == pytest.approx(0.02) and k['u0'] == pytest.approx(0.3)
    k = fit_kinematics(t, 5 + 0.7 * t)
    assert k['U'] == pytest.approx(0.7) and k['a'] == pytest.approx(0, abs=1e-12)


def test_beta_estimates():
    # b = beta * rho; a buoyant cap rising at U = C sqrt(b R)
    beta, rho, R = 0.01, 2.0, 4.0
    b = beta * rho
    est = beta_estimates(a=0.5 * b, rho_a=rho, U=0.8 * math.sqrt(b * R), R=R, rho_u=rho)
    assert est['beta_min_from_acceleration'] == pytest.approx(0.5 * beta)           # a lower bound
    lo, hi = est['beta_from_rise']
    assert lo <= beta <= hi                                                         # C = 0.8 is in range
    assert lo == pytest.approx(beta * (0.8 / 1.2) ** 2) and hi == pytest.approx(beta * (0.8 / 0.5) ** 2)
    none = beta_estimates(a=-0.1, rho_a=rho, U=0.0, R=R, rho_u=rho)
    assert none == {'beta_min_from_acceleration': None, 'beta_from_rise': None}


def test_estimate_scales_with_density_units():
    """beta is only defined with rho: doubling rho halves every estimate (b = beta rho fixed)."""
    e1 = beta_estimates(0.01, 1.0, 0.5, 3.0, 1.0)
    e2 = beta_estimates(0.01, 2.0, 0.5, 3.0, 2.0)
    assert e2['beta_min_from_acceleration'] == pytest.approx(e1['beta_min_from_acceleration'] / 2)
    assert e2['beta_from_rise'] == pytest.approx([v / 2 for v in e1['beta_from_rise']])


def test_plume_profile_flags_front_at_grid_top():
    """A front in the top layer is clipped by the grid, so the rise speed would be underestimated."""
    rho = column_with_cap()
    assert plume_profile(rho, 2.0, 0.5, 8.0)['at_top'] is False
    assert plume_profile(rho, 2.0, 0.01, 8.0)['at_top'] is True              # background reaches the top
