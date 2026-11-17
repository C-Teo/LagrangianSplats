"""Tests for the momentum prior (velocity_training/momentum.py) and density splatting.

Run: uv run --no-sync python -m unittest tests.test_momentum -v
"""

import math
import unittest

import torch
import torch.nn.functional as F

from utils.splat_grid import gaussian_blur3d, splat_density
from velocity_training.momentum import (
    MomentumPrior, advect_vorticity_field_torch, buoyancy_source_torch, compute_velocity_gradient_torch,
    laplacian_torch, momentum_loss, vorticity_step,
)

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
INTERIOR = (slice(1, -1),) * 3


def legacy_ns_step(omega_prev, v_prev, dt):
    """The inline code from the original train.py, copied verbatim (the paper baseline)."""
    ns_vorticity = advect_vorticity_field_torch(omega_prev, v_prev, dt, inflow_height_ratio=0.0)
    grad_u = compute_velocity_gradient_torch(v_prev)
    omega_dot_grad = torch.einsum('...i,...ij->...j', ns_vorticity, grad_u)
    return ns_vorticity + omega_dot_grad * dt


def random_fields(device, shape=(10, 14, 9), seed=0, dtype=torch.float32):
    g = torch.Generator(device='cpu').manual_seed(seed)
    w = torch.randn(*shape, 3, generator=g, dtype=dtype).to(device)
    v = torch.randn(*shape, 3, generator=g, dtype=dtype).to(device)
    w_next = torch.randn(*shape, 3, generator=g, dtype=dtype).to(device)
    rho = torch.rand(*shape, generator=g, dtype=dtype).to(device)
    return w, v, w_next, rho


class OrigModeIsBitIdentical(unittest.TestCase):
    def test_orig_matches_legacy_inline_code(self):
        for device in DEVICES:
            w, v, w_next, _ = random_fields(device)
            prior = MomentumPrior(mode='orig', device=device)
            for dt in (1.0, 0.5):
                legacy = legacy_ns_step(w, v, dt)
                new = vorticity_step(w, v, dt, prior)
                self.assertTrue(torch.equal(legacy, new), f'orig step differs on {device}, dt={dt}')
                self.assertTrue(torch.equal(F.l1_loss(legacy, w_next), momentum_loss(w, v, w_next, dt, prior)))

    def test_orig_gradients_match_legacy(self):
        for device in DEVICES:
            w, v, w_next, _ = random_fields(device)
            grads = []
            for fn in (lambda a, b: legacy_ns_step(a, b, 1.0),
                       lambda a, b: vorticity_step(a, b, 1.0, MomentumPrior(mode='orig', device=device))):
                a, b = w.clone().requires_grad_(), v.clone().requires_grad_()
                F.l1_loss(fn(a, b), w_next).backward()
                grads.append((a.grad, b.grad))
            self.assertTrue(torch.equal(grads[0][0], grads[1][0]) and torch.equal(grads[0][1], grads[1][1]))


class NewTerms(unittest.TestCase):
    def test_orig_fixed_uses_correct_stretching(self):
        w, v, _, _ = random_fields('cpu')
        adv = advect_vorticity_field_torch(w, v, 1.0, inflow_height_ratio=0.0)
        g = compute_velocity_gradient_torch(v)
        expected = adv + torch.einsum('...j,...ij->...i', adv, g)
        got = vorticity_step(w, v, 1.0, MomentumPrior(mode='orig_fixed', device='cpu'))
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_buoyancy_is_grad_rho_cross_up(self):
        # rho = a x^2 + b y z + c z: grad = (2ax, bz, by + c); grad x e_y = (-(by + c), 0, 2ax)
        n = 8
        r = torch.arange(n, dtype=torch.float64)
        x, y, z = torch.meshgrid(r, r, r, indexing='ij')
        a, b, c = 0.3, -0.7, 1.1
        rho = a * x**2 + b * y * z + c * z
        B = buoyancy_source_torch(rho)
        expected = torch.stack([-(b * y + c), torch.zeros_like(x), 2 * a * x], -1)
        torch.testing.assert_close(B[INTERIOR], expected[INTERIOR], rtol=0, atol=1e-10)

    def test_laplacian_of_quadratic(self):
        n = 7
        r = torch.arange(n, dtype=torch.float64)
        x, y, z = torch.meshgrid(r, r, r, indexing='ij')
        f = torch.stack([x**2, y**2 + z**2, x * y * z], -1)      # laplacians: 2, 4, 0
        L = laplacian_torch(f)
        expected = torch.stack([torch.full_like(x, 2.0), torch.full_like(x, 4.0), torch.zeros_like(x)], -1)
        torch.testing.assert_close(L[INTERIOR], expected[INTERIOR], rtol=0, atol=1e-10)
        self.assertEqual(float(L[0].abs().max()), 0.0)

    def test_boussinesq_reduces_to_orig_fixed_and_is_linear_in_beta(self):
        # float64: the check subtracts two O(1) predictions to isolate an O(1e-2) term
        w, v, _, rho = random_fields('cpu', dtype=torch.float64)
        fixed = vorticity_step(w, v, 1.0, MomentumPrior(mode='orig_fixed', device='cpu'))
        zero = vorticity_step(w, v, 1.0, MomentumPrior(mode='boussinesq', beta_init=0.0, device='cpu'), rho)
        torch.testing.assert_close(zero, fixed, rtol=0, atol=0)
        dt, beta = 0.7, 0.012
        p = MomentumPrior(mode='boussinesq', beta_init=beta, device='cpu')
        diff = vorticity_step(w, v, dt, p, rho) - vorticity_step(
            w, v, dt, MomentumPrior(mode='boussinesq', beta_init=0.0, device='cpu'), rho)
        beta32 = float(torch.tensor(beta, dtype=torch.float32) / 1e-2 * 1e-2)   # beta as stored
        torch.testing.assert_close(diff, dt * beta32 * buoyancy_source_torch(rho), rtol=1e-6, atol=1e-9)

    def test_beta_and_nu_receive_gradients(self):
        w, v, w_next, rho = random_fields('cpu')
        p = MomentumPrior(mode='boussinesq', beta_init=0.01, nu_init=0.02, fit_nu=True, device='cpu')
        momentum_loss(w, v, w_next, 1.0, p, rho).backward()
        self.assertNotEqual(float(p.raw_beta.grad), 0.0)
        self.assertNotEqual(float(p.raw_nu.grad), 0.0)
        p.step_prior()
        self.assertNotAlmostEqual(p.beta.item(), 0.01, places=8)

    def test_parameterisation_round_trips(self):
        p = MomentumPrior(mode='boussinesq', beta_init=-0.004, nu_init=0.03, fit_nu=True, device='cpu')
        self.assertAlmostEqual(float(p.beta), -0.004, places=7)
        self.assertAlmostEqual(float(p.nu), 0.03, places=7)
        q = MomentumPrior(mode='boussinesq', beta_init=0.01, device='cpu')
        self.assertEqual(float(q.nu), 0.0)                      # nu off by default
        self.assertIsNone(MomentumPrior(mode='orig', device='cpu').optimizer)

    def test_boussinesq_requires_density(self):
        w, v, _, _ = random_fields('cpu')
        with self.assertRaises(ValueError):
            vorticity_step(w, v, 1.0, MomentumPrior(mode='boussinesq', device='cpu'))

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            MomentumPrior(mode='boussinesqq', device='cpu')


class Splatting(unittest.TestCase):
    shape = (11, 16, 9)
    lengths = (100.0, 150.0, 80.0)

    def cell_volume(self):
        return math.prod(L / (n - 1) for L, n in zip(self.lengths, self.shape))

    def test_point_on_a_node_lands_on_that_node(self):
        L = torch.tensor(self.lengths, dtype=torch.float64)
        node = torch.tensor([3, 5, 4], dtype=torch.float64)
        xyz = (node / (torch.tensor(self.shape, dtype=torch.float64) - 1) * L)[None]
        rho = splat_density(xyz, torch.tensor([2.0], dtype=torch.float64), self.shape, L, blur_sigma=0)
        self.assertAlmostEqual(float(rho[3, 5, 4]) * self.cell_volume(), 2.0, places=9)
        self.assertAlmostEqual(float(rho.sum()) * self.cell_volume(), 2.0, places=9)

    def test_mass_is_conserved_and_outside_points_dropped(self):
        g = torch.Generator().manual_seed(0)
        L = torch.tensor(self.lengths, dtype=torch.float64)
        xyz = torch.rand(500, 3, generator=g, dtype=torch.float64) * L
        mass = torch.rand(500, generator=g, dtype=torch.float64)
        outside = torch.tensor([[-5.0, 10, 10], [10, 10, 200]], dtype=torch.float64)
        rho = splat_density(torch.cat([xyz, outside]), torch.cat([mass, torch.ones(2, dtype=torch.float64)]),
                            self.shape, L, blur_sigma=0)
        self.assertAlmostEqual(float(rho.sum()) * self.cell_volume(), float(mass.sum()), places=8)

    def test_blur_preserves_interior_mass(self):
        f = torch.zeros(21, 21, 21, dtype=torch.float64)
        f[10, 10, 10] = 1.0
        b = gaussian_blur3d(f, 1.0)
        self.assertAlmostEqual(float(b.sum()), 1.0, places=9)
        self.assertGreater(float(b[10, 10, 10]), float(b[11, 10, 10]))


if __name__ == '__main__':
    unittest.main()
