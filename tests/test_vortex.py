"""Tests for the Stage 2 vortex-Gaussian operators and dynamics (Plan 2, section 1.1-1.2).

Run: uv run --no-sync python -m pytest tests/test_vortex.py
All on CPU in float64 with small grids (a few seconds each).
"""

import math
import unittest

import torch
import torch.nn as nn

from vortex_gaussians import (BOUNDARIES, Grid, SpectralPoisson, VortexFlow, VortexState, baroclinic,
                              sample_trilinear, scatter_trilinear, splat_gaussians, stretching)
from vortex_gaussians.model import limit_rate
from vortex_gaussians.splat import grid_gradient, variance_groups

D = torch.float64


def swirl(grid, s=3.0):
    """v = curl(0, 0, phi) with a Gaussian phi: compact, divergence-free, exact omega."""
    P = grid.points(dtype=D)
    c = torch.tensor([(n - 1) * grid.h / 2 for n in grid.shape], dtype=D)
    X, Y, Z = (P - c).unbind(-1)
    phi = torch.exp(-(X ** 2 + Y ** 2 + Z ** 2) / (2 * s * s))
    v = torch.stack([-(Y / s ** 2) * phi, (X / s ** 2) * phi, torch.zeros_like(phi)], -1)
    w = torch.stack([(X * Z / s ** 4) * phi, (Y * Z / s ** 4) * phi,
                     -((X * X + Y * Y) / s ** 4 - 2 / s ** 2) * phi], -1)
    return v, w


def ring(center, R=10.0, sigma=1.5, circulation=1.0, m=192, up_axis=1):
    """Vortex ring of Gaussians around the y axis; moves in -y for circulation > 0."""
    th = torch.arange(m, dtype=D) * 2 * math.pi / m
    c = torch.as_tensor(center, dtype=D)
    x = torch.stack([c[0] + R * torch.cos(th), c[1] + 0 * th, c[2] + R * torch.sin(th)], -1)
    tangent = torch.stack([-torch.sin(th), 0 * th, torch.cos(th)], -1)
    gamma = circulation * tangent * (2 * math.pi * R / m)
    return VortexState(x, gamma, torch.full((m,), sigma ** 2, dtype=D))


def saffman_speed(circulation, R, sigma):
    """Thin Gaussian-core ring speed; core omega ~ exp(-s^2 / (2 sigma^2))."""
    return circulation / (4 * math.pi * R) * (math.log(8 * R / (math.sqrt(2) * sigma)) - 0.558)


def biot_savart(omega, grid, points):
    src = grid.points(dtype=D).reshape(-1, 3)
    w = omega.reshape(-1, 3)
    d = points[:, None, :] - src[None]
    r3 = (d.norm(dim=-1) ** 3).clamp_min(1e-12)
    return (torch.linalg.cross(w[None].expand_as(d), d, dim=-1) / r3[..., None]).sum(1) * grid.cell_volume / (4 * math.pi)


class Splatting(unittest.TestCase):
    def test_scatter_conserves_mass_and_sampling_is_exact_on_linear_fields(self):
        g = Grid((9, 11, 7), 0.5)
        x = torch.rand(200, 3, dtype=D) * torch.tensor(g.lengths, dtype=D)
        val = torch.randn(200, dtype=D)
        self.assertAlmostEqual(float(scatter_trilinear(x, val, g).sum() * g.cell_volume), float(val.sum()), places=10)
        P = g.points(dtype=D)
        lin = 1.0 + P @ torch.tensor([0.3, -1.2, 2.0], dtype=D)
        expect = 1.0 + x @ torch.tensor([0.3, -1.2, 2.0], dtype=D)
        self.assertTrue(torch.allclose(sample_trilinear(lin, x, g), expect, atol=1e-10))

    def test_gaussian_splat_matches_exact_gaussians(self):
        g = Grid((32, 32, 32))
        P = g.points(dtype=D)
        x = torch.rand(50, 3, generator=torch.Generator().manual_seed(0), dtype=D) * 20 + 6
        val = torch.randn(50, generator=torch.Generator().manual_seed(1), dtype=D)
        for sigma, tol in ((1.5, 0.04), (2.5, 0.015)):
            f = splat_gaussians(x, val, torch.full((50,), sigma ** 2, dtype=D), g)
            d2 = ((P[..., None, :] - x) ** 2).sum(-1)
            exact = (val * torch.exp(-d2 / (2 * sigma ** 2)) / (2 * math.pi * sigma ** 2) ** 1.5).sum(-1)
            self.assertLess(float((f - exact).norm() / exact.norm()), tol, f'sigma={sigma}')

    def test_variance_groups_exact_then_quantile(self):
        s2 = torch.tensor([1.0, 1.0, 2.0, 2.0, 3.0], dtype=D)
        groups = variance_groups(s2)
        self.assertEqual(sorted(float(v) for _, v in groups), [1.0, 2.0, 3.0])
        many = torch.linspace(1, 2, 100, dtype=D)
        groups = variance_groups(many, max_groups=4)
        self.assertEqual(len(groups), 4)
        self.assertEqual(sum(len(i) for i, _ in groups), 100)

    def test_splat_is_differentiable_in_position_value_and_variance(self):
        g = Grid((16, 16, 16))
        x = (torch.rand(10, 3, dtype=D) * 8 + 4).requires_grad_()
        val = torch.randn(10, 3, dtype=D, requires_grad=True)
        s2 = torch.tensor(2.0, dtype=D, requires_grad=True)
        (splat_gaussians(x, val, s2, g) ** 2).sum().backward()
        for t in (x, val, s2):
            self.assertTrue(torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0)


class Poisson(unittest.TestCase):
    def test_swirl_exact_for_every_boundary(self):
        g = Grid((32, 32, 32))
        v_true, w = swirl(g)
        for b in BOUNDARIES:
            sol = SpectralPoisson(g, b, dtype=D)
            v, grad = sol.velocity(w)
            self.assertLess(float((v - v_true).norm() / v_true.norm()), 1e-4, b)
            # spectral gradient vs finite differences of the analytic field (interior, 2nd order)
            fd = grid_gradient(v_true, g)[2:-2, 2:-2, 2:-2]
            self.assertLess(float((grad[2:-2, 2:-2, 2:-2] - fd).norm() / fd.norm()), 0.05, b)

    def test_divergence_free_to_roundoff_on_the_solve_grid(self):
        g = Grid((24, 28, 20))
        w = torch.randn(*g.shape, 3, generator=torch.Generator().manual_seed(0), dtype=D)
        for b in ('periodic', 'free_slip'):
            sol = SpectralPoisson(g, b, dtype=D)
            v, _ = sol.velocity(w)
            self.assertLess(float(sol.divergence(v).abs().max() / v.abs().max()), 1e-10, b)
            self.assertGreater(sol.last_projection_residual, 0.1)   # random omega is far from solenoidal

    def test_free_slip_walls_have_no_normal_flow(self):
        g = Grid((24, 24, 24))
        st = ring([11.5, 6.0, 11.5], R=6.0, sigma=1.5)           # close to the y = 0 wall
        v, _ = SpectralPoisson(g, 'free_slip', dtype=D).velocity(splat_gaussians(st.x, st.gamma, st.s2, g))
        scale = float(v.abs().max())
        for a in range(3):
            self.assertLess(float(v.select(a, 0)[..., a].abs().max()) / scale, 1e-10)
            self.assertLess(float(v.select(a, -1)[..., a].abs().max()) / scale, 1e-10)
        self.assertGreater(float(v.select(1, 0)[..., 0].abs().max()) / scale, 1e-2)   # it slips

    def test_ring_free_boundary_matches_biot_savart_and_saffman(self):
        g = Grid((48, 48, 48))
        c = torch.tensor([23.5, 16.0, 23.5], dtype=D)
        st = ring(c, R=10.0, sigma=1.5)
        flow = VortexFlow(g, 'free', fit_beta=False, dtype=D)
        f = flow.fields(st)
        pts = torch.stack([c + torch.tensor([0.0, dy, 0.0], dtype=D) for dy in (-8.0, -4.0, 0.0, 4.0, 8.0)]
                          + [c + torch.tensor([15.0, 0.0, 0.0], dtype=D)])
        ref = biot_savart(f['omega'], g, pts)
        self.assertLess(float((sample_trilinear(f['v'], pts, g) - ref).norm() / ref.norm()), 0.02)
        U = -float(sample_trilinear(f['v'], st.x, g)[:, 1].mean())
        self.assertAlmostEqual(U / saffman_speed(1.0, 10.0, 1.5), 1.0, delta=0.1)
        # circulation: line integral of v around a loop of radius 3 sigma about the core at theta = 0
        phi = torch.arange(256, dtype=D) * 2 * math.pi / 256
        core = c + torch.tensor([10.0, 0.0, 0.0], dtype=D)
        loop = torch.stack([core[0] + 4.5 * torch.cos(phi), core[1] + 4.5 * torch.sin(phi), core[2] + 0 * phi], -1)
        tang = torch.stack([-torch.sin(phi), torch.cos(phi), 0 * phi], -1) * (4.5 * 2 * math.pi / 256)
        circ = float((sample_trilinear(f['v'], loop, g) * tang).sum())
        self.assertAlmostEqual(abs(circ), 1 - math.exp(-4.5), delta=0.03)


class Dynamics(unittest.TestCase):
    def test_stretching_and_baroclinic_conventions(self):
        grad = torch.randn(5, 3, 3, dtype=D)
        gam = torch.randn(5, 3, dtype=D)
        expect = torch.stack([torch.stack([sum(gam[n, j] * grad[n, i, j] for j in range(3)) for i in range(3)])
                              for n in range(5)])                 # sum_j Gamma_j dv_i/dx_j
        self.assertTrue(torch.allclose(stretching(grad, gam), expect))
        # buoyant smoke increasing in +x: the +x side rises faster, so omega_z = dv_y/dx > 0
        self.assertTrue(torch.allclose(baroclinic(torch.tensor([[1.0, 0, 0]], dtype=D)),
                                       torch.tensor([[0, 0, 1.0]], dtype=D)))

    def test_ring_translates_at_its_self_induced_speed(self):
        g = Grid((48, 48, 48))
        st = ring([23.5, 30.0, 23.5], R=10.0, sigma=1.5)
        flow = VortexFlow(g, 'free', fit_beta=False, dtype=D)
        U0 = -float(sample_trilinear(flow.fields(st)['v'], st.x, g)[:, 1].mean())
        y0, gam0 = float(st.x[:, 1].mean()), float(st.gamma.norm(dim=-1).mean())
        for _ in range(20):
            st, info = flow.step(st, dt=10.0)
        self.assertAlmostEqual((y0 - float(st.x[:, 1].mean())) / (200.0 * U0), 1.0, delta=0.05)
        self.assertAlmostEqual(float(st.gamma.norm(dim=-1).mean()) / gam0, 1.0, delta=0.02)
        radius = float((st.x - torch.tensor([23.5, 0.0, 23.5], dtype=D))[:, [0, 2]].norm(dim=-1).mean())
        self.assertAlmostEqual(radius, 10.0, delta=0.01)          # a frozen-field step lets R drift ~ dt
        self.assertLess(info['cfl_velocity'], 1.0)

    def test_zero_start_density_blob_rises(self):
        """Gamma = 0 at rest: torque at the blob's sides must create a rising flow (Plan 2, 1.4)."""
        g = Grid((24, 32, 24))
        P = g.points(dtype=D)
        rho = torch.exp(-((P - torch.tensor([11.5, 8.0, 11.5], dtype=D)) ** 2).sum(-1) / (2 * 3.0 ** 2))
        lattice = P.reshape(-1, 3)
        st = VortexState(lattice.clone(), torch.zeros_like(lattice), torch.ones(lattice.shape[0], dtype=D),
                         volume=torch.ones(lattice.shape[0], dtype=D))
        flow = VortexFlow(g, 'free', beta_init=0.02, dtype=D)
        for _ in range(3):
            st, _ = flow.step(st, 1.0, rho=rho)
        v = flow.fields(st, rho)['v']
        self.assertGreater(sample_trilinear(v, torch.tensor([[11.5, 8.0, 11.5]], dtype=D), g)[0, 1].item(), 0)
        flow.raw_beta.data.neg_()                                   # beta < 0: sinks
        st2 = VortexState(lattice.clone(), torch.zeros_like(lattice), torch.ones(lattice.shape[0], dtype=D),
                          volume=torch.ones(lattice.shape[0], dtype=D))
        st2, _ = flow.step(st2, 1.0, rho=rho)
        v2 = flow.fields(st2, rho)['v']
        self.assertLess(sample_trilinear(v2, torch.tensor([[11.5, 8.0, 11.5]], dtype=D), g)[0, 1].item(), 0)

    def _smoke_rollout(self, flow, steps=3):
        g = flow.grid
        gen = torch.Generator().manual_seed(0)
        x = torch.tensor([7.5, 6.0, 7.5], dtype=D) + 2.0 * torch.randn(300, 3, generator=gen, dtype=D)
        n = x.shape[0]
        st = VortexState(x, torch.zeros(n, 3, dtype=D), torch.full((n,), 1.5, dtype=D),
                         mass=torch.full((n,), 0.1, dtype=D), s2_rho=torch.full((n,), 2.0, dtype=D))
        loss = 0
        for _ in range(steps):
            st, _ = flow.step(st, 1.0)
            loss = loss + (flow.fields(st)['v'][..., 1] ** 2).mean() + (st.x[:, 1] ** 2).mean() * 1e-3
        return loss

    def test_autograd_through_steps_matches_finite_differences(self):
        g = Grid((16, 20, 16))
        flow = VortexFlow(g, 'free', beta_init=0.05, nu_init=0.2, fit_nu=True, dtype=D)
        loss = self._smoke_rollout(flow)
        loss.backward()
        for p in (flow.raw_beta, flow.raw_nu):
            ana, eps = float(p.grad), 1e-5
            with torch.no_grad():
                p.add_(eps); lp = float(self._smoke_rollout(flow))
                p.sub_(2 * eps); lm = float(self._smoke_rollout(flow))
                p.add_(eps)
            fd = (lp - lm) / (2 * eps)
            self.assertNotEqual(ana, 0.0)
            self.assertAlmostEqual(ana / fd, 1.0, delta=1e-3)

    def test_parameterisation_and_correction_field(self):
        g = Grid((12, 12, 12))
        flow = VortexFlow(g, 'periodic', beta_init=0.03, nu_init=0.0, fit_nu=False, dtype=D)
        self.assertAlmostEqual(flow.beta.item(), 0.03, places=12)
        self.assertEqual(float(flow.nu), 0.0)
        self.assertAlmostEqual(VortexFlow(g, nu_init=0.05, fit_nu=True, dtype=D).nu.item(), 0.05, places=8)

        class Uniform(nn.Module):
            def __init__(self):
                super().__init__()
                self.u = nn.Parameter(torch.tensor([0.0, 0.5, 0.0], dtype=D))

            def forward(self, p):
                return self.u.expand_as(p)

        flow = VortexFlow(g, 'periodic', fit_beta=False, correction=Uniform(), dtype=D)
        st = VortexState(torch.full((4, 3), 5.0, dtype=D), torch.zeros(4, 3, dtype=D), torch.ones(4, dtype=D))
        new, info = flow.step(st, 2.0)
        self.assertTrue(torch.allclose(new.x - st.x, torch.tensor([0.0, 1.0, 0.0], dtype=D).expand(4, 3)))
        self.assertAlmostEqual(info['correction_penalty'].item(), 0.25 / 3, places=12)

    def test_append_inflow_with_zero_circulation(self):
        a = VortexState(torch.zeros(2, 3), torch.ones(2, 3), torch.ones(2), mass=torch.ones(2), s2_rho=torch.ones(2))
        b = VortexState(torch.zeros(3, 3), torch.zeros(3, 3), torch.ones(3), mass=torch.ones(3), s2_rho=torch.ones(3))
        c = a.append(b)
        self.assertEqual(c.n, 5)
        self.assertEqual(float(c.gamma[2:].abs().sum()), 0.0)
        with self.assertRaises(ValueError):
            a.append(VortexState(torch.zeros(1, 3), torch.zeros(1, 3), torch.ones(1)))


class StabilityGuards(unittest.TestCase):
    """Guards against the blow-ups in analysis/stage2_blowup_diagnostic.py (off by default)."""

    def blob(self, g, extra=()):
        gen = torch.Generator().manual_seed(1)
        x = torch.tensor([11.0, 10.0, 11.0], dtype=D) + 2.0 * torch.randn(200, 3, generator=gen, dtype=D)
        x = torch.cat([x, torch.tensor(list(extra), dtype=D).view(-1, 3)])
        n = len(x)
        gamma = 0.5 * torch.randn(n, 3, generator=gen, dtype=D)
        return VortexState(x, gamma, torch.full((n,), 2.0, dtype=D), mass=torch.full((n,), 0.1, dtype=D),
                           s2_rho=torch.full((n,), 2.0, dtype=D))

    def test_limit_rate(self):
        gamma = torch.tensor([[1.0, 0, 0], [0, 2.0, 0], [0, 0, 0]], dtype=D)
        rate = torch.tensor([[0.05, 0, 0], [0, 0, 3.0], [1.0, 0, 0]], dtype=D)
        out = limit_rate(rate, gamma, 0.1)
        self.assertTrue(torch.equal(out[0], rate[0]))                        # within the bound
        self.assertAlmostEqual(out[1].norm().item(), 0.2, places=12)          # scaled to 0.1 * |Gamma|
        self.assertTrue(torch.allclose(out[1] / out[1].norm(), rate[1] / rate[1].norm()))
        self.assertEqual(out[2].abs().sum().item(), 0.0)                      # no circulation, no growth

    def test_stretch_rate_max_bounds_growth_and_is_inert_when_loose(self):
        g = Grid((22, 24, 22))
        st = self.blob(g)
        free = VortexFlow(g, 'free', dtype=D)
        loose = VortexFlow(g, 'free', stretch_rate_max=1e9, dtype=D)
        tight = VortexFlow(g, 'free', stretch_rate_max=0.01, dtype=D)
        _, r_free = free.rates(st, free.fields(st))
        _, r_loose = loose.rates(st, loose.fields(st))
        _, r_tight = tight.rates(st, tight.fields(st))
        self.assertTrue(torch.equal(r_free, r_loose))
        self.assertTrue((r_tight.norm(dim=-1) <= 0.01 * st.gamma.norm(dim=-1) * (1 + 1e-12)).all())
        self.assertGreater((r_free.norm(dim=-1) > 0.01 * st.gamma.norm(dim=-1)).sum().item(), 0)
        with self.assertRaises(ValueError):
            VortexFlow(g, 'free', stretch_rate_max=0.0, dtype=D)

    def test_volume_cap_and_no_torque_outside_the_grid(self):
        g = Grid((22, 24, 22))
        outside = (g.lengths[0] + 1.0, 10.0, 11.0)                 # just past the x face
        st = self.blob(g, extra=outside)
        st = VortexState(st.x, torch.zeros_like(st.gamma), st.s2, st.mass, st.s2_rho)
        f = VortexFlow(g, 'free', beta_init=0.02, dtype=D).fields(st)
        rho_x = sample_trilinear(f['rho'], st.x, g)

        plain = VortexFlow(g, 'free', beta_init=0.02, dtype=D)
        capped = VortexFlow(g, 'free', beta_init=0.02, volume_max=1.0, dtype=D)
        guarded = VortexFlow(g, 'free', beta_init=0.02, torque_inside_only=True, dtype=D)
        self.assertGreater(plain.volumes(st, rho_x).max().item(), 1.0)
        self.assertLessEqual(capped.volumes(st, rho_x).max().item(), 1.0)
        _, d_plain = plain.rates(st, f)
        _, d_guard = guarded.rates(st, f)
        self.assertFalse(g.inside(st.x[-1:]).item())
        self.assertGreater(d_plain[-1].norm().item(), 0)            # clamped border gradient spins it up
        self.assertEqual(d_guard[-1].norm().item(), 0.0)
        self.assertTrue(torch.equal(d_plain[:-1], d_guard[:-1]))   # particles inside are unchanged


if __name__ == '__main__':
    unittest.main()
