"""Tests for item D: the learnable initial flow (vortex_gaussians/initial_flow.py) and its
joint fit with beta through the window trainer. CPU, float64, the trainer test fixture."""

import unittest

import torch

from tests.test_train_vortex import DT, TRUE_BETA, Fixture, soft_render
from vortex_gaussians import Grid, VortexState
from vortex_gaussians.initial_flow import InitialFlow, circulation_from_vorticity, curl
from vortex_gaussians.train_vortex import fit_window, window_loss, with_initial_circulation

D = torch.float64


def rotation(grid, rate=0.3):
    """Solid-body rotation about the y axis through the grid centre: curl = (0, 2 rate, 0)."""
    P = grid.points(dtype=D)
    c = torch.tensor([(n - 1) * grid.h / 2 for n in grid.shape], dtype=D)
    X, _, Z = (P - c).unbind(-1)
    return torch.stack([rate * Z, torch.zeros_like(X), -rate * X], -1)


class TestInitialFlow(unittest.TestCase):
    def test_curl_of_solid_body_rotation(self):
        g = Grid((8, 9, 10), h=2.0)
        w = curl(rotation(g), g)
        self.assertTrue(torch.allclose(w, torch.tensor([0.0, 0.6, 0.0], dtype=D).expand_as(w), atol=1e-12))

    def test_sharing_conserves_circulation_and_matches_the_c1_oracle(self):
        from analysis.stage2_scalarsyn import source_share
        g = Grid((8, 9, 10), h=2.0)
        gen = torch.Generator().manual_seed(0)
        x = torch.rand(400, 3, generator=gen, dtype=D) * torch.tensor(g.lengths, dtype=D)
        omega = torch.randn(8, 9, 10, 3, generator=gen, dtype=D)
        gamma = circulation_from_vorticity(x, omega, g)
        self.assertTrue(torch.allclose(gamma, source_share(x, omega, g)))
        # Each occupied node's omega * h^3 is handed out in full (trilinear weights sum to one).
        count = torch.zeros(8, 9, 10, dtype=D)
        from vortex_gaussians.splat import scatter_trilinear
        count = scatter_trilinear(x, torch.ones(400, dtype=D), g)
        expected = (omega * g.cell_volume)[count > 1e-8 / g.cell_volume].sum(0)
        self.assertTrue(torch.allclose(gamma.sum(0), expected, rtol=1e-9, atol=1e-9))

    def test_factor_one_with_a_velocity_init_is_the_oracle_map(self):
        g = Grid((8, 9, 10), h=2.0)
        v = rotation(g)
        f = InitialFlow(g, 1, init=v, dtype=D)
        self.assertTrue(torch.equal(f.velocity(), v))
        x = torch.rand(50, 3, generator=torch.Generator().manual_seed(1), dtype=D) * 10 + 2
        self.assertTrue(torch.allclose(f(x), circulation_from_vorticity(x, curl(v, g), g)))
        coarse = InitialFlow(g, 2, init=v, dtype=D)
        self.assertEqual(tuple(coarse.u.shape), (4, 5, 5, 3))
        # A linear field survives coarsening and upsampling, so its curl does too.
        self.assertTrue(torch.allclose(curl(coarse.velocity(), g), curl(v, g), atol=1e-10))
        self.assertEqual(InitialFlow(g, 2, dtype=D).penalty().item(), 0.0)
        with self.assertRaises(ValueError):
            InitialFlow(g, 1, init=torch.zeros(3, 3, 3, 3, dtype=D))


class TestLearnInitialFlow(unittest.TestCase):
    """Targets rendered from a rollout that starts with a known swirl; learn it back."""

    @classmethod
    def setUpClass(cls):
        fx = Fixture(frames=3)
        cls.fx = fx
        g = fx.grid
        cls.true = InitialFlow(g, 2, init=0.6 * rotation(g, 1.0), trainable=False, dtype=D)
        with torch.no_grad():
            start = with_initial_circulation(fx.window, cls.true(fx.window.initial.x))
            _, _, states = window_loss(fx.flow(TRUE_BETA, fit=False), start, DT,
                                       lambda *a: (0.0, None), backward=False, keep_states=True)
        for t, s in zip(fx.window.observed_frames, states):
            for cam in fx.cameras[t]:
                cam.original_image = soft_render(cam, fx.window.appearance.view(s.x))
        cls.true_gamma = start.initial.gamma

    def loss_at(self, u):
        f = InitialFlow(self.fx.grid, 2, dtype=D)
        with torch.no_grad():
            f.u.copy_(u)
            w = with_initial_circulation(self.fx.window, f(self.fx.window.initial.x))
            return window_loss(self.fx.flow(TRUE_BETA, fit=False), w, DT, self.fx.observe, backward=False)[0]

    def test_gradient_wrt_initial_field_matches_finite_difference(self):
        fx = self.fx
        f = InitialFlow(fx.grid, 2, init=0.3 * rotation(fx.grid, 1.0), dtype=D)
        flow = fx.flow(TRUE_BETA, fit=False)
        window_loss(flow, with_initial_circulation(fx.window, f(fx.window.initial.x)), DT, fx.observe,
                    backward=True, checkpoint=True)
        d = torch.randn(f.u.shape, generator=torch.Generator().manual_seed(2), dtype=D)
        autograd = float((f.u.grad * d).sum())
        eps = 1e-5
        fd = (self.loss_at(f.u.detach() + eps * d) - self.loss_at(f.u.detach() - eps * d)) / (2 * eps)
        self.assertLess(abs(autograd - fd) / max(abs(fd), 1e-12), 1e-4)

    def test_learns_the_initial_swirl_from_rest(self):
        fx = self.fx
        flow = fx.flow(TRUE_BETA, fit=False)
        f = InitialFlow(fx.grid, 2, dtype=D)
        history, final = fit_window(flow, fx.window, DT, fx.observe, epochs=100, lr=0.1, initial=f,
                                    initial_lr=0.1, train_beta=False)
        self.assertLess(final['loss'], 0.1 * history[0]['loss'])
        with torch.no_grad():
            learned = f(fx.window.initial.x)
        cos = float((learned * self.true_gamma).sum() / (learned.norm() * self.true_gamma.norm()))
        self.assertGreater(cos, 0.75)
        self.assertIn('u_rms', history[-1])
        self.assertNotIn('raw_beta_gradient', history[-1])

    def test_joint_fit_trains_both_and_decay_shrinks_the_field(self):
        fx = self.fx
        runs = {}
        for decay in (0.0, 100.0):
            flow = fx.flow(0.5 * TRUE_BETA)
            f = InitialFlow(fx.grid, 2, dtype=D)
            history, final = fit_window(flow, fx.window, DT, fx.observe, epochs=15, lr=0.1, initial=f,
                                        initial_lr=0.05, initial_decay=decay)
            self.assertIn('raw_beta_gradient', history[0])
            self.assertNotEqual(final['beta'], 0.5 * TRUE_BETA)
            runs[decay] = history[-1]['u_rms']
        self.assertLess(runs[100.0], runs[0.0])
        with self.assertRaises(ValueError):
            fit_window(fx.flow(TRUE_BETA, fit=False), fx.window, DT, fx.observe, epochs=1, lr=0.1,
                       initial=InitialFlow(fx.grid, 2, trainable=False, dtype=D))


if __name__ == '__main__':
    unittest.main()
