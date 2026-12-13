"""Viscosity nu in the Stage 2 trainer: vortex cores widen as ds2/dt = 2 nu, and nu can be learned."""

import unittest

import torch

from tests.test_train_vortex import DT, TRUE_BETA, Fixture, D
from vortex_gaussians.model import VortexFlow
from vortex_gaussians.train_vortex import fit_window, window_loss


class TestViscosity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture()

    def flow(self, nu, fit_nu, fit_beta=False):
        return VortexFlow(self.fx.grid, 'periodic', beta_init=TRUE_BETA, fit_beta=fit_beta,
                          nu_init=nu, fit_nu=fit_nu, dtype=D)

    def test_default_is_exactly_inviscid(self):
        flow = VortexFlow(self.fx.grid, 'periodic', beta_init=TRUE_BETA, dtype=D)
        self.assertEqual(flow.nu.item(), 0.0)
        self.assertFalse(flow.raw_nu.requires_grad)

    def test_cores_widen_by_two_nu_dt(self):
        nu = 0.05
        flow = self.flow(nu, fit_nu=False)
        s = self.fx.window.initial
        with torch.no_grad():
            new, _ = flow.step(s, DT)
        torch.testing.assert_close(new.s2, s.s2 + 2 * nu * DT, rtol=1e-6, atol=1e-6)

    def test_viscosity_changes_the_rollout(self):
        fx = self.fx
        with torch.no_grad():
            _, _, a = window_loss(self.flow(0.0, False), fx.window, DT, fx.observe, backward=False, keep_states=True)
            _, _, b = window_loss(self.flow(0.5, False), fx.window, DT, fx.observe, backward=False, keep_states=True)
        self.assertGreater((a[-1].x - b[-1].x).abs().max().item(), 1e-8)

    def test_nu_is_trained_and_logged(self):
        fx = self.fx
        flow = self.flow(0.05, fit_nu=True)
        before = flow.nu.item()
        history, final = fit_window(flow, fx.window, DT, fx.observe, epochs=3, lr=0.5, train_beta=False)
        self.assertTrue(all('nu' in h and 'raw_nu_gradient' in h for h in history))
        self.assertTrue(all(torch.isfinite(torch.tensor(h['raw_nu_gradient'])) for h in history))
        self.assertNotEqual(final['nu'], before)
        self.assertGreaterEqual(final['nu'], 0.0)

    def test_fixed_nu_is_not_trained(self):
        fx = self.fx
        flow = self.flow(0.05, fit_nu=False, fit_beta=True)
        history, final = fit_window(flow, fx.window, DT, fx.observe, epochs=2, lr=0.5)
        self.assertAlmostEqual(final['nu'], 0.05, places=6)
        self.assertNotIn('raw_nu_gradient', history[0])


if __name__ == '__main__':
    unittest.main()
