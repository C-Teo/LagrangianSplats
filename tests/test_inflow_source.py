"""Tests for the inflow source (vortex_gaussians/inflow_source.py): newborn inflow groups carry
the vorticity of an upward jet. Covers the geometry, the circulation, the induced flow, the
window fit, chained fits and their replay.

Run: uv run --no-sync python -m pytest tests/test_inflow_source.py
"""

import math
import unittest

import torch

from tests.test_train_vortex import DT, TRUE_BETA, Fixture, soft_render
from vortex_gaussians import Grid, VortexFlow
from vortex_gaussians.chain import fit_chain, replay_chain
from vortex_gaussians.dynamics import VortexState
from vortex_gaussians.inflow_source import InflowJet
from vortex_gaussians.train_vortex import fit_window, window_loss

D = torch.float64
UP = 1


def disc_group(centre=(12.0, 5.0, 11.0), radius=4.0, height=(3.0, 7.0), n=2000, seed=0):
    """Particles uniform in a vertical cylinder (a disc footprint)."""
    g = torch.Generator().manual_seed(seed)
    r = radius * torch.rand(n, generator=g, dtype=D).sqrt()
    phi = 2 * math.pi * torch.rand(n, generator=g, dtype=D)
    y = height[0] + (height[1] - height[0]) * torch.rand(n, generator=g, dtype=D)
    x = torch.stack([centre[0] + r * phi.cos(), y, centre[2] + r * phi.sin()], -1)
    return VortexState(x, torch.zeros_like(x), torch.full((n,), 1.0, dtype=D),
                       torch.full((n,), 1.0 / n, dtype=D), torch.full((n,), 1.0, dtype=D))


GRID = Grid((26, 24, 24), h=1.0)


class Geometry(unittest.TestCase):
    def test_centre_radius_and_height_of_a_disc(self):
        group = disc_group()
        centre, radius, height = InflowJet(GRID, dtype=D).geometry(group.x)
        self.assertTrue(torch.allclose(centre, torch.tensor([12.0, 11.0], dtype=D), atol=0.2))
        self.assertAlmostEqual(radius, 4.0, delta=0.2)
        self.assertAlmostEqual(height, 4.0, delta=0.05)

    def test_a_few_stray_particles_do_not_move_the_radius(self):
        group = disc_group()
        stray = torch.tensor([[25.0, 5.0, 23.0]] * 20, dtype=D)          # 1% far outside
        jet = InflowJet(GRID, dtype=D)
        self.assertAlmostEqual(jet.geometry(torch.cat([group.x, stray]))[1], jet.geometry(group.x)[1], delta=0.15)

    def test_profile_is_upward_and_confined_to_the_footprint(self):
        group = disc_group()
        u = InflowJet(GRID, 2.0, dtype=D).velocity(group.x).detach()
        self.assertEqual(tuple(u.shape), (*GRID.shape, 3))
        self.assertEqual(float(u[..., [0, 2]].abs().max()), 0.0)
        self.assertAlmostEqual(float(u[12, 5, 11, UP]), 2.0, delta=1e-3)  # centre: full strength
        self.assertLess(float(u[22, 5, 11, UP]), 1e-3)                    # 10 units out: none

    def test_bad_options(self):
        with self.assertRaises(ValueError):
            InflowJet(GRID, float('nan'))
        with self.assertRaises(ValueError):
            InflowJet(GRID, 1.0, width=0.0)
        with self.assertRaises(ValueError):
            InflowJet(GRID, 1.0, up_axis=3)


class Circulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.group = disc_group()
        cls.gamma = InflowJet(GRID, 1.0, dtype=D)(cls.group.x)

    def test_zero_and_linear_in_strength(self):
        x = self.group.x
        self.assertEqual(float(InflowJet(GRID, 0.0, dtype=D)(x).abs().max()), 0.0)
        self.assertTrue(torch.allclose(InflowJet(GRID, -2.5, dtype=D)(x), -2.5 * self.gamma))
        self.assertEqual(tuple(InflowJet(GRID, 1.0, dtype=D)(x[:0]).shape), (0, 3))

    def test_azimuthal_and_at_the_edge(self):
        """A jet's vorticity is a ring around the axis, concentrated at the jet's edge."""
        x, gamma = self.group.x, self.gamma
        d = x[:, [0, 2]] - torch.tensor([12.0, 11.0], dtype=D)
        r = d.norm(dim=1).clamp_min(1e-9)
        radial = torch.stack([d[:, 0] / r, torch.zeros_like(r), d[:, 1] / r], -1)
        azimuth = torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0], dtype=D).expand_as(radial), radial, dim=-1)
        total = gamma.norm(dim=1).sum()
        self.assertLess(float(gamma[:, UP].abs().sum() / total), 1e-12)
        self.assertLess(float((gamma * radial).sum(1).abs().sum() / total), 0.05)
        self.assertGreater(float((gamma * azimuth).sum(1).abs().sum() / total), 0.95)
        edge, core = gamma[r > 3.0].norm(dim=1).mean(), gamma[r < 1.5].norm(dim=1).mean()
        self.assertGreater(float(edge), 10 * float(core))

    def test_the_born_group_drives_an_upward_jet(self):
        """Solved alone, the born ring stack moves fluid up through the footprint and down
        outside it (a vortex ring's induced flow)."""
        flow = VortexFlow(GRID, 'free', dtype=D)
        flow.inflow_source = InflowJet(GRID, 1.0, dtype=D)
        v = flow.fields(flow.born(self.group))['v']
        axis = v[12, 5, 11]
        self.assertGreater(float(axis[UP]), 0.05)
        self.assertLess(float(axis[[0, 2]].abs().max()), 0.1 * float(axis[UP]))
        self.assertLess(float(v[12, 5, 19, UP]), 0.0)                    # outside the ring: down
        # Reversing the strength reverses the flow.
        flow.inflow_source = InflowJet(GRID, -1.0, dtype=D)
        self.assertTrue(torch.allclose(flow.fields(flow.born(self.group))['v'], -v))


class Born(unittest.TestCase):
    def test_born_adds_the_source_to_the_groups_own_circulation(self):
        group = disc_group()
        group = VortexState(group.x, torch.full_like(group.x, 0.01), group.s2, group.mass, group.s2_rho)
        flow = VortexFlow(GRID, 'free', dtype=D)
        self.assertIs(flow.born(group), group)                            # no source: unchanged
        self.assertFalse(flow.summary()['inflow_source'])
        jet = InflowJet(GRID, 0.5, dtype=D)
        flow.inflow_source = jet
        born = flow.born(group)
        self.assertTrue(torch.equal(born.gamma, group.gamma + jet(group.x)))
        for a, b in ((born.x, group.x), (born.s2, group.s2), (born.mass, group.mass), (born.s2_rho, group.s2_rho)):
            self.assertIs(a, b)
        self.assertTrue(flow.summary()['inflow_source'])
        self.assertIn('inflow_source.strength', dict(flow.named_parameters()))

    def test_config_round_trip(self):
        jet = InflowJet(GRID, 0.7, width=1.5, dtype=D)
        again = InflowJet.from_config(jet.config(), GRID, dtype=D)
        self.assertEqual(again.config(), {'strength': 0.7, 'width': 1.5, 'up_axis': UP})
        self.assertFalse(again.strength.requires_grad)
        self.assertEqual(InflowJet.from_config(jet.config(), GRID, strength=0.2, dtype=D).config()['strength'], 0.2)

    def test_exit_speed_inverts_the_slug_model(self):
        group = disc_group()                                              # height 4
        jet = InflowJet(GRID, 0.5, dtype=D)
        u = jet.exit_speed(group.x, frame_dt=2.0)
        _, _, height = jet.geometry(group.x)
        self.assertAlmostEqual(u * u * 2.0 / (2 * height), 0.5, places=12)
        self.assertLess(InflowJet(GRID, -0.5, dtype=D).exit_speed(group.x, 2.0), 0.0)


def jet_fixture(strength, frames=4, birth=1):
    """Fixture whose targets are rendered with an inflow jet of the given strength."""
    fx = Fixture(frames=frames, inflow_birth=birth)
    truth = fx.flow(TRUE_BETA, fit=False)
    truth.inflow_source = InflowJet(fx.grid, strength, trainable=False, dtype=D)
    with torch.no_grad():
        _, _, states = window_loss(truth, fx.window, DT, fx._blank_observer(), backward=False, keep_states=True)
        for t, s in zip(fx.window.observed_frames, states):
            for cam in fx.cameras[t]:
                cam.original_image = soft_render(cam, fx.window.appearance.view(s.x))
    return fx


class WindowFit(unittest.TestCase):
    TRUE_STRENGTH = 2.0

    @classmethod
    def setUpClass(cls):
        cls.fx = jet_fixture(cls.TRUE_STRENGTH)

    def flow(self, strength, trainable=True):
        flow = self.fx.flow(TRUE_BETA, fit=False)
        flow.inflow_source = InflowJet(self.fx.grid, strength, trainable=trainable, dtype=D)
        return flow

    def loss(self, strength):
        with torch.no_grad():
            return window_loss(self.flow(strength), self.fx.window, DT, self.fx.observe, backward=False)[0]

    def test_the_jet_is_visible_and_the_truth_fits_exactly(self):
        self.assertLess(self.loss(self.TRUE_STRENGTH), 1e-12)
        self.assertGreater(self.loss(0.0), 1e-4)

    def test_gradient_matches_finite_differences(self):
        flow = self.flow(1.0)
        window_loss(flow, self.fx.window, DT, self.fx.observe, backward=True)
        grad = float(flow.inflow_source.strength.grad)
        eps = 1e-4
        fd = (self.loss(1.0 + eps) - self.loss(1.0 - eps)) / (2 * eps)
        self.assertLess(grad, 0.0)                                        # more jet is better here
        self.assertAlmostEqual(grad / fd, 1.0, delta=0.05)

    def test_fit_moves_the_strength_towards_the_truth(self):
        flow = self.flow(0.0)
        history, final = fit_window(flow, self.fx.window, DT, self.fx.observe, epochs=15, lr=0.1,
                                    train_beta=False, inflow_lr=0.2)
        self.assertEqual(history[0]['inflow_strength'], 0.0)
        self.assertGreater(final['inflow_strength'], 0.5 * self.TRUE_STRENGTH)
        self.assertLess(final['loss'], 0.3 * history[0]['loss'])
        self.assertEqual(final['inflow_strength'], float(flow.inflow_source.strength))
        self.assertEqual(flow.beta.item(), TRUE_BETA)                     # beta was not trained

    def test_what_trains(self):
        fx = self.fx
        with self.assertRaises(ValueError):                               # fixed jet, fixed beta
            fit_window(self.flow(1.0, trainable=False), fx.window, DT, fx.observe, epochs=1, lr=0.1,
                       train_beta=False)
        with self.assertRaises(ValueError):
            fit_window(self.flow(1.0), fx.window, DT, fx.observe, epochs=1, lr=0.1, train_beta=False,
                       inflow_lr=0.0)
        # A window without inflow leaves the jet alone (and trains beta as usual).
        no_inflow = type(fx.window)(fx.window.start, 1, fx.window.initial, {},
                                    fx.window.appearance.head(fx.window.initial.n))
        flow = self.fx.flow(TRUE_BETA)
        flow.inflow_source = InflowJet(fx.grid, 1.0, dtype=D)
        history, final = fit_window(flow, no_inflow, DT, fx.observe, epochs=2, lr=0.1)
        self.assertNotIn('inflow_strength', history[0])
        self.assertEqual(float(flow.inflow_source.strength), 1.0)
        self.assertIsNone(flow.inflow_source.strength.grad)


class InAChain(unittest.TestCase):
    """The jet strength carries between windows like beta; replay_chain uses each window's value."""

    @classmethod
    def setUpClass(cls):
        cls.fx = jet_fixture(1.5, frames=5, birth=3)

    def test_strength_per_window_and_exact_replay(self):
        fx = self.fx
        flow = fx.flow(TRUE_BETA)
        flow.inflow_source = InflowJet(fx.grid, 0.0, dtype=D)
        out = fit_chain(flow, fx.window, DT, fx.observe, window_frames=2, epochs=4, lr=0.1, correction='none',
                        inflow_lr=0.2)
        self.assertIsNone(out['error'])
        strengths = [w['inflow_strength'] for w in out['windows']]
        self.assertEqual(strengths[0], 0.0)                               # window 0->2: no births
        self.assertGreater(strengths[1], 0.0)                             # window 2->4: birth at 3
        self.assertEqual(strengths[2], strengths[1])                      # window 4->5: no births
        self.assertTrue(any('inflow_strength' in h for h in out['windows'][1]['history']))

        windows = [{k: w[k] for k in ('start', 'frames', 'beta', 'inflow_strength')} for w in out['windows']]
        replay_flow = fx.flow(TRUE_BETA)
        replay_flow.inflow_source = InflowJet(fx.grid, 99.0, trainable=False, dtype=D)  # overwritten per window
        rep = replay_chain(replay_flow, fx.window, DT, fx.observe, windows)
        for t in out['states']:
            self.assertTrue(torch.equal(rep['states'][t].x, out['states'][t].x), t)
            self.assertTrue(torch.equal(rep['states'][t].gamma, out['states'][t].gamma), t)

        # A replay must match the fit's setup: a jet with no saved strength, or the reverse, fails.
        with self.assertRaises(ValueError):
            replay_chain(fx.flow(TRUE_BETA), fx.window, DT, fx.observe, windows)
        bare = [{k: w[k] for k in ('start', 'frames', 'beta')} for w in out['windows']]
        with self.assertRaises(ValueError):
            replay_chain(replay_flow, fx.window, DT, fx.observe, bare)


if __name__ == '__main__':
    unittest.main()
