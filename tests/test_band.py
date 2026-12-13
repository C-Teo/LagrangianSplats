"""Tests for invisible vortex particles (vortex_gaussians/band.py).

Uses the CPU fixture of tests/test_train_vortex.py (blob, one inflow group, soft-splat renderer).

Run: uv run --no-sync python -m pytest tests/test_band.py
"""

import unittest

import torch

from tests.test_train_vortex import DT, TRUE_BETA, Fixture, soft_render
from vortex_gaussians.appearance_drift import AppearanceDrift
from vortex_gaussians.band import (HIDDEN_OPACITY_LOGIT, BandCirculation, add_band, band_particles,
                                   covered_nodes, hide_from_drift)
from vortex_gaussians.chain import fit_chain, replay_chain
from vortex_gaussians.initial_flow import InitialFlow
from vortex_gaussians.train_vortex import image_observer, window_loss

D = torch.float64
OMEGA = 0.3


def rotating_flow(grid, trainable=True):
    """An InitialFlow holding solid-body rotation about the y axis: vorticity (0, 2 OMEGA, 0) everywhere."""
    p = grid.points(dtype=D)
    c = p.reshape(-1, 3).mean(0)
    u = torch.zeros_like(p)
    u[..., 0] = OMEGA * (p[..., 2] - c[2])
    u[..., 2] = -OMEGA * (p[..., 0] - c[0])
    return InitialFlow(grid, 1, init=u, trainable=trainable, dtype=D)


class BandPlacement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture()

    def test_band_lies_outside_the_cover_and_owns_its_nodes(self):
        fx = self.fx
        x, grid = fx.window.initial.x, fx.grid
        cover = covered_nodes(x, grid)
        for width, block in ((1, 1), (1, 3), (2, 2)):
            pos, vol = band_particles(x, grid, width=width, block=block)
            near = torch.nn.functional.max_pool3d(cover.double()[None, None], 2 * width + 1, stride=1,
                                                  padding=width)[0, 0] > 0
            band_nodes = int((near & ~cover).sum())
            self.assertAlmostEqual(float(vol.sum()), band_nodes * grid.cell_volume)
            self.assertTrue((vol > 0).all())
            self.assertTrue(grid.inside(pos).all())
            if block == 1:                       # one particle per band node, on the node itself
                self.assertEqual(len(pos), band_nodes)
                idx = torch.round(pos / grid.h).long()
                self.assertFalse(cover[idx[:, 0], idx[:, 1], idx[:, 2]].any())
        few, _ = band_particles(x, grid, width=1, block=3)
        many, _ = band_particles(x, grid, width=1, block=1)
        self.assertLess(len(few), len(many))

    def test_rejects_bad_sizes(self):
        with self.assertRaises(ValueError):
            band_particles(self.fx.window.initial.x, self.fx.grid, width=0)


class AddBand(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture()
        cls.pos, cls.vol = band_particles(cls.fx.window.initial.x, cls.fx.grid, width=1, block=3)
        cls.full, cls.span = add_band(cls.fx.window, cls.pos, 1.5)

    def test_layout(self):
        w, full, (a, b) = self.fx.window, self.full, self.span
        self.assertEqual((a, b), (w.initial.n, w.initial.n + len(self.pos)))
        self.assertEqual(full.initial.n, b)
        self.assertEqual(full.appearance.n, w.appearance.n + len(self.pos))
        torch.testing.assert_close(full.initial.x[a:b], self.pos)
        self.assertTrue((full.initial.gamma[a:b] == 0).all())
        self.assertTrue((full.initial.mass[a:b] == 0).all())
        self.assertTrue((full.appearance.opacity[a:b] == HIDDEN_OPACITY_LOGIT).all())
        for k in ('features_dc', 'opacity', 'scaling', 'rotation'):   # smoke and inflow rows unchanged
            torch.testing.assert_close(getattr(full.appearance, k)[:a], getattr(w.appearance, k)[:a])
            torch.testing.assert_close(getattr(full.appearance, k)[b:], getattr(w.appearance, k)[a:])

    def test_no_density_and_invisible(self):
        fx, full, (a, _) = self.fx, self.full, self.span
        flow = fx.flow(TRUE_BETA, fit=False)
        torch.testing.assert_close(flow.density_grid(full.initial), flow.density_grid(fx.window.initial))
        cam = fx.cameras[1][0]
        with_band = soft_render(cam, full.appearance.view(full.initial.x))
        without = soft_render(cam, fx.window.appearance.view(fx.window.initial.x))
        self.assertLess(float((with_band - without).abs().max()), 1e-9)


class Circulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture()
        cls.pos, cls.vol = band_particles(cls.fx.window.initial.x, cls.fx.grid, width=1, block=3)
        cls.full, cls.span = add_band(cls.fx.window, cls.pos, 1.5)

    def test_band_gets_vorticity_times_volume_and_others_are_unchanged(self):
        a, b = self.span
        inner = rotating_flow(self.fx.grid)
        module = BandCirculation(inner, self.span, self.vol)
        x = self.full.initial.x
        gamma = module(x)
        expected = torch.zeros_like(self.pos)
        expected[:, 1] = 2 * OMEGA * self.vol
        torch.testing.assert_close(gamma[a:b], expected)
        torch.testing.assert_close(gamma[:a], inner(self.fx.window.initial.x))

    def test_band_sum_matches_the_band_vorticity(self):
        """Uniform vorticity: band circulation totals omega x the band's volume, whatever the blocks."""
        inner = rotating_flow(self.fx.grid)
        for block in (1, 2, 3):
            pos, vol = band_particles(self.fx.window.initial.x, self.fx.grid, width=1, block=block)
            full, span = add_band(self.fx.window, pos, 1.5)
            g = BandCirculation(inner, span, vol)(full.initial.x)[span[0]:span[1]]
            self.assertAlmostEqual(float(g[:, 1].sum().detach()), 2 * OMEGA * float(vol.sum()), places=9)

    def test_gradient_reaches_the_flow_through_band_particles(self):
        a, b = self.span
        inner = rotating_flow(self.fx.grid)
        module = BandCirculation(inner, self.span, self.vol)
        module(self.full.initial.x)[a:b].square().sum().backward()
        self.assertGreater(float(inner.u.grad.abs().sum()), 0)
        self.assertIs(module.u, inner.u)
        torch.testing.assert_close(module.penalty(), inner.penalty())

    def test_rejects_mismatched_volume(self):
        with self.assertRaises(ValueError):
            BandCirculation(rotating_flow(self.fx.grid), (0, 3), torch.ones(2, dtype=D))


class Drift(unittest.TestCase):
    def test_band_rows_never_drift_and_leave_the_penalty_alone(self):
        fx = Fixture()
        pos, _ = band_particles(fx.window.initial.x, fx.grid, width=1, block=3)
        full, span = add_band(fx.window, pos, 1.5)
        plain, banded = AppearanceDrift.for_window(fx.window), AppearanceDrift.for_window(full)
        hide_from_drift(banded, span)
        a, b = span
        p1, p2 = plain.add_segment(0, 3), banded.add_segment(0, 3)
        g = torch.Generator().manual_seed(2)
        with torch.no_grad():
            p1.copy_(0.1 * torch.randn(p1.shape, generator=g, dtype=p1.dtype))
            p2[:a], p2[b:] = p1[:a], p1[a:]
            p2[a:b] = 5.0                         # must have no effect
        torch.testing.assert_close(banded.penalty(), plain.penalty())
        at2 = banded.at(2)
        torch.testing.assert_close(at2.opacity[a:b], full.appearance.opacity[a:b])
        torch.testing.assert_close(at2.scaling[a:b], full.appearance.scaling[a:b])
        torch.testing.assert_close(at2.opacity[:a], plain.at(2).opacity[:a])


class ChainWithBand(unittest.TestCase):
    def test_fit_then_replay_reproduces_the_states(self):
        fx = Fixture(frames=4, inflow_birth=3)
        pos, vol = band_particles(fx.window.initial.x, fx.grid, width=1, block=3)
        full, span = add_band(fx.window, pos, 1.5)
        observe = image_observer(fx.cameras | {4: fx.cameras[3]}, full.appearance, soft_render, lambda c: c)
        first = BandCirculation(InitialFlow(fx.grid, 2, dtype=D), span, vol)
        make = lambda: BandCirculation(InitialFlow(fx.grid, 2, dtype=D), span, vol)
        flow = fx.flow(TRUE_BETA * 0.5)
        out = fit_chain(flow, full, DT, observe, window_frames=2, epochs=2, lr=0.05, first_initial=first,
                        make_correction=make, initial_lr=0.05)
        self.assertIsNone(out['error'])
        self.assertEqual(out['states'][4].n, full.appearance.n)
        a, b = span
        self.assertGreater(float(out['initial'].gamma[a:b].abs().sum()), 0)   # band carries circulation
        corrections = {w['start']: w['initial'].correction for w in out['windows'][1:]}
        for m in [first, *corrections.values()]:
            m.inner.u.requires_grad_(False)
        replay = replay_chain(fx.flow(0.0, fit=False), full, DT, observe, out['windows'], first_initial=first,
                              corrections=corrections)
        for t, s in out['states'].items():
            torch.testing.assert_close(replay['states'][t].x, s.x)
            torch.testing.assert_close(replay['states'][t].gamma, s.gamma)


if __name__ == '__main__':
    unittest.main()
