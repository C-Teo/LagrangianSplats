"""Tests for whole-sequence fits by chaining windows (vortex_gaussians/chain.py).

Uses the CPU fixture of tests/test_train_vortex.py (buoyant blob, one inflow group, soft-splat
renderer, targets rendered at the true beta).

Run: uv run --no-sync python -m pytest tests/test_chain.py
"""

import unittest

import torch

from tests.test_train_vortex import DT, TRUE_BETA, Fixture, soft_render
from vortex_gaussians.chain import CarriedCirculation, continue_window, fit_chain, replay_chain
from vortex_gaussians.initial_flow import InitialFlow
from vortex_gaussians.train_vortex import window_loss, with_initial_circulation

D = torch.float64


def rollout(flow, window, observe, **kw):
    with torch.no_grad():
        return window_loss(flow, window, DT, observe, backward=False, keep_states=True, **kw)


class ContinueWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture(frames=4, inflow_birth=3)

    def test_selects_later_inflow_and_appearance(self):
        fx = self.fx
        w = continue_window(fx.window, fx.window.initial, 0, 2)
        self.assertEqual((w.start, w.frames, list(w.inflow)), (0, 2, []))
        self.assertEqual(w.appearance.n, fx.window.initial.n)
        _, _, states = rollout(fx.flow(TRUE_BETA, fit=False), w, fx.observe)
        w2 = continue_window(fx.window, states[-1], 2, 2)
        self.assertEqual((w2.start, w2.frames, list(w2.inflow)), (2, 2, [3]))
        self.assertEqual(w2.appearance.n, fx.window.appearance.n)

    def test_last_window_is_shortened(self):
        fx = self.fx
        w = continue_window(fx.window, fx.window.initial, 0, 10)
        self.assertEqual(w.frames, 4)

    def test_rejects_wrong_particle_count_and_start(self):
        fx = self.fx
        with self.assertRaises(ValueError):          # the inflow group born at 3 is not alive at frame 0
            continue_window(fx.window, fx.window.initial.append(fx.window.inflow[3]), 0, 2)
        with self.assertRaises(ValueError):
            continue_window(fx.window, fx.window.initial, 4, 2)


class ChainMatchesOneWindow(unittest.TestCase):
    """With nothing trained, chaining must reproduce the single-window rollout exactly."""

    def check(self, fx, window_frames, **kw):
        flow = fx.flow(TRUE_BETA, fit=False)
        gamma = 0.05 * torch.randn(fx.window.initial.x.shape, generator=torch.Generator().manual_seed(1), dtype=D)
        full = with_initial_circulation(fx.window, gamma)
        _, records, states = rollout(flow, full, fx.observe, **kw)
        out = fit_chain(flow, full, DT, fx.observe, window_frames=window_frames, epochs=0, lr=0.1,
                        correction='none', train_beta=False, **kw)
        self.assertIsNone(out['error'])
        self.assertEqual(sorted(out['states']), list(full.observed_frames))
        for t, s in zip(full.observed_frames, states):
            self.assertEqual(out['states'][t].n, s.n)
            self.assertTrue(torch.allclose(out['states'][t].x, s.x, atol=1e-12, rtol=0), t)
            self.assertTrue(torch.allclose(out['states'][t].gamma, s.gamma, atol=1e-12, rtol=0), t)
        self.assertAlmostEqual(sum(r['image_l1'] for r in out['records']),
                               sum(r['image_l1'] for r in records), places=10)
        return out

    def test_inflow_inside_a_later_window(self):
        out = self.check(Fixture(frames=4, inflow_birth=3), 2)
        self.assertEqual([(w['start'], w['frames']) for w in out['windows']], [(0, 2), (2, 2)])

    def test_inflow_at_a_window_boundary_and_short_last_window(self):
        out = self.check(Fixture(frames=5, inflow_birth=2), 2, max_cfl=0.5, substeps=2)
        self.assertEqual([(w['start'], w['frames']) for w in out['windows']], [(0, 2), (2, 2), (4, 1)])


class CarriedCirculationTest(unittest.TestCase):
    def test_zero_correction_returns_the_carried_state_and_trains_u(self):
        fx = Fixture(frames=2, inflow_birth=None)
        x = fx.window.initial.x
        carried = torch.randn(x.shape, generator=torch.Generator().manual_seed(2), dtype=D)
        module = CarriedCirculation(carried, InitialFlow(fx.grid, 2, dtype=D))
        self.assertTrue(torch.equal(module(x), carried))
        self.assertEqual(float(module.penalty().detach()), 0.0)
        with torch.no_grad():
            module.u.normal_(0, 0.1)
        module(x).square().sum().backward()
        self.assertGreater(float(module.u.grad.norm()), 0)
        self.assertIsNone(module.carried.grad)
        with self.assertRaises(ValueError):
            module(x[:5])


class FitChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture(frames=4, inflow_birth=3)

    def test_recovers_beta_across_windows_and_carries_it(self):
        fx = self.fx
        flow = fx.flow(2 * TRUE_BETA)
        out = fit_chain(flow, fx.window, DT, fx.observe, window_frames=2, epochs=40, lr=0.5, correction='none')
        self.assertIsNone(out['error'])
        w0, w1 = out['windows']
        self.assertEqual(w1['beta_before'], w0['beta'])            # beta continues from window 0
        self.assertLess(abs(w1['beta'] - TRUE_BETA) / TRUE_BETA, 0.10, (w0['beta'], w1['beta']))

    def test_learned_correction_in_later_windows(self):
        fx = self.fx
        flow = fx.flow(TRUE_BETA, fit=False)
        made = []

        def make():
            made.append(InitialFlow(fx.grid, 2, dtype=D))
            return made[-1]

        out = fit_chain(flow, fx.window, DT, fx.observe, window_frames=2, epochs=3, lr=0.1, correction='learn',
                        make_correction=make, train_beta=False, initial_lr=0.01, initial_decay=1.0)
        self.assertIsNone(out['error'])
        self.assertEqual(len(made), 1)                             # window 0 has no initial flow to learn
        self.assertNotIn('initial', out['windows'][0])
        self.assertIsInstance(out['windows'][1]['initial'], CarriedCirculation)
        self.assertEqual(len(out['windows'][1]['history']), 3)
        self.assertAlmostEqual(flow.beta.item(), TRUE_BETA, places=12)

    def test_first_window_initial_flow_is_used(self):
        fx = self.fx
        flow = fx.flow(TRUE_BETA, fit=False)
        first = InitialFlow(fx.grid, 2, dtype=D)
        with torch.no_grad():
            first.u.normal_(0, 0.2, generator=torch.Generator().manual_seed(3))
        out = fit_chain(flow, fx.window, DT, fx.observe, window_frames=2, epochs=0, lr=0.1, first_initial=first,
                        correction='none', train_beta=False)
        self.assertTrue(torch.allclose(out['initial'].gamma, first(fx.window.initial.x).detach()))

    def test_divergence_stops_the_chain(self):
        fx = self.fx
        flow = fx.flow(TRUE_BETA, fit=False)
        out = fit_chain(flow, fx.window, DT, fx.observe, window_frames=2, epochs=0, lr=0.1, correction='none',
                        train_beta=False, max_cfl=1e-6, max_substeps=1, substeps=1)
        self.assertIsNotNone(out['error'])
        self.assertEqual(out['windows'], [])

    def test_validation(self):
        fx = self.fx
        flow = fx.flow(TRUE_BETA, fit=False)
        for kw in ({'window_frames': 0}, {'window_frames': 2, 'correction': 'other'},
                   {'window_frames': 2, 'correction': 'learn'}):
            with self.assertRaises(ValueError, msg=kw):
                fit_chain(flow, fx.window, DT, fx.observe, epochs=0, lr=0.1, **kw)


class ChainOutputs(unittest.TestCase):
    """run_chain_outputs (the --chain branch of train_vortex.main) on the CPU fixture."""

    def test_writes_fit_json_grids_and_flows(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        from vortex_gaussians.train_vortex import run_chain_outputs

        fx = Fixture(frames=4, inflow_birth=3)
        flow = fx.flow(2 * TRUE_BETA)
        first = InitialFlow(fx.grid, 2, dtype=D)
        saved = []
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(chain=2, chain_correction='learn', initial_factor=2, epochs=2, lr=0.1,
                                   fix_beta=False, initial_lr=0.01, initial_decay=1.0, beta_prior=None,
                                   beta_prior_weight=0.01, beta_range=(0.0, 1.0), start=0, split='train',
                                   max_cameras=None, beta=2 * TRUE_BETA, out=Path(tmp))
            setup = SimpleNamespace(grid=fx.grid, dt=DT, device=None, origin=0.0, cameras=fx.cameras,
                                    render=soft_render,
                                    to_world=lambda c: c, load_cameras=lambda frames, split, limit=None: fx.cameras)
            run_chain_outputs(args, setup, flow, fx.window, fx.observe, first, {}, {'baseline': 'x', 'start': 0},
                              lambda image, path: saved.append(path.name))
            report = json.loads((Path(tmp) / 'fit.json').read_text())
            grids = torch.load(Path(tmp) / 'velocity_grids.pt', weights_only=True)
            files = sorted(p.name for p in Path(tmp).iterdir())
        self.assertIsNone(report['chain_error'])
        self.assertEqual([(w['start'], w['frames']) for w in report['windows']], [(0, 2), (2, 2)])
        self.assertEqual(sorted(grids['velocity']), [1, 2, 3, 4])
        self.assertEqual(grids['fit_frames'], 4)
        self.assertEqual(sorted(report['images']['test']), ['1', '2', '3', '4'])
        self.assertIn('initial_flow.pt', files)
        self.assertIn('correction_002.pt', files)
        self.assertEqual(report['final']['beta'], report['windows'][-1]['beta'])
        self.assertIn('rendered_004.png', saved)


class ReplayChain(unittest.TestCase):
    """replay_chain rebuilds a fitted chain's rollout from its saved flows and per-window beta."""

    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture(frames=5, inflow_birth=3)

    def fitted(self, correction):
        fx = self.fx
        flow = fx.flow(2 * TRUE_BETA)
        first = InitialFlow(fx.grid, 2, dtype=D)
        out = fit_chain(flow, fx.window, DT, fx.observe, window_frames=2, epochs=3, lr=0.2, first_initial=first,
                        correction=correction, make_correction=lambda: InitialFlow(fx.grid, 2, dtype=D),
                        initial_lr=0.05, initial_decay=1.0)
        self.assertIsNone(out['error'])
        return out

    def saved_flow(self, module):
        """What run_chain_outputs saves and plan3_image_eval reloads: u and factor only."""
        flow = InitialFlow(self.fx.grid, module.factor, dtype=D, trainable=False)
        with torch.no_grad():
            flow.u.copy_(module.u.detach())
        return flow

    def check(self, correction):
        fx = self.fx
        out = self.fitted(correction)
        windows = [{'start': w['start'], 'frames': w['frames'], 'beta': w['beta']} for w in out['windows']]
        self.assertEqual([(w['start'], w['frames']) for w in windows], [(0, 2), (2, 2), (4, 1)])
        first = self.saved_flow(out['windows'][0]['initial'])
        corrections = {w['start']: self.saved_flow(w['initial']) for w in out['windows'][1:] if 'initial' in w}
        self.assertEqual(sorted(corrections), [2, 4] if correction == 'learn' else [])
        flow = fx.flow(123 * TRUE_BETA)               # beta is reset per window from `windows`
        rep = replay_chain(flow, fx.window, DT, fx.observe, windows, first_initial=first, corrections=corrections)
        self.assertEqual(sorted(rep['states']), sorted(out['states']))
        for t in out['states']:
            self.assertTrue(torch.equal(rep['states'][t].x, out['states'][t].x), t)
            self.assertTrue(torch.equal(rep['states'][t].gamma, out['states'][t].gamma), t)
        self.assertTrue(torch.equal(rep['initial'].gamma, out['initial'].gamma))
        self.assertAlmostEqual(flow.beta.item(), windows[-1]['beta'], places=12)
        return out, rep, windows, first, corrections

    def test_reproduces_learned_corrections(self):
        out, rep, windows, first, corrections = self.check('learn')
        # Without the corrections the replay differs: they matter.
        bare = replay_chain(self.fx.flow(TRUE_BETA), self.fx.window, DT, self.fx.observe, windows, first_initial=first)
        self.assertFalse(torch.equal(bare['states'][4].x, out['states'][4].x))

    def test_reproduces_without_corrections(self):
        self.check('none')

    def test_rejects_gaps_and_overruns(self):
        fx = self.fx
        flow = fx.flow(TRUE_BETA, fit=False)
        with self.assertRaises(ValueError):
            replay_chain(flow, fx.window, DT, fx.observe, [{'start': 0, 'frames': 2, 'beta': 0.0},
                                                           {'start': 3, 'frames': 2, 'beta': 0.0}])
        with self.assertRaises(ValueError):
            replay_chain(flow, fx.window, DT, fx.observe, [{'start': 0, 'frames': 9, 'beta': 0.0}])


if __name__ == '__main__':
    unittest.main()
