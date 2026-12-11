"""Tests for the time-varying appearance (vortex_gaussians/appearance_drift.py): piecewise-linear
drift of each Gaussian's opacity and scale, one trainable segment per window.

Uses the CPU fixture of tests/test_train_vortex.py (buoyant blob, one inflow group, soft-splat
renderer whose image depends on opacity).

Run: uv run --no-sync python -m pytest tests/test_appearance_drift.py
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from tests.test_train_vortex import DT, TRUE_BETA, Fixture, soft_render
from vortex_gaussians.appearance_drift import COMPONENTS, AppearanceDrift, birth_frames
from vortex_gaussians.chain import fit_chain, replay_chain
from vortex_gaussians.train_vortex import (agreement_mask, appearance_at, fit_window, image_observer,
                                           image_scores, run_chain_outputs, window_loss)

D = torch.float64
FADE = -0.4             # true opacity-logit rate per frame in the drift fixtures


def drift_fixture(frames=3, birth=2, rate=FADE, segments=None):
    """Fixture whose targets are rendered at the true beta with every Gaussian's opacity logit
    drifting at `rate` per frame (from its birth), over `segments` (default: one, the window)."""
    fx = Fixture(frames=frames, inflow_birth=birth)
    truth = AppearanceDrift.for_window(fx.window)
    for a, e in segments or [(0, frames)]:
        r = truth.add_segment(a, e)
        with torch.no_grad():
            r[:, 0] = rate
    flow = fx.flow(TRUE_BETA, fit=False)
    with torch.no_grad():
        _, _, states = window_loss(flow, fx.window, DT, fx._blank_observer(), backward=False, keep_states=True)
        for t, s in zip(fx.window.observed_frames, states):
            for cam in fx.cameras[t]:
                cam.original_image = soft_render(cam, truth.at(t).view(s.x))
    fx.truth = truth
    return fx


def observer(fx, appearance, agreement=None, cameras=None):
    return image_observer(cameras or fx.cameras, appearance, soft_render, lambda c: c, agreement=agreement)


def one_view_fade_fixture():
    """drift_fixture, except that the second camera sees no fade: its targets are rendered with
    the fixed appearance. The fade is then something only one view asks for."""
    fx = drift_fixture()
    flow = fx.flow(TRUE_BETA, fit=False)
    with torch.no_grad():
        _, _, states = window_loss(flow, fx.window, DT, fx._blank_observer(), backward=False, keep_states=True)
        for t, s in zip(fx.window.observed_frames, states):
            cam = fx.cameras[t][1]
            cam.original_image = soft_render(cam, fx.window.appearance.view(s.x))
    return fx


class Offsets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture(frames=4, inflow_birth=2)      # 120 initial Gaussians, 30 born at frame 2

    def drift(self):
        return AppearanceDrift.for_window(self.fx.window)

    def test_birth_frames_follow_the_state_order(self):
        b = birth_frames(self.fx.window)
        self.assertEqual(b.shape, (150,))
        self.assertTrue(torch.equal(b[:120], torch.zeros(120, dtype=D)))
        self.assertTrue(torch.equal(b[120:], torch.full((30,), 2.0, dtype=D)))

    def test_zero_without_segments_and_at_the_segment_start(self):
        drift = self.drift()
        self.assertEqual(float(drift.offsets(3).abs().max()), 0.0)
        r = drift.add_segment(0, 4)
        with torch.no_grad():
            r.fill_(1.0)
        self.assertEqual(float(drift.offsets(0).abs().max()), 0.0)
        self.assertEqual(tuple(drift.offsets(1).shape), (150, COMPONENTS))

    def test_linear_in_time_from_each_birth(self):
        drift = self.drift()
        r = drift.add_segment(0, 4)
        with torch.no_grad():
            r.copy_(torch.arange(150 * COMPONENTS, dtype=D).reshape(150, COMPONENTS) / 100)
        for t in (1, 2, 3, 4):
            d = drift.offsets(t)
            self.assertTrue(torch.allclose(d[:120], r[:120] * t))
            self.assertTrue(torch.allclose(d[120:], r[120:] * max(t - 2, 0)))
        self.assertEqual(float(drift.offsets(1)[120:].detach().abs().max()), 0.0)   # not born yet

    def test_held_after_the_end_and_segments_add_up(self):
        drift = self.drift()
        r1 = drift.add_segment(0, 2)
        r2 = drift.add_segment(2, 4)
        with torch.no_grad():
            r1.fill_(1.0)
            r2.fill_(-3.0)
        d3, d9 = drift.offsets(3), drift.offsets(9)
        self.assertTrue(torch.allclose(d3[:120], torch.full((120, COMPONENTS), 2.0 - 3.0, dtype=D)))
        self.assertTrue(torch.allclose(d3[120:], torch.full((30, COMPONENTS), -3.0, dtype=D)))    # born at 2
        self.assertTrue(torch.allclose(d9[:120], torch.full((120, COMPONENTS), 2.0 - 6.0, dtype=D)))
        self.assertTrue(torch.allclose(d9[120:], torch.full((30, COMPONENTS), -6.0, dtype=D)))

    def test_at_changes_only_opacity_and_scale(self):
        drift = self.drift()
        r = drift.add_segment(0, 4)
        with torch.no_grad():
            r[:, 0] = 0.5
            r[:, 1:] = torch.tensor([0.1, 0.2, 0.3], dtype=D)
        base, app = self.fx.window.appearance, drift.at(2)
        self.assertTrue(torch.allclose(app.opacity[:120], base.opacity[:120] + 1.0))
        self.assertTrue(torch.allclose(app.scaling[:120], base.scaling[:120] + torch.tensor([0.2, 0.4, 0.6], dtype=D)))
        self.assertTrue(torch.equal(app.opacity[120:], base.opacity[120:]))           # born at 2: no drift yet
        for k in ('features_dc', 'features_rest', 'rotation'):
            self.assertTrue(torch.equal(getattr(app, k), getattr(base, k)), k)
        self.assertEqual(app.sh_degree, base.sh_degree)
        self.assertIs(appearance_at(base, 3), base)                                  # fixed appearance as is
        with self.assertRaises(TypeError):
            drift.view(self.fx.window.initial.x)

    def test_segments_validate_and_freeze_earlier_ones(self):
        drift = self.drift()
        with self.assertRaises(ValueError):
            drift.add_segment(2, 2)
        r1 = drift.add_segment(0, 2)
        with self.assertRaises(ValueError):
            drift.add_segment(1, 3)                                                  # overlaps
        r2 = drift.add_segment(3, 4)                                                 # a gap is allowed
        self.assertFalse(r1.requires_grad)
        self.assertEqual(drift.trainable(), [r2])
        with self.assertRaises(ValueError):
            AppearanceDrift(self.fx.window.appearance, torch.zeros(3))
        with self.assertRaises(ValueError):
            AppearanceDrift(self.fx.window.appearance, torch.full((150,), float('nan')))

    def test_penalty_counts_only_the_gaussians_alive_in_the_segment(self):
        drift = self.drift()
        self.assertEqual(float(drift.penalty()), 0.0)
        r = drift.add_segment(0, 2)                                                  # group born at 2: not alive
        with torch.no_grad():
            r[:120] = 1.0
            r[120:] = 100.0
        self.assertAlmostEqual(float(drift.penalty()), 1.0, places=12)
        summary = drift.summary()
        self.assertEqual(summary[0]['gaussians'], 120)
        self.assertAlmostEqual(summary[0]['opacity_rate_rms'], 1.0, places=12)
        self.assertAlmostEqual(summary[0]['scale_rate_rms'], 1.0, places=12)

    def test_state_round_trip(self):
        drift = self.drift()
        for a, e, v in ((0, 2, 0.3), (2, 4, -0.2)):
            r = drift.add_segment(a, e)
            with torch.no_grad():
                r.normal_(generator=torch.Generator().manual_seed(e)).mul_(v)
        state = drift.state()
        back = AppearanceDrift.from_state(state, self.fx.window.appearance)
        self.assertEqual(back.segments, [(0, 2), (2, 4)])
        self.assertEqual(back.trainable(), [])
        for t in (1, 3, 5):
            self.assertTrue(torch.equal(back.offsets(t), drift.offsets(t)), t)
        bad = dict(state, rates=[state['rates'][0][:10], state['rates'][1]])
        with self.assertRaises(ValueError):
            AppearanceDrift.from_state(bad, self.fx.window.appearance)


class WindowFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = drift_fixture()

    def loss(self, appearance, backward=False):
        flow = self.fx.flow(TRUE_BETA, fit=False)
        with torch.set_grad_enabled(backward):
            return window_loss(flow, self.fx.window, DT, observer(self.fx, appearance), backward=backward)[0]

    def test_the_fade_is_visible_and_the_truth_fits_exactly(self):
        self.assertLess(self.loss(self.fx.truth), 1e-12)
        self.assertGreater(self.loss(self.fx.window.appearance), 1e-4)

    def test_a_zero_drift_renders_like_the_fixed_appearance(self):
        drift = AppearanceDrift.for_window(self.fx.window)
        drift.add_segment(0, 3)
        self.assertEqual(self.loss(drift), self.loss(self.fx.window.appearance))

    def test_gradient_matches_finite_differences(self):
        drift = AppearanceDrift.for_window(self.fx.window)
        r = drift.add_segment(0, 3)
        self.loss(drift, backward=True)
        direction = torch.randn(r.shape, generator=torch.Generator().manual_seed(1), dtype=D)
        autograd = float((r.grad * direction).sum())
        eps = 1e-5
        with torch.no_grad():
            r.add_(eps * direction)
            high = self.loss(drift)
            r.sub_(2 * eps * direction)
            low = self.loss(drift)
            r.add_(eps * direction)
        self.assertAlmostEqual(autograd / ((high - low) / (2 * eps)), 1.0, delta=1e-4)
        self.assertEqual(float(r.grad[120:, 1:].abs().max()), 0.0)   # soft_render ignores scale

    def test_fit_recovers_the_fade_without_moving_beta(self):
        fx = self.fx
        drift = AppearanceDrift.for_window(fx.window)
        drift.add_segment(0, 3)
        flow = fx.flow(TRUE_BETA)
        history, final = fit_window(flow, fx.window, DT, observer(fx, drift), epochs=40, lr=0.1, train_beta=False,
                                    appearance_drift=drift, drift_lr=0.05)
        self.assertEqual(history[0]['drift_rms'], 0.0)
        self.assertLess(final['loss'], 0.2 * history[0]['loss'])
        self.assertLess(float(drift.rates[0][:120, 0].mean()), 0.5 * FADE)          # fading, as the truth
        self.assertEqual(flow.beta.item(), TRUE_BETA)
        self.assertIn('drift_gradient_norm', history[-1])

    def test_the_penalty_shrinks_the_drift(self):
        fx = self.fx
        sizes = []
        for weight in (0.0, 100.0):
            drift = AppearanceDrift.for_window(fx.window)
            drift.add_segment(0, 3)
            fit_window(fx.flow(TRUE_BETA), fx.window, DT, observer(fx, drift), epochs=20, lr=0.1,
                       train_beta=False, appearance_drift=drift, drift_lr=0.05, drift_weight=weight)
            sizes.append(float(drift.penalty()))
        self.assertLess(sizes[1], 0.1 * sizes[0])

    def test_validation(self):
        fx = self.fx
        drift = AppearanceDrift.for_window(fx.window)
        drift.add_segment(0, 3)
        for kw in ({'drift_lr': 0.0}, {'drift_weight': -1.0}, {'drift_weight': float('nan')}):
            with self.assertRaises(ValueError, msg=kw):
                fit_window(fx.flow(TRUE_BETA), fx.window, DT, observer(fx, drift), epochs=1, lr=0.1,
                           train_beta=False, appearance_drift=drift, **kw)
        frozen = AppearanceDrift.from_state(drift.state(), fx.window.appearance)
        with self.assertRaises(ValueError):                                          # nothing to train
            fit_window(fx.flow(TRUE_BETA, fit=False), fx.window, DT, observer(fx, frozen), epochs=1, lr=0.1,
                       train_beta=False, appearance_drift=frozen)

    def test_image_scores_use_the_drift(self):
        fx = self.fx
        flow = fx.flow(TRUE_BETA, fit=False)
        with torch.no_grad():
            _, _, states = window_loss(flow, fx.window, DT, fx._blank_observer(), backward=False, keep_states=True)
        positions = {t: s.x for t, s in zip(fx.window.observed_frames, states)}
        exact = image_scores(positions, fx.cameras, fx.truth, soft_render, lambda c: c)
        fixed = image_scores(positions, fx.cameras, fx.window.appearance, soft_render, lambda c: c)
        self.assertLess(max(s['l1'] for s in exact.values()), 1e-12)
        self.assertGreater(fixed[3]['l1'], 1e-4)


class InAChain(unittest.TestCase):
    """One segment per window; earlier windows keep their fit; the saved drift renders as fitted."""

    @classmethod
    def setUpClass(cls):
        cls.fx = drift_fixture(frames=5, birth=3, segments=[(0, 5)])

    def fit(self, epochs=4):
        fx = self.fx
        drift = AppearanceDrift.for_window(fx.window)
        flow = fx.flow(TRUE_BETA)
        out = fit_chain(flow, fx.window, DT, observer(fx, drift), window_frames=2, epochs=epochs, lr=0.1,
                        correction='none', train_beta=False, appearance_drift=drift, drift_lr=0.05)
        self.assertIsNone(out['error'])
        return flow, drift, out

    def test_segments_per_window_and_exact_replay(self):
        fx = self.fx
        flow, drift, out = self.fit()
        self.assertEqual(drift.segments, [(0, 2), (2, 4), (4, 5)])
        self.assertEqual(drift.trainable(), [drift.rates[2]])
        self.assertEqual([w['appearance_drift']['start'] for w in out['windows']], [0, 2, 4])
        for k in range(3):
            self.assertGreater(float(drift.rates[k].abs().max()), 0.0, k)            # each window fitted its own
        # Later segments do not change earlier frames: window 0's losses are what its rollout scored.
        saved = AppearanceDrift.from_state(drift.state(), fx.window.appearance)
        windows = [{'start': w['start'], 'frames': w['frames'], 'beta': w['beta']} for w in out['windows']]
        rep = replay_chain(fx.flow(TRUE_BETA, fit=False), fx.window, DT, observer(fx, saved), windows)
        self.assertEqual([r['frame'] for r in rep['records']], [r['frame'] for r in out['records']])
        for a, b in zip(rep['records'], out['records']):
            self.assertAlmostEqual(a['image_l1'], b['image_l1'], places=12)
        bare = replay_chain(fx.flow(TRUE_BETA, fit=False), fx.window, DT, observer(fx, fx.window.appearance),
                            windows)
        self.assertGreater(bare['records'][-1]['image_l1'], out['records'][-1]['image_l1'])

    def test_drift_alone_trains_and_a_used_drift_is_rejected(self):
        fx = self.fx
        flow, drift, out = self.fit(epochs=1)
        self.assertTrue(all('history' in w for w in out['windows']))                 # beta fixed: drift trains
        with self.assertRaises(ValueError):
            fit_chain(flow, fx.window, DT, observer(fx, drift), window_frames=2, epochs=1, lr=0.1,
                      correction='none', train_beta=False, appearance_drift=drift)

    def test_chain_outputs_save_the_drift(self):
        fx = self.fx
        drift = AppearanceDrift.for_window(fx.window)
        flow = fx.flow(TRUE_BETA)
        saved = []
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(chain=2, chain_correction='none', initial_factor=2, epochs=2, lr=0.1,
                                   fix_beta=True, initial_lr=0.01, initial_decay=0.0, beta_prior=None,
                                   beta_prior_weight=0.01, beta_range=None, start=0, split='train',
                                   max_cameras=None, beta=TRUE_BETA, out=Path(tmp))
            setup = SimpleNamespace(grid=fx.grid, dt=DT, device=None, origin=0.0, cameras=fx.cameras,
                                    render=soft_render, to_world=lambda c: c,
                                    load_cameras=lambda frames, split, limit=None: fx.cameras)
            report = {'baseline': 'x', 'start': 0, 'appearance_drift': {'weight': 0.0, 'lr': 0.05}}
            run_chain_outputs(args, setup, flow, fx.window, observer(fx, drift), None, {}, report,
                              lambda image, path: saved.append(path.name), vcorr_kw={'drift_lr': 0.05},
                              appearance=drift)
            fit = json.loads((Path(tmp) / 'fit.json').read_text())
            state = torch.load(Path(tmp) / 'appearance_drift.pt', weights_only=True)
        self.assertIsNone(fit['chain_error'])
        self.assertEqual([(s['start'], s['end']) for s in fit['appearance_drift']['segments']],
                         [(0, 2), (2, 4), (4, 5)])
        self.assertEqual([tuple(s) for s in state['segments']], [(0, 2), (2, 4), (4, 5)])
        back = AppearanceDrift.from_state(state, fx.window.appearance)
        self.assertTrue(torch.equal(back.offsets(5), drift.offsets(5).detach()))
        self.assertIn('rendered_005.png', saved)


class CameraAgreement(unittest.TestCase):
    """View-consistent drift: the drift's image gradient is kept only where the cameras agree."""

    @classmethod
    def setUpClass(cls):
        cls.fx = drift_fixture()            # both cameras see the fade
        cls.one = one_view_fade_fixture()   # only the first camera sees it

    def drift(self, fx):
        drift = AppearanceDrift.for_window(fx.window)
        drift.add_segment(0, 3)
        return drift

    def frame_gradient(self, fx, drift, agreement=None, cameras=None, frame=2):
        """The drift gradient from one frame's cameras, at the true rollout's positions."""
        flow = fx.flow(TRUE_BETA, fit=False)
        with torch.no_grad():
            _, _, states = window_loss(flow, fx.window, DT, fx._blank_observer(), backward=False, keep_states=True)
        x = states[fx.window.observed_frames.index(frame)].x
        drift.rates[0].grad = None
        observer(fx, drift, agreement, cameras)(frame, x, True)
        return drift.rates[0].grad.clone()

    def test_the_mask_rule(self):
        g = torch.tensor([[1.0, 1.0, -1.0, 0.0, 2.0],
                          [3.0, -1.0, -2.0, 0.0, 0.0],
                          [1.0, 1.0, -1.0, 0.0, 1.0]])
        self.assertEqual(agreement_mask(g, 1.0).tolist(), [True, False, True, False, False])
        self.assertEqual(agreement_mask(g, 2 / 3).tolist(), [True, False, True, False, True])
        self.assertEqual(agreement_mask(g, 1 / 3).tolist(), [True, True, True, False, True])
        self.assertTrue(agreement_mask(g, 0.0).all())

    def test_agreement_zero_is_the_plain_sum(self):
        drift = self.drift(self.one)
        with torch.no_grad():
            drift.rates[0][:, 0] = 0.5 * FADE
        plain = self.frame_gradient(self.one, drift)
        self.assertGreater(float(plain.abs().max()), 0.0)
        self.assertTrue(torch.allclose(self.frame_gradient(self.one, drift, 0.0), plain, rtol=1e-12, atol=1e-18))

    def per_camera(self, fx, rate):
        drift = self.drift(fx)
        with torch.no_grad():
            drift.rates[0][:, 0] = rate
        g0, g1 = (self.frame_gradient(fx, drift, cameras={t: [c[k]] for t, c in fx.cameras.items()})
                  for k in range(2))
        return drift, g0, g1

    def test_opposite_pushes_are_dropped(self):
        # Between the two views' optima (fade -0.4 and none) the views pull opposite ways.
        drift, g0, g1 = self.per_camera(self.one, 0.5 * FADE)
        disagree = torch.sign(g0) * torch.sign(g1) < 0
        self.assertGreater(int(disagree[:120, 0].sum()), 100)
        for agreement in (1.0, 0.5):
            masked = self.frame_gradient(self.one, drift, agreement)
            self.assertEqual(float(masked[disagree].abs().max()), 0.0, agreement)
        # With two cameras, one half also keeps what only one view cares about: all but the opposites.
        self.assertTrue(torch.allclose(masked[~disagree], (g0 + g1)[~disagree], rtol=1e-12, atol=1e-18))

    def test_shared_pushes_are_kept(self):
        # Brightening instead of fading: both views push the rate down, so the sum is kept as is.
        drift, g0, g1 = self.per_camera(self.one, -FADE)
        agree = torch.sign(g0) * torch.sign(g1) > 0
        self.assertGreater(int(agree[:120, 0].sum()), 100)
        masked = self.frame_gradient(self.one, drift, 1.0)
        self.assertTrue(torch.allclose(masked[agree], (g0 + g1)[agree], rtol=1e-12, atol=1e-18))
        self.assertEqual(float(masked[~agree].abs().max()), 0.0)        # incl. entries one view ignores

    def test_centre_gradients_are_not_masked(self):
        fx = self.one
        drift = self.drift(fx)
        state = fx.window.initial
        plain = observer(fx, drift)(1, state.x, True)[1]
        masked = observer(fx, drift, 1.0)(1, state.x, True)[1]
        self.assertTrue(torch.equal(plain, masked))

    def fit(self, fx, agreement, epochs=40):
        drift = self.drift(fx)
        observe = observer(fx, drift, agreement)
        history, final = fit_window(fx.flow(TRUE_BETA), fx.window, DT, observe, epochs=epochs, lr=0.1,
                                    train_beta=False, appearance_drift=drift, drift_lr=0.05)
        return drift, history, final

    def test_a_fade_all_views_see_is_still_learned(self):
        drift, history, final = self.fit(self.fx, 1.0)
        self.assertLess(final['loss'], 0.2 * history[0]['loss'])
        self.assertLess(float(drift.rates[0][:120, 0].detach().mean()), 0.5 * FADE)
        self.assertGreater(history[0]['drift_agreement_kept'], 0.5)

    def test_a_fade_one_view_sees_is_not_learned(self):
        free, _, _ = self.fit(self.one, None)
        masked, history, _ = self.fit(self.one, 1.0)
        self.assertLess(float(free.rates[0][:120, 0].detach().mean()), 0.1 * FADE)      # the plain drift fits it
        self.assertLess(float(masked.rates[0].detach().abs().max()), 1e-12)             # the masked one cannot
        self.assertEqual(history[0]['drift_agreement_kept'], 0.0)
        self.assertNotIn('drift_agreement_kept', self.fit(self.one, None, epochs=1)[1][0])

    def test_validation(self):
        for bad in (-0.1, 1.5, float('nan')):
            with self.assertRaises(ValueError, msg=bad):
                observer(self.fx, self.fx.window.appearance, bad)


if __name__ == '__main__':
    unittest.main()
