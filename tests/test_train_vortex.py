"""Tests for the Stage 2 window trainer (vortex_gaussians/train_vortex.py).

A small buoyant blob on a periodic grid, a second group of particles entering as inflow, and
a stand-in renderer: an orthographic soft splat of each particle's opacity onto a pixel grid
(differentiable in the positions, like the CUDA rasterizer). Targets are rendered from a
rollout at the true beta, so the trainer must recover it.

Run: uv run --no-sync python -m pytest tests/test_train_vortex.py
All on CPU in float64.
"""

import math
import unittest
from types import SimpleNamespace

import torch

from vortex_gaussians import Grid, VortexFlow
from vortex_gaussians.train_vortex import (Appearance, Window, check_beta_options, finite_difference_check, fit_beta,
                                           fill_missing_inflow, fit_window, frozen_positions, image_observer, image_scores, particles_from_raw, scan_beta,
                                           window_loss)

D = torch.float64
TRUE_BETA = 0.08
DT = 1.0


class WorldIsSolver:
    """World coordinates equal solver units: normalised smoke coordinates times the grid lengths."""
    def __init__(self, lengths):
        self.lengths = torch.as_tensor(lengths, dtype=D)

    def world2smoke(self, x):
        return x / self.lengths

    def smoke2world(self, x):
        return x * self.lengths


def raw_appearance(n, opacity, generator):
    return Appearance(
        features_dc=torch.rand((n, 1, 3), generator=generator, dtype=D),
        features_rest=torch.zeros((n, 0, 3), dtype=D),
        opacity=torch.full((n, 1), float(torch.logit(torch.tensor(opacity, dtype=D))), dtype=D),
        scaling=torch.zeros((n, 3), dtype=D),
        rotation=torch.tensor([[1.0, 0, 0, 0]], dtype=D).repeat(n, 1))


def soft_render(camera, gaussians, size=0.8):
    """Project along camera.depth_axis and splat opacity-weighted colour with a Gaussian footprint."""
    a, b = camera.axes
    xyz = gaussians.get_xyz
    d2 = ((camera.u[:, None, None] - xyz[None, None, :, a]) ** 2
          + (camera.v[None, :, None] - xyz[None, None, :, b]) ** 2)
    weights = torch.exp(-d2 / (2 * size ** 2)) * gaussians.get_opacity[:, 0]
    colour = torch.sigmoid(gaussians.get_features[:, 0, :])       # [N, 3]
    return torch.einsum('uvn,nc->cvu', weights, colour)           # [3, H, W]


def make_camera(axes, grid):
    lengths = grid.lengths
    return SimpleNamespace(axes=axes, u=torch.linspace(0, float(lengths[axes[0]]), 20, dtype=D),
                           v=torch.linspace(0, float(lengths[axes[1]]), 24, dtype=D), original_image=None)


class Fixture:
    """Initial blob (frame 0), one inflow group born at frame 2, three observed frames, two cameras."""

    def __init__(self, frames=3, inflow_birth=2, cameras=((0, 1), (2, 1))):
        g = torch.Generator().manual_seed(0)
        self.grid = Grid((12, 14, 12))
        kw = dict(vortex_sigma=1.5 ** 0.5, density_sigma=2.0 ** 0.5, rho_scale=1.0, grid_origin=0.0)
        lengths = self.grid.lengths
        blob = torch.randn((120, 3), generator=g, dtype=D) + torch.tensor([5.0, 5.0, 5.0], dtype=D)
        source = 0.6 * torch.randn((30, 3), generator=g, dtype=D) + torch.tensor([5.0, 3.0, 5.0], dtype=D)
        app0, app1 = raw_appearance(len(blob), 0.2, g), raw_appearance(len(source), 0.2, g)
        transform = WorldIsSolver(lengths)
        initial = particles_from_raw(blob, app0, transform, lengths, **kw)
        inflow = {} if inflow_birth is None else {
            inflow_birth: particles_from_raw(source, app1, transform, lengths, **kw)}
        appearance = app0 if inflow_birth is None else app0.cat(app1)
        self.window = Window(0, frames, initial, inflow, appearance)
        self.cameras = {t: [make_camera(axes, self.grid) for axes in cameras] for t in self.window.observed_frames}
        self.observe = image_observer(self.cameras, appearance, soft_render, lambda c: c)
        # Targets: render the rollout at the true beta.
        truth = self.flow(TRUE_BETA, fit=False)
        with torch.no_grad():
            _, _, states = window_loss(truth, self.window, DT, self._blank_observer(), backward=False,
                                       keep_states=True)
            for t, s in zip(self.window.observed_frames, states):
                for cam in self.cameras[t]:
                    cam.original_image = soft_render(cam, appearance.view(s.x))

    def _blank_observer(self):
        return lambda frame, centres, need_grad: (0.0, None)

    def flow(self, beta, fit=True):
        return VortexFlow(self.grid, 'periodic', beta_init=beta, fit_beta=fit, dtype=D)


class TestTrainVortex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture()

    def test_inflow_enters_at_birth_and_renders(self):
        fx = self.fx
        flow = fx.flow(TRUE_BETA, fit=False)
        with torch.no_grad():
            loss, records = window_loss(flow, fx.window, DT, fx.observe, backward=False)
        self.assertEqual([r['particles'] for r in records], [120, 150, 150])
        self.assertLess(loss, 1e-12)               # true beta reproduces the targets exactly
        # The inflow group is visible: dropping it changes the frame-2 render.
        state = fx.window.initial
        cam = fx.cameras[2][0]
        with_inflow = soft_render(cam, fx.window.appearance.view(
            torch.cat([state.x, fx.window.inflow[2].x])))
        without = soft_render(cam, fx.window.appearance.view(state.x))
        self.assertGreater((with_inflow - without).abs().max().item(), 1e-3)

    def test_wrong_beta_moves_the_plume(self):
        fx = self.fx
        with torch.no_grad():
            zero, _ = window_loss(fx.flow(0.0, fit=False), fx.window, DT, fx.observe, backward=False)
        self.assertGreater(zero, 1e-4)             # buoyancy produces visible motion in 3 frames

    def test_loss_sums_cameras_and_frames(self):
        fx = self.fx
        flow = fx.flow(0.0, fit=False)
        with torch.no_grad():
            total, records = window_loss(flow, fx.window, DT, fx.observe, backward=False, keep_states=False)
            _, _, states = window_loss(flow, fx.window, DT, fx.observe, backward=False, keep_states=True)
        manual = 0.0
        for t, s in zip(fx.window.observed_frames, states):
            for cam in fx.cameras[t]:
                image = soft_render(cam, fx.window.appearance.view(s.x))
                manual += torch.nn.functional.l1_loss(image, cam.original_image).item()
        self.assertAlmostEqual(total, manual, places=12)
        self.assertAlmostEqual(total, sum(r['image_l1'] for r in records), places=12)

    def test_gradient_matches_finite_difference(self):
        fx = self.fx
        flow = fx.flow(2 * TRUE_BETA)
        check = finite_difference_check(flow, fx.window, DT, fx.observe, eps=1e-4)
        self.assertGreater(abs(check['autograd']), 1e-8)
        self.assertLess(check['relative_error'], 1e-4, check)

    def test_checkpoint_gives_same_gradient(self):
        fx = self.fx
        grads = []
        for ckpt in (False, True):
            flow = fx.flow(2 * TRUE_BETA)
            window_loss(flow, fx.window, DT, fx.observe, backward=True, checkpoint=ckpt, substeps=2)
            grads.append(flow.raw_beta.grad.item())
        self.assertAlmostEqual(grads[0], grads[1], delta=1e-10 * max(1.0, abs(grads[0])))

    def test_recovers_beta_from_twice_the_truth(self):
        fx = self.fx
        flow = fx.flow(2 * TRUE_BETA)
        history, final = fit_beta(flow, fx.window, DT, fx.observe, epochs=60, lr=0.5)
        self.assertLess(final['loss'], history[0]['loss'])
        self.assertLess(abs(final['beta'] - TRUE_BETA) / TRUE_BETA, 0.10, (history[-1], final['beta']))

    def test_scan_finds_true_beta_and_restores_it(self):
        fx = self.fx
        flow = fx.flow(0.03)
        betas = [0.0, 0.04, 0.08, 0.12, 0.16]
        rows = scan_beta(flow, fx.window, DT, fx.observe, betas, substeps=2, checkpoint=True)
        self.assertEqual(min(rows, key=lambda r: r['loss'])['beta'], TRUE_BETA)
        self.assertAlmostEqual(flow.beta.item(), 0.03, places=12)

    def test_window_validates_inputs(self):
        fx = self.fx
        w = fx.window
        with self.assertRaises(ValueError):          # appearance count mismatch
            Window(0, 3, w.initial, {}, w.appearance)
        with self.assertRaises(ValueError):          # birth outside the window
            Window(0, 1, w.initial, w.inflow, w.appearance)
        bad = w.inflow[2]
        bad = type(bad)(bad.x, torch.ones_like(bad.gamma), bad.s2, bad.mass, bad.s2_rho)
        with self.assertRaises(ValueError):          # inflow with circulation
            Window(0, 3, w.initial, {2: bad}, w.appearance)

    def test_beta_only_is_trained(self):
        fx = self.fx
        flow = fx.flow(2 * TRUE_BETA)
        window_loss(flow, fx.window, DT, fx.observe, backward=True)
        trainable = [n for n, p in flow.named_parameters() if p.requires_grad]
        self.assertEqual(trainable, ['raw_beta'])
        self.assertIsNone(fx.window.initial.x.grad)



class TestStabilityAndPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture(frames=4, inflow_birth=3)

    def test_truncate_drops_later_inflow_and_appearance(self):
        w = self.fx.window
        short = w.truncate(2)
        self.assertEqual((short.frames, list(short.inflow)), (2, []))
        self.assertEqual(short.appearance.n, w.initial.n)
        self.assertTrue(torch.equal(short.appearance.opacity, w.appearance.opacity[:w.initial.n]))
        self.assertEqual(w.truncate(3).appearance.n, w.appearance.n)
        with self.assertRaises(ValueError):
            w.truncate(5)

    def test_adaptive_substeps_match_fixed_and_grow_with_speed(self):
        fx = self.fx
        flow = fx.flow(4 * TRUE_BETA, fit=False)
        with torch.no_grad():
            fixed, fixed_rec = window_loss(flow, fx.window, DT, fx.observe, backward=False, substeps=2)
            loose, loose_rec = window_loss(flow, fx.window, DT, fx.observe, backward=False, substeps=2,
                                           max_cfl=1e6)
            tight, tight_rec = window_loss(flow, fx.window, DT, fx.observe, backward=False, substeps=1,
                                           max_cfl=0.01, max_substeps=10 ** 4)
        self.assertEqual(fixed, loose)                          # a loose limit never adds substeps
        self.assertEqual([r['substeps'] for r in loose_rec], [2] * 4)
        counts = [r['substeps'] for r in tight_rec]
        self.assertEqual(counts[0], 1)                          # starts from rest: one substep is enough
        self.assertTrue(all(c > 1 for c in counts[1:]))
        self.assertEqual(counts, sorted(counts))                # the plume accelerates
        self.assertTrue(all(r['max_cfl'] <= 0.01 * 1.25 for r in tight_rec))
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, 'substeps'):
            window_loss(flow, fx.window, DT, fx.observe, backward=False, max_cfl=1e-6, max_substeps=2)

    def test_adaptive_gradient_matches_finite_difference(self):
        fx = self.fx
        r = finite_difference_check(fx.flow(1.5 * TRUE_BETA), fx.window, DT, fx.observe, eps=1e-4,
                                    substeps=1, max_cfl=0.05)
        self.assertLess(r['relative_error'], 1e-3)

    def test_scan_records_diverged_betas_and_restores_beta(self):
        fx = self.fx
        flow = fx.flow(TRUE_BETA)
        logged = []
        rows = scan_beta(flow, fx.window, DT, fx.observe, [0.0, TRUE_BETA, 50.0], log=logged.append,
                         max_cfl=0.02, max_substeps=8)
        self.assertIsNotNone(rows[1]['loss'])
        self.assertIsNone(rows[2]['loss'])
        self.assertIn('substeps', rows[2]['error'])
        self.assertEqual(len(logged), 3)
        self.assertAlmostEqual(flow.beta.item(), TRUE_BETA, places=12)

    def test_frozen_positions_hold_last_state_and_add_inflow(self):
        w = self.fx.window
        last = w.initial.x + 1.0
        frozen = frozen_positions(w, 1, last)
        self.assertEqual(sorted(frozen), [2, 3, 4])
        self.assertTrue(torch.equal(frozen[2], last))
        self.assertTrue(torch.equal(frozen[3], torch.cat([last, w.inflow[3].x])))
        self.assertTrue(torch.equal(frozen[4], frozen[3]))

    def test_image_scores_perfect_and_imperfect(self):
        fx = self.fx
        flow = fx.flow(TRUE_BETA, fit=False)
        with torch.no_grad():
            _, _, states = window_loss(flow, fx.window, DT, fx.observe, backward=False, keep_states=True)
        exact = {t: s.x for t, s in zip(fx.window.observed_frames, states)}
        sc = image_scores(exact, fx.cameras, fx.window.appearance, soft_render, lambda c: c)
        self.assertEqual(sorted(sc), [1, 2, 3, 4])
        self.assertTrue(all(v['cameras'] == 2 and v['psnr'] > 40 for v in sc.values()))
        frozen = frozen_positions(fx.window, 1, states[0].x)
        sf = image_scores(frozen, fx.cameras, fx.window.appearance, soft_render, lambda c: c)
        self.assertLess(sf[4]['psnr'], sc[4]['psnr'])


class TestGradientIsolation(unittest.TestCase):
    """The helpers behind analysis/stage2_gradient_isolation.py, on the CPU fixture."""

    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture()

    def test_directional_check_on_a_smooth_renderer(self):
        from analysis.stage2_gradient_isolation import directional_check
        fx = self.fx
        cam = fx.cameras[1][0]
        x0 = fx.window.initial.x
        loss_fn = lambda xyz: torch.nn.functional.l1_loss(
            soft_render(cam, fx.window.appearance.view(xyz)), cam.original_image + 0.05)
        d = torch.randn(x0.shape, generator=torch.Generator().manual_seed(1), dtype=D)
        r = directional_check(loss_fn, x0, d, (1e-3, 1e-5), scale=0.5)
        self.assertGreater(abs(r['autograd']), 1e-8)
        self.assertLess(r['fd'][-1]['relative_error'], 1e-6, r)

    def test_smooth_observer_gradient_matches_finite_difference(self):
        from analysis.stage2_gradient_isolation import smooth_observer
        fx = self.fx
        check = finite_difference_check(fx.flow(2 * TRUE_BETA), fx.window, DT, smooth_observer(0), eps=1e-4,
                                        substeps=2, checkpoint=True)
        self.assertGreater(abs(check['autograd']), 1e-10)
        self.assertLess(check['relative_error'], 1e-6, check)

    def test_cast_window_changes_dtype_only(self):
        from analysis.stage2_gradient_isolation import cast_window
        w = cast_window(self.fx.window, torch.float32)
        self.assertEqual(w.initial.x.dtype, torch.float32)
        self.assertEqual(sorted(w.inflow), sorted(self.fx.window.inflow))
        torch.testing.assert_close(w.initial.x.double(), self.fx.window.initial.x, atol=1e-5, rtol=1e-6)



class TestOracles(unittest.TestCase):
    """GT initial circulation (C1) and GT density forcing (C2)."""

    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture()

    def test_volumes_from_state_makes_torque_linear_in_forcing(self):
        fx = self.fx
        state = fx.window.initial                       # zero circulation: dGamma is buoyancy only
        rho = fx.flow(0.0, fit=False).density_grid(state)
        torques = {}
        for flag in (False, True):
            flow = VortexFlow(fx.grid, 'periodic', beta_init=TRUE_BETA, dtype=D, volumes_from_state=flag)
            for c in (1.0, 3.0):
                torques[flag, c] = flow.rates(state, flow.fields(state, c * rho))[1]
        # Own-splat volumes: torque scales with the forcing. Forcing-based volumes: invariant.
        torch.testing.assert_close(torques[True, 3.0], 3 * torques[True, 1.0])
        torch.testing.assert_close(torques[False, 3.0], torques[False, 1.0], rtol=1e-6, atol=1e-12)
        self.assertGreater(torques[True, 1.0].abs().max().item(), 0)

    def test_forcing_with_own_splat_matches_unforced_euler_step(self):
        fx = self.fx
        flow = VortexFlow(fx.grid, 'periodic', beta_init=TRUE_BETA, dtype=D, volumes_from_state=True)
        w = Window(0, 1, fx.window.initial, {}, Appearance(*(getattr(fx.window.appearance, k)[:120] for k in
                   ('features_dc', 'features_rest', 'opacity', 'scaling', 'rotation'))))
        rho0 = flow.density_grid(w.initial)
        blank = lambda frame, centres, need_grad: (0.0, None)
        with torch.no_grad():
            _, _, forced = window_loss(flow, w, DT, blank, backward=False, keep_states=True, integrator='euler',
                                       forcing={0: rho0, 1: rho0})
            free, _ = flow.step(w.initial, DT, integrator='euler')
        torch.testing.assert_close(forced[0].x, free.x)
        torch.testing.assert_close(forced[0].gamma, free.gamma)
        with self.assertRaises(ValueError):
            window_loss(flow, w, DT, blank, backward=False, forcing={0: rho0})

    def test_forced_gradient_matches_finite_difference(self):
        fx = self.fx
        flow = VortexFlow(fx.grid, 'periodic', beta_init=2 * TRUE_BETA, dtype=D, volumes_from_state=True)
        with torch.no_grad():
            rho = flow.density_grid(fx.window.initial)
        forcing = {t: rho * (1 + 0.1 * t) for t in range(0, 4)}
        check = finite_difference_check(flow, fx.window, DT, fx.observe, eps=1e-4, substeps=2, checkpoint=True,
                                        forcing=forcing)
        self.assertGreater(abs(check['autograd']), 1e-8)
        self.assertLess(check['relative_error'], 1e-4, check)

    def test_with_initial_circulation(self):
        from vortex_gaussians.train_vortex import with_initial_circulation
        fx = self.fx
        gamma = torch.randn(fx.window.initial.x.shape, generator=torch.Generator().manual_seed(3), dtype=D)
        w = with_initial_circulation(fx.window, gamma)
        torch.testing.assert_close(w.initial.gamma, gamma)
        torch.testing.assert_close(w.initial.x, fx.window.initial.x)
        self.assertIs(w.inflow, fx.window.inflow)
        with self.assertRaises(ValueError):
            with_initial_circulation(fx.window, gamma[:5])

    def test_gt_circulation_of_solid_body_rotation(self):
        from vortex_gaussians.train_vortex import gt_circulation
        grid = Grid((10, 10, 10))
        P = grid.points(dtype=D)
        c = P.reshape(-1, 3).mean(0)
        omega_axis = torch.tensor([0.0, 1.0, 0.0], dtype=D)               # v = W x r, curl v = 2W
        v = torch.linalg.cross(omega_axis.expand_as(P), P - c, dim=-1) * 0.5
        x = P[2:-2, 2:-2, 2:-2].reshape(-1, 3)                           # one particle per interior node
        gamma = gt_circulation(x, v, grid)
        expected = omega_axis * grid.cell_volume                          # curl = 1 along y, one particle per cell
        torch.testing.assert_close(gamma, expected.expand_as(gamma), rtol=1e-6, atol=1e-9)


if __name__ == '__main__':
    unittest.main()


class TestBetaPriorAndRange(unittest.TestCase):
    """Item 7: choosing beta without GT, through a Gaussian prior or a hard range."""

    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture()

    def fit(self, **kw):
        fx = self.fx
        flow = fx.flow(2 * TRUE_BETA)
        return fit_window(flow, fx.window, DT, fx.observe, epochs=60, lr=0.5, **kw)

    def test_prior_gradient_is_logged_separately(self):
        mean, scale, weight = 3 * TRUE_BETA, 0.01, 0.05
        history, _ = self.fit(beta_prior=(mean, scale), beta_prior_weight=weight)
        first = history[0]
        beta = 2 * TRUE_BETA
        self.assertAlmostEqual(first['beta_penalty'], weight * ((beta - mean) / scale) ** 2, places=10)
        expected = 2 * weight * (beta - mean) / scale ** 2 * VortexFlow.BETA_SCALE   # d/d raw_beta
        self.assertAlmostEqual(first['prior_beta_gradient'], expected, delta=1e-9 * max(1, abs(expected)))

    def test_weak_prior_keeps_the_image_fit_strong_prior_wins(self):
        target = 3 * TRUE_BETA
        _, weak = self.fit(beta_prior=(target, 1.0), beta_prior_weight=1e-6)
        _, strong = self.fit(beta_prior=(target, TRUE_BETA / 10), beta_prior_weight=10.0)
        self.assertLess(abs(weak['beta'] - TRUE_BETA) / TRUE_BETA, 0.10, weak['beta'])
        self.assertLess(abs(strong['beta'] - target) / target, 0.05, strong['beta'])

    def test_range_projects_beta(self):
        lo, hi = 1.5 * TRUE_BETA, 3 * TRUE_BETA      # the image optimum (TRUE_BETA) lies below lo
        history, final = self.fit(beta_range=(lo, hi))
        self.assertAlmostEqual(final['beta'], lo, places=10)
        self.assertTrue(all(lo - 1e-12 <= h['beta'] <= hi + 1e-12 for h in history))

    def test_validation(self):
        for kw in ({'beta_prior': (TRUE_BETA, 0.0), 'beta_prior_weight': 1.0},
                   {'beta_prior': (TRUE_BETA, 1.0), 'beta_prior_weight': 0.0},
                   {'beta_prior': (math.nan, 1.0), 'beta_prior_weight': 1.0},
                   {'beta_range': (0.1, 0.0)},
                   {'beta_range': (0.0, TRUE_BETA)}):       # initial beta (2x truth) outside
            with self.assertRaises(ValueError, msg=kw):
                check_beta_options(2 * TRUE_BETA, **kw)
        # A beta clamped to a bound and read back from float32 (raw_beta * BETA_SCALE) lands a
        # rounding error outside it; the per-window check accepts that, but nothing larger.
        rng = (0.005, 0.045)
        raw = torch.tensor(rng[0] / VortexFlow.BETA_SCALE, dtype=torch.float32)
        read_back = (raw * VortexFlow.BETA_SCALE).item()
        self.assertLess(read_back, rng[0])
        eps32 = 4 * torch.finfo(torch.float32).eps
        with self.assertRaises(ValueError):
            check_beta_options(read_back, beta_range=rng)
        check_beta_options(read_back, beta_range=rng, rtol=eps32)
        with self.assertRaises(ValueError):
            check_beta_options(0.00499, beta_range=rng, rtol=eps32)
        fx = self.fx
        with self.assertRaises(ValueError):                  # a prior needs a trainable beta
            fit_window(fx.flow(TRUE_BETA, fit=False), fx.window, DT, fx.observe, epochs=1, lr=0.1,
                       initial=None, train_beta=False, beta_prior=(TRUE_BETA, 1.0), beta_prior_weight=1.0)


class TestFillMissingInflow(unittest.TestCase):
    """Stand-ins for the inflow births Stage 1 never creates (10, 20, ...)."""

    @staticmethod
    def group(value):
        return {'_xyz': torch.full((4, 3), float(value)), '_opacity': torch.full((4, 1), float(value))}

    def test_fills_gaps_from_the_previous_birth(self):
        groups = {b: self.group(b) for b in (8, 9, 11, 12)}
        filled, sources = fill_missing_inflow(groups, range(8, 13))
        self.assertEqual(list(filled), [8, 9, 10, 11, 12])
        self.assertEqual(sources, {10: 9})
        self.assertTrue(torch.equal(filled[10]['_xyz'], groups[9]['_xyz']))
        filled[10]['_xyz'] += 1                                  # a copy, not a view
        self.assertEqual(groups[9]['_xyz'][0, 0].item(), 9.0)

    def test_first_birth_uses_the_next_group(self):
        filled, sources = fill_missing_inflow({2: self.group(2), 3: self.group(3)}, range(1, 4))
        self.assertEqual(sources, {1: 2})

    def test_nothing_missing_or_no_inflow(self):
        groups = {1: self.group(1), 2: self.group(2)}
        filled, sources = fill_missing_inflow(groups, range(1, 3))
        self.assertEqual((list(filled), sources), ([1, 2], {}))
        self.assertEqual(fill_missing_inflow({}, range(1, 5)), ({}, {}))
