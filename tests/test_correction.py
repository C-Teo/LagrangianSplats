"""Tests for the correction field v_corr (vortex_gaussians/correction.py) and its use in the model,
the window fit and chained fits.

Run: uv run --no-sync python -m pytest tests/test_correction.py
"""

import math
import unittest

import torch

from tests.test_train_vortex import DT, TRUE_BETA, Fixture
from vortex_gaussians import Grid, VortexFlow
from vortex_gaussians.chain import fit_chain, replay_chain, use_correction
from vortex_gaussians.correction import LatticeDFRBF, dfrbf_matrix, lattice_count, stride_for_kernels
from vortex_gaussians.train_vortex import fit_window

D = torch.float64


def random_field(grid, stride, radius_factor, seed=0, dtype=D):
    module = LatticeDFRBF(grid, stride, radius_factor, dtype=dtype)
    with torch.no_grad():
        module.weights.copy_(torch.randn(module.weights.shape, generator=torch.Generator().manual_seed(seed),
                                         dtype=dtype))
    return module


class Kernel(unittest.TestCase):
    def test_matrix_support_and_symmetry(self):
        y = torch.randn(500, 3, generator=torch.Generator().manual_seed(0), dtype=D)
        m = dfrbf_matrix(y)
        self.assertTrue(torch.allclose(m, m.transpose(-1, -2)))
        outside = y.norm(dim=-1) >= 1
        self.assertTrue(outside.any() and (~outside).any())
        self.assertEqual(float(m[outside].abs().max()), 0.0)
        # At the centre M = 2 c2(0) I = 2 I (TiDFRBF's dfrbf_kernel_3d).
        self.assertTrue(torch.allclose(dfrbf_matrix(torch.zeros(1, 3, dtype=D))[0], 2 * torch.eye(3, dtype=D)))
        # Continuous at the edge of the support.
        edge = torch.tensor([[0.0, 0.999999, 0.0]], dtype=D)
        self.assertLess(float(dfrbf_matrix(edge).abs().max()), 1e-20)

    def test_field_is_divergence_free_but_not_trivial(self):
        """Central differences of the direct evaluation: div v = 0 up to rounding, curl v is not."""
        grid = Grid((10, 12, 9), h=1.5)
        field = random_field(grid, 2, 1.7)
        p = torch.rand(40, 3, generator=torch.Generator().manual_seed(1), dtype=D) * torch.tensor([13.0, 16.0, 12.0], dtype=D)
        eps = 1e-5
        jac = torch.stack([(field(p + eps * e) - field(p - eps * e)) / (2 * eps)
                           for e in torch.eye(3, dtype=D)], dim=-1)               # [n, i, j] = d v_i / d x_j
        div = jac.diagonal(dim1=-2, dim2=-1).sum(-1)
        curl = torch.stack([jac[:, 2, 1] - jac[:, 1, 2], jac[:, 0, 2] - jac[:, 2, 0], jac[:, 1, 0] - jac[:, 0, 1]], -1)
        scale = float(jac.detach().abs().amax())
        self.assertGreater(scale, 0.1)
        self.assertLess(float(div.detach().abs().max()) / scale, 1e-8)
        self.assertGreater(float(curl.norm(dim=-1).max()) / scale, 0.1)


class LatticeOnTheGrid(unittest.TestCase):
    def test_grid_velocity_matches_direct_evaluation(self):
        """The strided transposed convolution equals the direct kernel sum at every node,
        including non-integer reach and strides that do not divide the grid."""
        grid = Grid((11, 13, 9), h=2.0)
        points = grid.points(dtype=D).reshape(-1, 3)
        for stride, radius in ((1, 2.0), (2, 2.0), (3, 1.4), (4, 2.5)):
            field = random_field(grid, stride, radius, seed=stride)
            fast = field.grid_velocity()
            self.assertEqual(tuple(fast.shape), (*grid.shape, 3))
            direct = field(points).reshape(*grid.shape, 3)
            self.assertTrue(torch.allclose(fast, direct, atol=1e-12, rtol=1e-12), (stride, radius))

    def test_unit_weights_give_unit_rms_at_any_spacing(self):
        """The scale makes the learning rate mean the same velocity step for every kernel count."""
        grid = Grid((40, 44, 40), h=2.0)
        for stride, radius in ((1, 2.0), (2, 2.0), (3, 2.0), (5, 2.0), (2, 3.0)):
            rms = [float(random_field(grid, stride, radius, seed=k).grid_velocity()[8:-8, 8:-8, 8:-8]
                         .square().sum(-1).mean().sqrt()) for k in range(3)]
            self.assertAlmostEqual(sum(rms) / 3, 1.0, delta=0.1, msg=(stride, radius))

    def test_lattice_covers_the_grid(self):
        grid = Grid((11, 13, 9), h=2.0)
        for stride in (1, 2, 3, 4, 5):
            field = LatticeDFRBF(grid, stride, dtype=D)
            c = field.centers()
            self.assertEqual(len(c), field.n_kernels)
            self.assertEqual(field.n_kernels, lattice_count(grid.shape, stride))
            last = torch.tensor([(n - 1) * grid.h for n in grid.shape], dtype=D)
            self.assertTrue(bool((c.amax(0) >= last).all()), stride)              # the far faces are covered
            self.assertTrue(bool((c.amin(0) == 0).all()))

    def test_zero_start_and_penalty(self):
        grid = Grid((8, 9, 7))
        field = LatticeDFRBF(grid, 2, dtype=D)
        self.assertEqual(float(field.grid_velocity().abs().max()), 0.0)          # starts as the pure vortex model
        self.assertEqual(float(field.penalty()), 0.0)
        field = random_field(grid, 2, 2.0)
        v = field.grid_velocity()
        self.assertAlmostEqual(float(field.penalty()), float((v ** 2).sum(-1).mean()), places=12)

    def test_kernel_counts_for_scalarsyn(self):
        """Plan 2's kernel_num ablation on the 50x75x50 solver grid."""
        shape = (50, 75, 50)
        chosen = {n: stride_for_kernels(shape, n) for n in (1_000, 10_000, 100_000)}
        self.assertEqual(chosen, {1_000: 7, 10_000: 3, 100_000: 1})
        self.assertEqual([lattice_count(shape, s) for s in (7, 3, 1)], [768, 8424, 187_500])
        with self.assertRaises(ValueError):
            stride_for_kernels(shape, 0)

    def test_state_round_trip(self):
        grid = Grid((8, 9, 7), h=2.0)
        field = random_field(grid, 3, 1.5)
        loaded = LatticeDFRBF.from_state(field.state(), grid)
        self.assertFalse(loaded.weights.requires_grad)
        self.assertTrue(torch.equal(loaded.grid_velocity(), field.grid_velocity()))
        with self.assertRaises(ValueError):
            LatticeDFRBF.from_state(field.state(), Grid((8, 9, 8), h=2.0))

    @unittest.skipUnless(torch.cuda.is_available(), 'TiDFRBF needs CUDA')
    def test_matches_tidfrbf(self):
        """Same kernel as the Stage 1 velocity model's TiDFRBF (WendlandC4), centre for centre."""
        from velocity_common.dfrbf import TiDFRBF
        from velocity_common.rbf import WendlandC4
        grid = Grid((9, 10, 8), h=2.0)
        field = random_field(grid, 2, 2.0, dtype=torch.float32).cuda()
        ti = TiDFRBF(WendlandC4(), field.centers().cpu().numpy(), field.radius, device='cuda', use_spatial_hash=False)
        with torch.no_grad():
            ti.weights.copy_(field.scale * field.weights.reshape(-1, 3))
        p = (torch.rand(300, 3, generator=torch.Generator().manual_seed(2)) * 18).cuda()
        ref = ti(p)
        ours = field(p)
        self.assertLess(float((ours - ref).abs().max() / ref.abs().max()), 1e-5)


class InTheModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture()

    def test_fields_add_the_correction(self):
        fx = self.fx
        bare = fx.flow(TRUE_BETA, fit=False)
        flow = fx.flow(TRUE_BETA, fit=False)
        flow.correction = LatticeDFRBF(fx.grid, 2, dtype=D)
        state = fx.window.initial
        f0, f1 = bare.fields(state), flow.fields(state)
        self.assertTrue(torch.equal(f0['v'], f1['v']))                     # zero weights: the pure vortex model
        flow.correction = random_field(fx.grid, 2, 2.0)
        f2 = flow.fields(state)
        self.assertTrue(torch.allclose(f2['v'] - f2['v_vortex'], flow.correction.grid_velocity()))
        self.assertTrue(torch.allclose(f2['v_vortex'], f0['v']))
        self.assertFalse(torch.allclose(f2['grad'], f0['grad']))

    def fit(self, weight, epochs=6):
        fx = self.fx
        flow = fx.flow(0.0, fit=False)                     # no buoyancy: only v_corr can move the smoke
        flow.correction = LatticeDFRBF(fx.grid, 2, dtype=D)
        history, final = fit_window(flow, fx.window, DT, fx.observe, epochs=epochs, lr=0.1, train_beta=False,
                                    correction_lr=1e-3, correction_weight=weight)
        return flow, history, final

    def test_window_fit_trains_the_correction(self):
        flow, history, final = self.fit(0.0)
        self.assertEqual(history[0]['correction_rms'], 0.0)
        self.assertGreater(history[-1]['correction_rms'], 0.0)
        self.assertLess(final['loss'], history[0]['loss'])               # v_corr explains part of the motion
        self.assertEqual(flow.beta.item(), 0.0)

    def test_penalty_keeps_the_correction_small(self):
        _, free, _ = self.fit(0.0)
        _, heavy, _ = self.fit(1e4)
        # Adam's step does not shrink with the gradient, so the penalised weights jitter at ~lr
        self.assertLess(heavy[-1]['correction_rms'], 0.4 * free[-1]['correction_rms'])
        with self.assertRaises(ValueError):
            self.fit(-1.0, epochs=1)

    def test_nothing_to_train_without_a_trainable_correction(self):
        fx = self.fx
        flow = fx.flow(0.0, fit=False)
        flow.correction = LatticeDFRBF(fx.grid, 2, dtype=D, trainable=False)
        with self.assertRaises(ValueError):
            fit_window(flow, fx.window, DT, fx.observe, epochs=1, lr=0.1, train_beta=False)


class InAChain(unittest.TestCase):
    """One v_corr per window; replay_chain rebuilds the rollout from the saved fields."""

    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture(frames=5, inflow_birth=3)

    def test_per_window_fields_and_replay(self):
        fx = self.fx
        flow = fx.flow(2 * TRUE_BETA)
        made = []

        def make():
            made.append(LatticeDFRBF(fx.grid, 2, dtype=D))
            return made[-1]

        out = fit_chain(flow, fx.window, DT, fx.observe, window_frames=2, epochs=3, lr=0.2, correction='none',
                        make_velocity_correction=make, correction_lr=1e-3, correction_weight=0.1)
        self.assertIsNone(out['error'])
        self.assertEqual(len(made), 3)
        self.assertEqual([w['velocity_correction'] for w in out['windows']], made)
        self.assertIs(flow.correction, made[-1])
        at = out['velocity_corrections']
        self.assertEqual({t: made.index(m) for t, m in at.items()}, {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 2})
        self.assertTrue(all(float(m.weights.abs().max()) > 0 for m in made))
        self.assertTrue(all('correction_rms' in h for w in out['windows'] for h in w['history']))

        windows = [{'start': w['start'], 'frames': w['frames'], 'beta': w['beta']} for w in out['windows']]
        saved = {w['start']: LatticeDFRBF.from_state(w['velocity_correction'].state(), fx.grid)
                 for w in out['windows']}
        replay_flow = fx.flow(TRUE_BETA)
        rep = replay_chain(replay_flow, fx.window, DT, fx.observe, windows, velocity_corrections=saved)
        for t in out['states']:
            self.assertTrue(torch.equal(rep['states'][t].x, out['states'][t].x), t)
            self.assertTrue(torch.equal(rep['states'][t].gamma, out['states'][t].gamma), t)
        # The saved velocity of each frame uses that frame's own window field.
        for t, state in out['states'].items():
            with use_correction(flow, at[t]), use_correction(replay_flow, rep['velocity_corrections'][t]):
                self.assertTrue(torch.equal(flow.fields(state)['v'], replay_flow.fields(state)['v']), t)
        self.assertIs(flow.correction, made[-1])                         # use_correction restores it
        # Without the fields the replay differs: they matter.
        bare = replay_chain(fx.flow(TRUE_BETA), fx.window, DT, fx.observe, windows)
        self.assertFalse(torch.allclose(bare['states'][5].x, out['states'][5].x))


if __name__ == '__main__':
    unittest.main()
