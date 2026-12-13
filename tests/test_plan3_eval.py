"""Plan 3 velocity evaluation: visualize.py's metrics on any velocity, Stage 2 grids sampled at its points."""

import numpy as np
import pytest
import torch

from analysis.plan3_velocity_eval import (frame_metrics, grid_points, read_metrics_txt, reproduces,
                                          sample_stage2, stage2_frames, window_means)

SHAPE = (6, 5, 6)            # (Nx, Ny, Nz); Nx == Nz as in ScalarSyn (see frame_metrics)


def to_flat(vol_zyx):
    """(z, y, x, 3) -> [Nx*Ny*Nz, 3] in grid_points order."""
    return np.swapaxes(vol_zyx, 0, 2).reshape(-1, 3)


def gt_fields(seed=0):
    rng = np.random.default_rng(seed)
    nx, ny, nz = SHAPE
    vel = rng.normal(size=(nz, ny, nx, 3))
    dens = np.zeros((nz, ny, nx, 1))
    dens[1:-1, 1:-1, 1:-1] = rng.uniform(0.1, 1.0, size=(nz - 2, ny - 2, nx - 2, 1))
    return vel, dens


class TestFrameMetrics:
    def test_gt_round_trip(self):
        """Plan 3 test 5: GT fed through the evaluation scores perfectly."""
        vel, dens = gt_fields()
        m = frame_metrics(to_flat(vel), SHAPE, vel, dens)
        assert m['mse'] == pytest.approx(0, abs=1e-12)
        assert m['vor_mse'] == pytest.approx(0, abs=1e-12)
        assert m['relative_l2'] == pytest.approx(0, abs=1e-12)
        assert m['cosine'] == pytest.approx(1) and m['cosine_w'] == pytest.approx(1)
        assert m['div'] == pytest.approx(m['gt_div'])
        assert m['cells'] == 4 * 3 * 4

    def test_matches_direct_definitions(self):
        vel, dens = gt_fields(0)
        est, _ = gt_fields(1)
        m = frame_metrics(to_flat(est), SHAPE, vel, dens)
        mask = dens[..., 0] > 0
        a, b = est[mask], vel[mask]
        assert m['mse'] == pytest.approx(np.mean((a - b) ** 2))
        cos = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        assert m['cosine'] == pytest.approx(np.mean(cos))
        assert m['relative_l2'] == pytest.approx(np.linalg.norm(a - b) / np.linalg.norm(b))
        w = dens[..., 0][mask]
        assert m['mse_w'] == pytest.approx(np.sum(w * np.mean((a - b) ** 2, 1)) / w.sum())

    def test_axis_order_matters(self):
        """A transposed estimate is not mistaken for the GT."""
        vel, dens = gt_fields()
        wrong = vel.reshape(-1, 3)              # (z, y, x) order instead of (x, y, z)
        assert frame_metrics(wrong, SHAPE, vel, dens)['mse'] > 0.1

    def test_zero_velocity(self):
        vel, dens = gt_fields()
        m = frame_metrics(np.zeros((np.prod(SHAPE), 3)), SHAPE, vel, dens)
        assert m['mse'] == pytest.approx(np.mean(vel[dens[..., 0] > 0] ** 2))
        assert np.isnan(m['cosine']) and m['relative_l2'] == pytest.approx(1)


class TestStage2Sampling:
    A = torch.tensor([[0.3, -0.1, 0.2], [0.05, 0.0, -0.2], [-0.3, 0.1, -0.3]])   # divergence-free (x, z spacing equal)
    c = torch.tensor([0.5, -1.0, 0.25])

    def linear_grid(self, shape, h, origin):
        axes = [origin + torch.arange(n, dtype=torch.float32) * h for n in shape]
        s = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1)
        return s @ self.A.T + self.c

    def test_linear_field_inside(self):
        field = self.linear_grid((5, 6, 5), 2.0, 1.0)            # nodes at 1, 3, ..., 9 (11 in y)
        p = torch.tensor([[1.0, 1.0, 1.0], [2.3, 4.7, 8.1], [9.0, 11.0, 9.0], [5.5, 6.25, 3.3]])
        assert torch.allclose(sample_stage2(field, 2.0, 1.0, p), p @ self.A.T + self.c, atol=1e-5)

    def test_border_clamp(self):
        field = self.linear_grid((5, 6, 5), 2.0, 1.0)
        p = torch.tensor([[0.0, 4.0, 5.0], [10.0, 4.0, 5.0]])
        clamped = torch.tensor([[1.0, 4.0, 5.0], [9.0, 4.0, 5.0]])
        assert torch.allclose(sample_stage2(field, 2.0, 1.0, p), clamped @ self.A.T + self.c, atol=1e-5)

    def test_scores_gt_on_visualize_points(self):
        """A Stage 2 grid of a linear field scores zero against GT built at visualize.py's points."""
        lengths = (12, 10, 12)
        pts = grid_points(lengths)
        gt_flat = (pts @ self.A.T + self.c).numpy().astype(np.float64)
        vel = np.swapaxes(gt_flat.reshape(*lengths, 3), 0, 2)    # stored as (z, y, x, 3)
        nx, ny, nz = lengths
        dens = np.zeros((nz, ny, nx, 1))
        dens[2:-2, 2:-2, 2:-2] = 1.0                             # away from the clamped border
        field = self.linear_grid((6, 5, 6), 2.0, 1.0)            # nodes 1..11 (1..9 in y)
        est = sample_stage2(field, 2.0, 1.0, pts).numpy()
        m = frame_metrics(est, lengths, vel, dens)
        assert m['mse'] < 1e-10 and m['cosine'] == pytest.approx(1)


def test_stage2_frames_adds_start():
    v = {1: torch.ones(2, 2, 2, 3), 2: torch.ones(2, 2, 2, 3)}
    frames = stage2_frames({'velocity': v, 'initial_velocity': torch.zeros(2, 2, 2, 3)})
    assert list(frames) == [0, 1, 2] and float(frames[0].abs().sum()) == 0
    assert list(stage2_frames({'velocity': v})) == [1, 2]


def test_stage2_frames_vortex_part():
    """Fits with a correction field also save the vortex velocity alone; part='vortex' scores it."""
    total = {1: torch.ones(2, 2, 2, 3), 2: torch.ones(2, 2, 2, 3)}
    vortex = {1: torch.full((2, 2, 2, 3), 0.5), 2: torch.full((2, 2, 2, 3), 0.5)}
    saved = {'velocity': total, 'initial_velocity': torch.zeros(2, 2, 2, 3),
             'velocity_vortex': vortex, 'initial_velocity_vortex': torch.full((2, 2, 2, 3), -1.0)}
    frames = stage2_frames(saved, 'vortex')
    assert list(frames) == [0, 1, 2]
    assert float(frames[0].mean()) == -1.0 and float(frames[2].mean()) == 0.5
    assert float(stage2_frames(saved)[2].mean()) == 1.0
    with pytest.raises(KeyError):
        stage2_frames({'velocity': total}, 'vortex')


def test_read_metrics_txt_and_reproduces(tmp_path):
    p = tmp_path / 'metrics.txt'
    p.write_text('PSNR 30\n=== Velocity Field Evaluation Metrics ===\n'
                 'mean div: 0.000102, mean vel mse: 0.093985, mean cosine similarity: 0.497444, '
                 'mean vor mse: 0.018306, mean gt div: 0.000000\n')
    ref = read_metrics_txt(p)
    assert ref == {'div': 0.000102, 'mse': 0.093985, 'cosine': 0.497444, 'vor_mse': 0.018306, 'gt_div': 0.0}
    ours = {'div': 0.0001023, 'mse': 0.0939852, 'cosine': 0.4974441, 'vor_mse': 0.0183064, 'gt_div': 2e-7}
    assert reproduces(ours, ref)
    assert not reproduces({**ours, 'mse': 0.0941}, ref)
    assert not reproduces({**ours, 'cosine': None}, ref)


def test_window_means():
    rows = [{'frame': t, 'stage2': {'mse': float(t), 'cosine': 0.5}} for t in range(0, 6)]
    out = window_means(rows, [(0, 3), (3, 2)], 'stage2')
    assert out[0]['frames'] == [1, 3] and out[0]['mse'] == pytest.approx(2.0)
    assert out[1]['frames'] == [4, 5] and out[1]['mse'] == pytest.approx(4.5)


def test_cli_end_to_end(tmp_path, monkeypatch):
    """Fake Stage 1 run + Stage 2 fit: the CLI scores both, checks metrics.txt and writes JSON/MD."""
    import json
    import sys

    import analysis.plan3_velocity_eval as mod

    monkeypatch.setenv('TORCH_FORCE_WEIGHTS_ONLY_LOAD', '1')      # restored after the test
    lengths = (12, 10, 12)
    nx, ny, nz = lengths
    pts = grid_points(lengths)
    A, c = TestStage2Sampling.A, TestStage2Sampling.c
    gt_flat = (pts @ A.T + c).numpy().astype(np.float64)
    vel = np.swapaxes(gt_flat.reshape(*lengths, 3), 0, 2)
    dens = np.zeros((nz, ny, nx, 1))
    dens[2:-2, 2:-2, 2:-2] = 1.0
    gt_dir, data, run, fit = (tmp_path / n for n in ('gt', 'data', 'run', 'fit'))
    for d in (gt_dir, data, run / 'frame_velocities', fit):
        d.mkdir(parents=True)
    for t in range(3):                                            # frame_num 4 -> frames 0..2
        np.savez(gt_dir / f'velocity_{t:04d}.npz', vel)
        np.savez(gt_dir / f'density_{t:04d}.npz', dens)
        (run / 'frame_velocities' / f'frame_{t:03d}_velocity.pth').write_bytes(b'')
    (data / 'info.json').write_text(json.dumps({'train_videos': [{'frame_num': 4}]}))
    (run / 'args.json').write_text(json.dumps({
        'Nx': nx, 'Ny': ny, 'Nz': nz, 'gt_prefix': f'{gt_dir}/density_', 'gt_ext': '.npz',
        'gt_prefix_vel': f'{gt_dir}/velocity_', 'gt_ext_vel': '.npz', 'datadir': str(data)}))
    (run / 'metrics.txt').write_text('mean div: 0.000000, mean vel mse: 0.000000, mean cosine similarity: '
                                     '1.000000, mean vor mse: 0.000000, mean gt div: 0.000000\n')
    # Stage 1 stand-in returns the GT itself, so it must reproduce the perfect metrics.txt.
    monkeypatch.setattr(mod, 'stage1_velocity', lambda path, points, device: torch.from_numpy(gt_flat).float())
    field = TestStage2Sampling().linear_grid((6, 5, 6), 2.0, 1.0)
    torch.save({'grid_shape': (6, 5, 6), 'h': 2.0, 'origin': 1.0, 'fit_frames': 2, 'windows': [(0, 1), (1, 1)],
                'velocity': {1: field, 2: torch.zeros_like(field)}, 'initial_velocity': field},
               fit / 'velocity_grids.pt')
    (fit / 'fit.json').write_text(json.dumps({'baseline': str(run), 'start': 0, 'final': {'beta': 0.005}}))
    out = tmp_path / 'eval.json'
    monkeypatch.setattr(sys, 'argv', ['plan3', str(fit), '--device', 'cpu', '--out', str(out)])
    mod.main()

    res = json.loads(out.read_text())
    s1 = res['stage1'][str(run)]
    assert s1['reproduces_metrics_txt'] is True and s1['mean']['mse'] < 1e-10
    e = res['fits'][0]
    assert e['frames'] == [0, 1, 2]
    rows = {r['frame']: r for r in e['per_frame']}
    assert rows[0]['stage2']['mse'] < 1e-10 and rows[1]['stage2']['mse'] < 1e-10
    assert rows[2]['stage2']['mse'] == pytest.approx(rows[2]['zero']['mse'])
    assert [w['frames'] for w in e['windows']['stage2']] == [[1, 1], [2, 2]]
    assert out.with_suffix('.md').read_text().count('| yes |') == 1


def test_forecast_block_averages_only_frames_after_the_fit():
    from analysis.plan3_velocity_eval import forecast_block

    def m(v):
        return {k: v for k in ('mse', 'cosine', 'vor_mse', 'div', 'gt_div', 'relative_l2', 'mse_w', 'cosine_w')}
    rows = [{'frame': t, 'stage2': m(t), 'stage1': m(10 * t), 'zero': m(1.0),
             **({'stage1_hold': m(100.0)} if t > 2 else {})} for t in range(5)]
    f = forecast_block(rows, 2)
    assert f['frames'] == [3, 4]
    assert f['stage2']['mse'] == 3.5 and f['stage1']['mse'] == 35.0 and f['stage1_hold']['mse'] == 100.0
    assert forecast_block(rows, 4) is None
