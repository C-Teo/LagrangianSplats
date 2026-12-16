"""Biplume support: GT velocity file names and baselines without inflow."""

import numpy as np
import pytest

from analysis.stage1_gt_fit import gt_velocity_path, load_gt_velocity
from vortex_gaussians.train_vortex import baseline_has_inflow


def write_velocity(path, shape=(3, 4, 2)):
    nz, ny, nx = shape
    v = np.arange(nz * ny * nx * 3, dtype=np.float32).reshape(nz, ny, nx, 3)
    np.savez(path, v)
    return v


@pytest.mark.parametrize('name', ['velocity_', 'velocityGrid_'])
def test_gt_velocity_either_file_name(tmp_path, name):
    stored = write_velocity(tmp_path / f'{name}0007.npz')
    assert gt_velocity_path(tmp_path, 7) == tmp_path / f'{name}0007.npz'
    v = load_gt_velocity(tmp_path, 7, (2, 4, 3))           # crop (nx, ny, nz), stored (z, y, x)
    assert tuple(v.shape) == (2, 4, 3, 3)
    assert np.array_equal(v.numpy(), stored.transpose(2, 1, 0, 3))


def test_gt_velocity_missing_or_ambiguous(tmp_path):
    with pytest.raises(FileNotFoundError, match='found 0'):
        gt_velocity_path(tmp_path, 0)
    write_velocity(tmp_path / 'velocity_0000.npz')
    write_velocity(tmp_path / 'velocityGrid_0000.npz')
    with pytest.raises(FileNotFoundError, match='found 2'):
        gt_velocity_path(tmp_path, 0)


def test_baseline_has_inflow():
    assert baseline_has_inflow({'inflow_ratio': 0.1})          # ScalarSyn
    assert not baseline_has_inflow({'inflow_ratio': 0.0})      # Biplume
    assert baseline_has_inflow({})                             # older runs: the config default


def test_frame_terms_y_keep_restricts_the_mask():
    import torch
    from analysis.stage1_gt_fit import frame_terms
    torch.manual_seed(0)
    shape = (12, 20, 12)
    rho0, rho1 = torch.rand(shape, dtype=torch.float64), torch.rand(shape, dtype=torch.float64)
    v0, v1 = (0.1 * torch.randn(*shape, 3, dtype=torch.float64) for _ in range(2))
    full = frame_terms(rho0, v0, rho1, v1, 1.0, 1.0, 1.0, 0.0, 0.0, 2)
    band = frame_terms(rho0, v0, rho1, v1, 1.0, 1.0, 1.0, 0.0, 0.0, 2, y_keep=(6, 12))
    # rho > 0 everywhere, so the mask is the interior: 8 x 16 x 8 cells, of which y 6..11 is 6 rows
    assert full['mask_n'] == 8 * 16 * 8
    assert band['mask_n'] == 8 * 6 * 8
    assert band['B'].shape[0] == band['mask_n']
