"""Plan 1, section 2.3 check: splatted Gaussian density vs GT density, and the rho_scale
that puts splatted density in GT units (so beta from analysis/stage1_gt_fit.py applies).

Uses a trained frame Gaussian state saved by a training run
(<run>/frame_gaussians/frame_XXX_gaussian.pth) and the GT density of the same frame,
average-pooled to the training grid the same way as the GT fit.

Run from the repo root:
    uv run --no-sync python -m analysis.calibrate_rho_scale --run log/<run dir> [--frame 0]
"""

from utils.security import harden_runtime
harden_runtime()

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from utils.splat_grid import gaussian_blur3d, gaussian_mass, splat_density
from velocity_common.coordinate_transform import CoordinateTransform


def coord_transform(datadir, scene_scale, device):
    """Same construction as velocity_training/train.py (_setup_velocity_models...)."""
    meta = json.loads((Path(datadir) / 'info.json').read_text())
    voxel_tran = np.float32(meta['voxel_matrix'])
    voxel_tran = np.stack([voxel_tran[:, 2], voxel_tran[:, 1], voxel_tran[:, 0], voxel_tran[:, 3]], axis=1)
    voxel_scale = np.broadcast_to(meta['voxel_scale'], [3]) * scene_scale
    voxel_tran[:3, 3] *= scene_scale
    return CoordinateTransform(voxel_tran, voxel_scale, device)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True, help='training run directory with frame_gaussians/')
    p.add_argument('--frame', type=int, default=0)
    p.add_argument('--datadir', default='data/smoke/scalarsyn')
    p.add_argument('--gt_prefix', default='gt/scalarsyn/density_')
    p.add_argument('--grid', type=int, nargs=3, default=[100, 150, 100])
    p.add_argument('--scale', type=int, default=2)
    p.add_argument('--scene_scale', type=float, default=1.0)
    p.add_argument('--blur', type=float, default=3.0, help='blur of both fields, training-grid cells')
    args = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    state, _ = torch.load(Path(args.run) / 'frame_gaussians' / f'frame_{args.frame:03d}_gaussian.pth',
                          map_location=device, weights_only=True)
    xyz_world, scaling_raw, opacity_raw = state[1].detach(), state[6].detach(), state[8].detach()
    ct = coord_transform(args.datadir, args.scene_scale, device)
    lengths = torch.tensor(args.grid, dtype=torch.float32, device=device)
    xyz_sim = ct.world2smoke(xyz_world.float()) * lengths
    mass = gaussian_mass(torch.sigmoid(opacity_raw.float()), torch.exp(scaling_raw.float()))
    s = args.scale
    grid_shape = tuple(n // s for n in args.grid)
    rho_splat = splat_density(xyz_sim, mass, grid_shape, lengths, blur_sigma=args.blur).double()

    nx, ny, nz = args.grid
    gt = np.load(f'{args.gt_prefix}{args.frame:04d}.npz')['arr_0'][:nz, :ny, :nx, 0].transpose(2, 1, 0)
    gt = torch.from_numpy(np.ascontiguousarray(gt)).to(device).double()
    rho_gt = gaussian_blur3d(F.avg_pool3d(gt[None, None], s)[0, 0], args.blur)   # same smoothing as the splat

    a, b = rho_splat.reshape(-1), rho_gt.reshape(-1)
    corr = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    c = float((a @ b) / (a @ a))                       # least squares through the origin
    rel_err = float((c * a - b).norm() / b.norm())
    grads = lambda r: torch.stack([torch.gradient(r, dim=d)[0] for d in range(3)], -1).reshape(-1)
    ga, gb = grads(c * rho_splat), grads(rho_gt)
    grad_corr = float(torch.corrcoef(torch.stack([ga, gb]))[0, 1])
    # Fitting beta with splatted gradients instead of GT ones scales it by roughly this slope.
    beta_attenuation = float((ga @ gb) / (ga @ ga))
    com = lambda r: [float((r * g).sum() / r.sum()) for g in torch.meshgrid(
        *[torch.arange(n, device=device, dtype=r.dtype) for n in r.shape], indexing='ij')]
    result = {
        'run': args.run, 'frame': args.frame, 'gaussians': int(xyz_sim.shape[0]),
        'inside_domain_fraction': float(((xyz_sim >= 0) & (xyz_sim <= lengths)).all(-1).float().mean()),
        'correlation': corr, 'rho_scale': c, 'relative_error_after_scaling': rel_err,
        'grad_rho_correlation': grad_corr, 'expected_beta_attenuation': beta_attenuation,
        'centre_of_mass_splat': com(rho_splat), 'centre_of_mass_gt': com(rho_gt),
        'grid': list(grid_shape), 'blur_cells': args.blur,
    }
    print(json.dumps(result, indent=2))
    out = Path('ref/results/rho_scale_calibration.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
