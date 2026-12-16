"""Validate velocity recovery from a single ScalarSyn reference velocity volume."""
from utils.security import harden_runtime

harden_runtime()

import argparse
import json
from pathlib import Path

import torch

from analysis.stage1_gt_fit import (
    gt_velocity_path,
    curl_from_grad,
    downsample,
    grad_v,
    load_gt_velocity,
    resolve_velocity_layout,
    staggered_to_centered,
)
from vortex_gaussians import BOUNDARIES, Grid, SpectralPoisson


def velocity_metrics(reference, recovered):
    """Compare nonzero reference velocities, including a zero estimate."""
    ref_norm, rec_norm = reference.norm(), recovered.norm()
    dot = (reference * recovered).sum()
    return {
        'relative_l2': float((recovered - reference).norm() / ref_norm),
        'cosine': float(dot / (ref_norm * rec_norm)) if rec_norm > 0 else None,
    }


def plot_slice(reference, recovered, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    z = reference.shape[2] // 2
    ref = reference[:, :, z, 1].T
    rec = recovered[:, :, z, 1].T
    error = (rec - ref).abs()
    limit = max(float(ref.abs().max()), float(rec.abs().max()), 1e-12)
    fig = Figure(figsize=(10, 4), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    for ax, data, title in zip(axes[:2], (ref, rec), ('Reference', 'Recovered')):
        signed = ax.imshow(data.numpy(), origin='lower', cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set_title(title)
    absolute = axes[2].imshow(error.numpy(), origin='lower', cmap='magma', vmin=0)
    axes[2].set_title('Absolute error')
    fig.colorbar(signed, ax=list(axes[:2]), shrink=0.8)
    fig.colorbar(absolute, ax=axes[2], shrink=0.8)
    for ax in axes:
        ax.set(xlabel='x grid index', ylabel='y grid index')
    fig.suptitle(f'Vertical velocity at z index {z}')
    fig.savefig(path, dpi=150)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gt-dir', type=Path, default=Path('gt/scalarsyn'))
    parser.add_argument('--frame', type=int, default=8)
    parser.add_argument('--grid', type=int, nargs=3, default=(100, 150, 100),
                        metavar=('NX', 'NY', 'NZ'), help='Full-resolution crop in x, y, z order')
    parser.add_argument('--grid-scale', type=int, default=2, help='Integer downsampling factor')
    parser.add_argument('--border', type=int, default=2,
                        help='Number of cells omitted from each face when scoring')
    parser.add_argument('--boundary', choices=BOUNDARIES, default='free')
    parser.add_argument('--out', type=Path, default=Path('results/stage2_poisson_roundtrip.json'))
    args = parser.parse_args()

    if args.frame < 0 or args.grid_scale < 1 or args.border < 0:
        parser.error('Use a nonnegative frame and border and a positive grid scale.')
    if min(args.grid) < 7 or min(args.grid) // args.grid_scale <= max(1, 2 * args.border):
        parser.error('The crop must support layout detection and leave an interior after downsampling.')
    try:
        path = gt_velocity_path(args.gt_dir, args.frame)
        raw = load_gt_velocity(args.gt_dir, args.frame, args.grid).float()
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    if not torch.isfinite(raw).all() or not raw.any():
        parser.error(f'{path} must contain finite, nonzero velocities. Try a developed plume frame.')
    order, layout, layout_scores = resolve_velocity_layout([raw], 'cpu')
    velocity = raw if order == 'xyz' else raw.flip(-1)
    if layout == 'staggered':
        velocity = staggered_to_centered(velocity)
    velocity = downsample(velocity, args.grid_scale)
    grid = Grid(tuple(velocity.shape[:3]), h=float(args.grid_scale))
    omega = curl_from_grad(grad_v(velocity, grid.h))
    solver = SpectralPoisson(grid, boundary=args.boundary, dtype=velocity.dtype)
    recovered, gradient = solver.velocity(omega)
    divergence = gradient.diagonal(dim1=-2, dim2=-1).sum(-1)
    interior = (slice(args.border, -args.border or None),) * 3
    ref, est = velocity[interior], recovered[interior]
    ref_mean, est_mean = ref.mean(dim=(0, 1, 2)), est.mean(dim=(0, 1, 2))
    ref_centered, est_centered = ref - ref_mean, est - est_mean
    if not ref_centered.any():
        parser.error('Interior reference velocity has no variation after removing its mean.')

    report = {
        'input': str(path),
        'frame': args.frame,
        'grid': grid.shape,
        'cell_spacing_gt_units': grid.h,
        'boundary': args.boundary,
        'scoring_border': args.border,
        'velocity_component_order': order,
        'velocity_layout': layout,
        'layout_divergence_scores': layout_scores,
        'raw_velocity': velocity_metrics(ref, est),
        'mean_removed_velocity': velocity_metrics(ref_centered, est_centered),
        'reference_mean_velocity': ref_mean.tolist(),
        'recovered_mean_velocity': est_mean.tolist(),
        'max_spectral_divergence': float(divergence.abs().max()),
        'vorticity_projection_residual': solver.last_projection_residual,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure = args.out.with_name(args.out.stem + '_slice.png')
    plot_slice(velocity, recovered, figure)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))
    print(f'Wrote {args.out} and {figure}')


if __name__ == '__main__':
    main()
