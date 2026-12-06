"""Calibrate rho_scale for the Stage 2 trainer's own density splat against ScalarSyn GT.

analysis/calibrate_rho_scale.py calibrated 1.3e7 for Stage 1's splat (blurred by 3 cells).
The trainer splats each Gaussian's mass with a one-cell kernel (VortexFlow.density_grid), so
its scale differs. The baroclinic torque on a particle is beta * V * grad(rho) x e_up with
V = mass / rho, which is invariant to rho_scale, so the fitted beta scales as 1 / rho_scale.
The relevant calibration is therefore the gradient one: the least-squares s with
s * grad(rho_splat) ~ grad(rho_gt); the value-based fit is reported alongside.

    uv run --no-sync python -m analysis.stage2_rho_scale --baseline log/... --data-dir data/smoke/scalarsyn
Writes ref/results/stage2_rho_scale.json.
"""

import math


def ls_scale(a, b):
    """s minimising ||s a - b||, with the fit's correlation and relative error."""
    a, b = a.flatten().double(), b.flatten().double()
    s = float((a * b).sum() / (a * a).sum())
    corr = float(((a - a.mean()) * (b - b.mean())).sum() / ((a - a.mean()).norm() * (b - b.mean()).norm()))
    rel = float((s * a - b).norm() / b.norm())
    return s, corr, rel


def main():
    import argparse
    import json
    from pathlib import Path

    from utils.security import harden_runtime
    harden_runtime()

    import torch

    from analysis.stage2_scalarsyn import load_frames
    from vortex_gaussians import VortexFlow
    from vortex_gaussians.splat import grid_gradient
    from vortex_gaussians.train_vortex import load_scalarsyn

    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--gt-dir', type=Path, default=Path('gt/scalarsyn'))
    p.add_argument('--frames', type=int, nargs='+', default=[0])
    p.add_argument('--grid-scale', type=int, default=2)
    p.add_argument('--current', type=float, default=1.3e7, help='rho_scale the trainer uses now')
    p.add_argument('--out', type=Path, default=Path('ref/results/stage2_rho_scale.json'))
    args = p.parse_args()

    report = {'baseline': str(args.baseline), 'current_rho_scale': args.current, 'frames': {}}
    for frame in args.frames:
        setup = load_scalarsyn(args.baseline, args.data_dir, frame, 1, grid_scale=args.grid_scale,
                               rho_scale=1.0, inflow=False, max_cameras=1)
        grid = setup.grid
        flow = VortexFlow(grid, 'free', device=setup.device)
        with torch.no_grad():
            splat = flow.density_grid(setup.window.initial)                 # mass splat, rho_scale = 1
        frames, layout = load_frames(args.gt_dir, [frame], tuple(setup.lengths), args.grid_scale, setup.device)
        gt = frames[frame][1].to(splat)
        s_val, c_val, r_val = ls_scale(splat, gt)
        s_grad, c_grad, r_grad = ls_scale(grid_gradient(splat, grid), grid_gradient(gt, grid))
        report['frames'][frame] = {
            'value_fit': {'rho_scale': s_val, 'correlation': c_val, 'relative_error': r_val},
            'gradient_fit': {'rho_scale': s_grad, 'correlation': c_grad, 'relative_error': r_grad},
            'total_mass_ratio_gt_over_splat': float(gt.sum() / splat.sum()),
            'beta_factor_vs_current': s_grad / args.current,
        }
        print(f'frame {frame}: value fit {s_val:.3e} (corr {c_val:.2f}), gradient fit {s_grad:.3e} '
              f'(corr {c_grad:.2f}); fitted beta at {args.current:.2e} corresponds to beta x '
              f'{args.current / s_grad:.2f} at the gradient-calibrated scale')
        if not all(map(math.isfinite, (s_val, s_grad))):
            raise RuntimeError('Non-finite calibration')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
