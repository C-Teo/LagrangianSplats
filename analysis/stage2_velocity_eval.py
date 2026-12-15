"""Score Stage 2 rollout velocities against the scene's GT, next to Stage 1 on the same footing.

Each Stage 2 fit (vortex_gaussians.train_vortex --out DIR) saves DIR/velocity_grids.pt: the
rollout velocity on the solver grid (GT downsampled by grid_scale, node i at fine-cell
coordinate (i + 1/2) * h) for every observed frame of its window. This script scores, on that
grid and those frames:

  stage2       the saved rollout velocity
  stage1       the baseline run's per-frame velocity model (frame_velocities/), sampled at
               the same points on the CPU
  zero         zero velocity (MSE floor = mean |v_gt|^2 on the mask)
  persistence  the GT velocity at the window's start frame, held fixed. C1 fits start from
               this flow, so they only add value where they beat it.
  stage1_hold  (predicted frames only) Stage 1's velocity at the last fitted frame, held fixed:
               the no-dynamics forecast available from Stage 1.

Fits run with --predict save 'fit_frames'; frames after start + fit_frames are reported
separately as 'predicted' (the rollout never saw their images).

GT velocity is centred (staggered -> cell centres) and average-pooled like the solver grid.
Metrics follow velocity_evaluation/visualize.py: on cells with GT density > 0, MSE over
components and the mean per-point cosine (points with both norms > 1e-10); relative L2 too.
Absolute values are not comparable with metrics.txt (different grid, centred GT, fewer frames),
but rows here are comparable with each other.

    uv run --no-sync python -m analysis.stage2_velocity_eval results/stage2_oracle_c1 ...
Writes results/stage2_velocity_eval.json and .md.
"""

from __future__ import annotations

import torch


def masked_metrics(estimate, truth, mask, weight=None):
    """MSE, mean per-point cosine and relative L2 of [X,Y,Z,3] fields on a boolean [X,Y,Z] mask.

    weight: optional nonnegative [X,Y,Z] field (e.g. the GT density); adds 'mse_w' and
    'cosine_w', the same averages weighted per cell, which emphasise where the smoke is dense
    (and visible to the cameras) over faint edge cells."""
    a, b = estimate[mask].double(), truth[mask].double()
    na, nb = a.norm(dim=-1), b.norm(dim=-1)
    valid = (na > 1e-10) & (nb > 1e-10)
    cos = (a * b).sum(-1)[valid] / (na * nb)[valid]
    cosine = float(cos.mean()) if valid.any() else None
    out = {'mse': float((a - b).square().mean()), 'cosine': cosine,
           'relative_l2': float((a - b).norm() / b.norm().clamp_min(1e-12)), 'cells': int(mask.sum())}
    if weight is not None:
        w = weight[mask].double().clamp_min(0)
        if w.sum() <= 0:
            raise ValueError('Weights vanish on the mask')
        out['mse_w'] = float((w * (a - b).square().mean(-1)).sum() / w.sum())
        wv = w[valid]
        out['cosine_w'] = float((wv * cos).sum() / wv.sum()) if valid.any() and wv.sum() > 0 else None
    return out


def node_points(shape, h):
    """Fine-cell coordinates of the solver nodes (cell centres of the pooled grid), [X*Y*Z, 3]."""
    axes = [(torch.arange(n, dtype=torch.float32) + 0.5) * h for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)


def gt_velocity_dir(cfg, run, requested=None):
    """GT velocity directory of a Stage 1 run's scene, from its args.json (cfg).

    Scenes without GT velocity (ScalarReal: gt_prefix_vel None) cannot be scored and exit with a
    clear message. An explicit `requested` directory must be the scene's own, so a fit is never
    scored against another scene's GT."""
    from pathlib import Path
    prefix = cfg.get('gt_prefix_vel')
    if not prefix:
        raise SystemExit(f"{run}: scene {cfg.get('datadir')} has no GT velocity (gt_prefix_vel is unset), "
                         f"so velocity cannot be scored; use analysis.plan3_image_eval for image metrics")
    scene_dir = Path(prefix).parent
    if requested is not None and Path(requested).resolve() != scene_dir.resolve():
        raise SystemExit(f'{run}: --gt-dir {requested} is not this scene\'s GT ({scene_dir})')
    return scene_dir


def summarise(rows):
    keys = [k for k in ('mse', 'cosine', 'relative_l2', 'mse_w', 'cosine_w') if k in rows[0]]
    mean = lambda vals: sum(vals) / len(vals) if vals else None
    return {k: mean([r[k] for r in rows if r[k] is not None]) for k in keys}


def main():
    import argparse
    import json
    from pathlib import Path

    from utils.security import harden_runtime
    harden_runtime()

    from analysis.stage2_scalarsyn import load_frames

    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('fits', type=Path, nargs='+', help='Stage 2 output dirs with fit.json and velocity_grids.pt')
    p.add_argument('--gt-dir', type=Path, default=None,
                   help="GT directory (default: from the baseline's args.json; must match it)")
    p.add_argument('--out', type=Path, default=Path('results/stage2_velocity_eval.json'))
    args = p.parse_args()

    from velocity_common.dfrbf import TiDFRBF
    stage1_cache, gt_cache, results, gt_dirs = {}, {}, [], set()
    gt_dir = None

    def gt(frame, lengths, scale):
        key = (gt_dir, frame, lengths, scale)
        if key not in gt_cache:
            data, _ = load_frames(gt_dir, [frame], lengths, scale, 'cpu')
            gt_cache[key] = data[frame]
        return gt_cache[key]

    def stage1(run, frame, shape, h):
        key = (run, frame)
        if key not in stage1_cache:
            path = Path(run) / 'frame_velocities' / f'frame_{frame:03d}_velocity.pth'
            model = TiDFRBF.load(str(path), device='cpu')     # our own run output
            with torch.no_grad():
                pts = node_points(shape, h)
                v = torch.cat([model(pts[i:i + 65536]) for i in range(0, len(pts), 65536)])
            stage1_cache[key] = v.view(*shape, 3)
        return stage1_cache[key]

    for fit in args.fits:
        info = json.loads((fit / 'fit.json').read_text())
        saved = torch.load(fit / 'velocity_grids.pt', map_location='cpu', weights_only=True)
        shape, h = tuple(saved['grid_shape']), float(saved['h'])
        baseline = info['baseline']
        cfg = json.loads((Path(baseline) / 'args.json').read_text())
        gt_dir = gt_velocity_dir(cfg, fit, args.gt_dir)
        gt_dirs.add(str(gt_dir))
        lengths = tuple(int(cfg[k]) for k in ('Nx', 'Ny', 'Nz'))
        scale = round(lengths[0] / shape[0])
        start = int(info['start'])
        v_start, _ = gt(start, lengths, scale)
        fit_end = start + int(saved.get('fit_frames', len(saved['velocity'])))
        per_frame = []
        for frame, v2 in sorted(saved['velocity'].items()):
            v_gt, rho = gt(int(frame), lengths, scale)
            mask = rho > 0
            row = {'frame': int(frame), 'predicted': int(frame) > fit_end}
            candidates = [('stage2', v2.float()), ('stage1', stage1(baseline, int(frame), shape, h)),
                          ('zero', torch.zeros_like(v_gt)), ('persistence', v_start)]
            if row['predicted']:
                candidates.append(('stage1_hold', stage1(baseline, fit_end, shape, h)))
            for name, est in candidates:
                row[name] = masked_metrics(est, v_gt, mask, weight=rho)
            per_frame.append(row)
            print(f"{fit.name} frame {frame}: " + '  '.join(
                f"{n} mse {row[n]['mse']:.4f} cos {row[n]['cosine'] or 0:.3f}" for n in ('stage2', 'stage1', 'persistence')))
        initial_frame = None
        if 'initial_velocity' in saved:          # the rollout's start-frame flow (learned with item D)
            v_gt0, rho0 = gt(start, lengths, scale)
            initial_frame = {'stage2': masked_metrics(saved['initial_velocity'].float(), v_gt0, rho0 > 0, rho0),
                             'stage1': masked_metrics(stage1(baseline, start, shape, h), v_gt0, rho0 > 0, rho0)}
        entry = {
            'fit': str(fit), 'baseline': baseline, 'start': start, 'frames': len(per_frame),
            'init_circulation': info.get('init_circulation') or 'zero', 'forcing': info.get('forcing') or 'splat',
            'boundary': info.get('boundary'), 'beta': info.get('final', {}).get('beta'),
            'fit_frames': fit_end - start, 'learn_initial': bool(info.get('learn_initial')),
            'initial_frame': initial_frame,
            'mean': {n: summarise([r[n] for r in per_frame if not r['predicted']])
                     for n in ('stage2', 'stage1', 'zero', 'persistence')},
            'mean_predicted': {n: summarise([r[n] for r in per_frame if r['predicted']])
                               for n in ('stage2', 'stage1', 'zero', 'persistence', 'stage1_hold')}
            if any(r['predicted'] for r in per_frame) else None,
            'per_frame': per_frame,
        }
        results.append(entry)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'gt_dir': ', '.join(sorted(gt_dirs)), 'fits': results}, indent=2, allow_nan=False) + '\n')

    lines = ['# Stage 2 velocity vs GT', '',
             'Masked (GT density > 0) on the pooled solver grid, mean over the fitted frames. '
             'C1 = GT initial circulation (oracle), C2 = GT density forcing (oracle). '
             'persistence = GT velocity at the start frame held fixed.', '',
             '| fit | start | frames | init | forcing | β | S2 MSE | S1 MSE | zero MSE | persist MSE '
             '| S2 cos | S1 cos | persist cos |', '|' + '---|' * 13]
    fmt = lambda v, d=4: '–' if v is None else f'{v:.{d}f}'
    for e in results:
        m = e['mean']
        lines.append(f"| {Path(e['fit']).name} | {e['start']} | {e['fit_frames']} | {e['init_circulation']} | "
                     f"{e['forcing']} | {fmt(e['beta'], 4)} | {fmt(m['stage2']['mse'])} | {fmt(m['stage1']['mse'])} | "
                     f"{fmt(m['zero']['mse'])} | {fmt(m['persistence']['mse'])} | {fmt(m['stage2']['cosine'], 3)} | "
                     f"{fmt(m['stage1']['cosine'], 3)} | {fmt(m['persistence']['cosine'], 3)} |")
    starts = [e for e in results if e['initial_frame']]
    if starts:
        lines += ['', '## Start-frame flow (the rollout\'s initial condition)', '',
                  '| fit | learned | S2 MSE | S1 MSE | S2 cos | S1 cos |', '|' + '---|' * 6]
        for e in starts:
            i = e['initial_frame']
            lines.append(f"| {Path(e['fit']).name} | {'yes' if e['learn_initial'] else 'no'} | "
                         f"{fmt(i['stage2']['mse'])} | {fmt(i['stage1']['mse'])} | "
                         f"{fmt(i['stage2']['cosine'], 3)} | {fmt(i['stage1']['cosine'], 3)} |")
    lines += ['', '## Density-weighted (each cell weighted by its GT density)', '',
              'Fitted and predicted frames: MSE / cosine. "start" is the start-frame flow.', '',
              '| fit | S2 fitted | S1 fitted | S2 predicted | S1 hold predicted | S1 predicted | S2 start | S1 start |',
              '|' + '---|' * 8]
    pair = lambda m: '–' if m is None else f"{fmt(m.get('mse_w'))} / {fmt(m.get('cosine_w'), 3)}"
    for e in results:
        mp, st = e['mean_predicted'] or {}, e['initial_frame'] or {}
        lines.append(f"| {Path(e['fit']).name} | {pair(e['mean']['stage2'])} | {pair(e['mean']['stage1'])} | "
                     f"{pair(mp.get('stage2'))} | {pair(mp.get('stage1_hold'))} | {pair(mp.get('stage1'))} | "
                     f"{pair(st.get('stage2'))} | {pair(st.get('stage1'))} |")
    predicted = [e for e in results if e['mean_predicted']]
    if predicted:
        lines += ['', '## Predicted frames (not seen by the Stage 2 fit)', '',
                  'S1 is Stage 1\'s reconstruction of those frames (it did see them); S1 hold is Stage 1\'s '
                  'velocity at the last fitted frame held fixed (its forecast).', '',
                  '| fit | frames | S2 MSE | S1 hold MSE | S1 MSE | zero MSE | S2 cos | S1 hold cos | S1 cos |',
                  '|' + '---|' * 9]
        for e in predicted:
            m = e['mean_predicted']
            n = sum(r['predicted'] for r in e['per_frame'])
            lines.append(f"| {Path(e['fit']).name} | {n} | {fmt(m['stage2']['mse'])} | {fmt(m['stage1_hold']['mse'])} | "
                         f"{fmt(m['stage1']['mse'])} | {fmt(m['zero']['mse'])} | {fmt(m['stage2']['cosine'], 3)} | "
                         f"{fmt(m['stage1_hold']['cosine'], 3)} | {fmt(m['stage1']['cosine'], 3)} |")
    md = args.out.with_suffix('.md')
    md.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'Wrote {args.out} and {md}')


if __name__ == '__main__':
    main()
