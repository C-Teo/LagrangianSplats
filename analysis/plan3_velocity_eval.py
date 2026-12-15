"""Plan 3 velocity evaluation: score Stage 1 and Stage 2 with velocity_evaluation/visualize.py's metrics.

visualize.py (load_and_visualize_vel) scores a Stage 1 run by evaluating its per-frame velocity
model at generate_gridpoints((Nx, Ny, Nz), 0, (Nx, Ny, Nz)) (full resolution, endpoints included)
and comparing against the raw GT arrays cropped to [:Nz, :Ny, :Nx], on cells with GT density > 0:

  vel mse     mean over masked cells and components of (v - v_gt)^2
  cosine      mean per-cell cosine (cells where both norms > 1e-10)
  vor mse     the same MSE on forward-difference curls (jacobian3D_np)
  div         mean squared forward-difference divergence (div_np) on the mask; gt div likewise

This script computes exactly those numbers (same helpers, same points, same crop, same order of
operations) for any velocity given at those points, so Stage 2 can be scored on Stage 1's terms:

  stage1   the baseline's frame_velocities/frame_XXX_velocity.pth, as visualize.py does
  stage2   a fit's velocity_grids.pt (solver grid, node i at Stage 1 coordinate origin + i*h),
           sampled trilinearly at the same points (border-clamped, as the solver samples it).
           Frame 0 is the learned initial flow ('initial_velocity'), frame k the rollout state.
  zero     zero velocity

Plan 3 additions, reported next to the unchanged numbers: relative L2 error ||v - v_gt|| / ||v_gt||
on the mask, and the density-weighted MSE and cosine used in the technical report.

Self-check: for each Stage 1 run scored over frames 0..28 (visualize.py's default range), the
script compares its means with the run's metrics.txt and reports whether they reproduce it.

    uv run --no-sync python -m analysis.plan3_velocity_eval results/stage2_chain_s0 ... \
        [--stage1 log/stage1/...] [--out results/plan3_velocity_eval.json]
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch

METRIC_KEYS = ('mse', 'cosine', 'vor_mse', 'div', 'gt_div', 'relative_l2', 'mse_w', 'cosine_w')
# metrics.txt name -> key here (visualize.py's summary line)
METRICS_TXT = {'mean div': 'div', 'mean vel mse': 'mse', 'mean cosine similarity': 'cosine',
               'mean vor mse': 'vor_mse', 'mean gt div': 'gt_div'}


def grid_points(lengths):
    """visualize.py's evaluation points, [Nx*Ny*Nz, 3] in Stage 1 (fine-cell) coordinates."""
    from utils.grid_utils import generate_gridpoints
    lengths = np.asarray(lengths)
    return torch.from_numpy(generate_gridpoints(tuple(int(n) for n in lengths), np.zeros(3), lengths)).float()


def load_gt(prefix, ext, frame, crop_xyz):
    """GT velocity and density exactly as visualize.py reads them (z, y, x[, ...] layout)."""
    nx, ny, nz = crop_xyz
    with np.load(f'{prefix[0]}{frame:04d}{ext[0]}') as data:
        dens = data['arr_0'][:nz, :ny, :nx]
    if dens.shape[0] == 1:
        dens = dens.squeeze(axis=0)
    with np.load(f'{prefix[1]}{frame:04d}{ext[1]}') as data:
        vel = data['arr_0'][:nz, :ny, :nx]
    return vel, dens


def frame_metrics(vel_flat, grid_shape, vel_gt, dens_gt):
    """visualize.py's per-frame metrics for a velocity at grid_points (C order over x, y, z).

    vel_flat: [Nx*Ny*Nz, 3] array; vel_gt [Nz, Ny, Nx, 3]; dens_gt [Nz, Ny, Nx(, 1)]."""
    from velocity_evaluation.visualize import div_np, jacobian3D_np
    from analysis.stage2_velocity_eval import masked_metrics

    dens_mask = (dens_gt > 0).ravel()
    im_estim = np.reshape(np.asarray(vel_flat), tuple(grid_shape) + (3,))   # (x, y, z, 3)
    im_estim = np.swapaxes(im_estim, 0, 2)                                 # (z, y, x, 3)
    div = div_np(im_estim)
    cur_div = np.mean(np.square(div.ravel()[dens_mask]))
    _, w_estim = jacobian3D_np(im_estim)
    # Verbatim from visualize.py: a plain reshape of the (z, y, x, 3) curl, a no-op when Nx == Nz (ScalarSyn).
    im_estim_vor = np.reshape(w_estim[0], tuple(grid_shape) + (3,))

    gt_div = np.mean(np.square(div_np(vel_gt).ravel()[dens_mask]))
    vel_error = im_estim - vel_gt
    cur_mse = np.mean(np.square(vel_error.reshape(-1, 3)[dens_mask]))
    a, b = im_estim.reshape(-1, 3)[dens_mask], vel_gt.reshape(-1, 3)[dens_mask]
    dots, na, nb = np.sum(a * b, axis=1), np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    valid = (na > 1e-10) & (nb > 1e-10)
    cosine = float(np.mean(dots[valid] / (na[valid] * nb[valid]))) if np.any(valid) else float('nan')
    _, w_gt = jacobian3D_np(vel_gt)
    vor_mse = np.mean(np.square((im_estim_vor - w_gt[0]).reshape(-1, 3)[dens_mask]))

    extra = masked_metrics(torch.from_numpy(im_estim.reshape(-1, 3)), torch.from_numpy(vel_gt.reshape(-1, 3)),
                           torch.from_numpy(dens_mask), weight=torch.from_numpy(dens_gt.reshape(-1)))
    return {'mse': float(cur_mse), 'cosine': cosine, 'vor_mse': float(vor_mse), 'div': float(cur_div),
            'gt_div': float(gt_div), 'relative_l2': extra['relative_l2'], 'mse_w': extra['mse_w'],
            'cosine_w': extra['cosine_w'], 'cells': int(dens_mask.sum())}


def sample_stage2(field, h, origin, points):
    """Solver-grid velocity [X, Y, Z, 3] (node i at origin + i*h) at Stage 1 points [N, 3]."""
    from vortex_gaussians.splat import Grid, sample_trilinear
    grid = Grid(tuple(field.shape[:3]), float(h))
    with torch.no_grad():
        return sample_trilinear(field.float(), points - float(origin), grid, outside='border')


def stage1_velocity(path, points, device, batch=262144):
    from velocity_common.dfrbf import TiDFRBF
    model = TiDFRBF.load(str(path), device)        # our own run output
    model.eval()
    with torch.no_grad():
        return torch.cat([model(points[i:i + batch].to(device)).cpu() for i in range(0, len(points), batch)])


def stage2_frames(saved, part='total'):
    """{frame: grid} for a velocity_grids.pt: the rollout states, plus frame 0 (start) if saved.
    part='vortex': the vortex velocity alone (without the correction field v_corr), saved by
    fits with --vcorr-kernels."""
    key, first = {'total': ('velocity', 'initial_velocity'),
                  'vortex': ('velocity_vortex', 'initial_velocity_vortex')}[part]
    if key not in saved:
        raise KeyError(f'No {key!r} in the saved grids (part={part!r} needs a fit with a correction field)')
    frames = {int(k): v for k, v in saved[key].items()}
    if first in saved:
        start = min(frames) - 1
        frames.setdefault(start, saved[first])
    return dict(sorted(frames.items()))


def read_metrics_txt(path):
    """The last velocity summary line of a run's metrics.txt, as {key: value}."""
    lines = [l for l in Path(path).read_text().splitlines() if 'mean vel mse' in l]
    if not lines:
        return None
    return {METRICS_TXT[k.strip()]: float(v) for k, v in re.findall(r'([a-z ]+):\s*([-0-9.eE+naif]+)', lines[-1])
            if k.strip() in METRICS_TXT}


def summarise(rows):
    out = {}
    for k in METRIC_KEYS:
        vals = [r[k] for r in rows if r.get(k) is not None and not np.isnan(r[k])]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def reproduces(ours, reference, rtol=1e-3, atol=1e-6):
    """True when every metrics.txt value is matched (to its printed precision)."""
    return all(ours.get(k) is not None and abs(ours[k] - v) <= max(atol, rtol * abs(v)) for k, v in reference.items())


def window_means(per_frame, windows, method):
    """Means over each fitted window's observed frames (start+1 .. start+frames)."""
    out = []
    for start, n in windows:
        rows = [r[method] for r in per_frame if start < r['frame'] <= start + n and method in r]
        out.append({'frames': [start + 1, start + n], **summarise(rows)})
    return out


def forecast_block(per_frame, fit_end):
    """Means over the frames after the fitted ones (fit_end = start + fit_frames), per method.
    None when the fit has no such frames (whole-sequence fits)."""
    rows = [r for r in per_frame if r['frame'] > fit_end]
    if not rows:
        return None
    methods = [m for m in ('stage2', 'stage1', 'stage1_hold', 'zero') if all(m in r for r in rows)]
    return {'frames': [rows[0]['frame'], rows[-1]['frame']],
            **{m: summarise([r[m] for r in rows]) for m in methods}}


def main():
    import argparse

    from utils.security import harden_runtime
    harden_runtime()

    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('fits', type=Path, nargs='*', help='Stage 2 output dirs (fit.json, velocity_grids.pt)')
    p.add_argument('--stage1', type=Path, nargs='*', default=[], help='extra Stage 1 runs to score alone')
    p.add_argument('--frames', type=int, nargs=2, default=None, metavar=('FIRST', 'LAST'),
                   help='inclusive frame range (default: 0..frame_num-2, as visualize.py)')
    p.add_argument('--part', choices=('total', 'vortex'), default='total',
                   help='Stage 2 velocity to score: the total, or the vortex part alone (fits with a '
                        'correction field v_corr)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', type=Path, default=Path('results/plan3_velocity_eval.json'))
    args = p.parse_args()
    if not args.fits and not args.stage1:
        p.error('give at least one Stage 2 fit or --stage1 run')

    stage1_runs = []
    fits = []
    for fit in args.fits:
        info = json.loads((fit / 'fit.json').read_text())
        fits.append((fit, info))
        if Path(info['baseline']) not in stage1_runs:
            stage1_runs.append(Path(info['baseline']))
    stage1_runs += [r for r in args.stage1 if r not in stage1_runs]

    configs = {r: json.loads((r / 'args.json').read_text()) for r in stage1_runs}
    keys = ('Nx', 'Ny', 'Nz', 'gt_prefix', 'gt_ext', 'gt_prefix_vel', 'gt_ext_vel', 'datadir')
    setup = {tuple(c[k] for k in keys) for c in configs.values()}
    if len(setup) != 1:
        raise SystemExit(f'Stage 1 runs disagree on the grid, GT or data: {setup}')
    cfg = next(iter(configs.values()))
    from analysis.stage2_velocity_eval import gt_velocity_dir
    gt_velocity_dir(cfg, stage1_runs[0])          # exits clearly for scenes without GT (ScalarReal)
    lengths = tuple(int(cfg[k]) for k in ('Nx', 'Ny', 'Nz'))
    with open(Path(cfg['datadir']) / 'info.json') as fp:
        frame_num = json.load(fp)['train_videos'][0]['frame_num']
    first, last = args.frames if args.frames else (0, frame_num - 2)
    frames = list(range(first, last + 1))
    points = grid_points(lengths)
    gt = {}

    def gt_frame(t):
        if t not in gt:
            gt[t] = load_gt((cfg['gt_prefix'], cfg['gt_prefix_vel']), (cfg['gt_ext'], cfg['gt_ext_vel']), t, lengths)
        return gt[t]

    stage1 = {}
    for run in stage1_runs:
        rows = []
        for t in frames:
            path = run / 'frame_velocities' / f'frame_{t:03d}_velocity.pth'
            if not path.exists():
                print(f'{run}: no velocity for frame {t}, skipped (as visualize.py)')
                continue
            vel, dens = gt_frame(t)
            rows.append({'frame': t, **frame_metrics(stage1_velocity(path, points, args.device).numpy(), lengths, vel, dens)})
            print(f"stage1 {run.name} frame {t}: mse {rows[-1]['mse']:.5f} cos {rows[-1]['cosine']:.4f}")
        mean = summarise(rows)
        reference = read_metrics_txt(run / 'metrics.txt') if (run / 'metrics.txt').exists() else None
        full_range = [r['frame'] for r in rows] == list(range(frame_num - 1))
        stage1[str(run)] = {'mean': mean, 'per_frame': rows, 'metrics_txt': reference,
                            'reproduces_metrics_txt': reproduces(mean, reference) if reference and full_range else None}

    zero = {}
    held = {}                                   # (baseline, frame) -> Stage 1's velocity at that frame
    results = []
    for fit, info in fits:
        saved = torch.load(fit / 'velocity_grids.pt', map_location='cpu', weights_only=True)
        grids = stage2_frames(saved, args.part)
        base = stage1[str(Path(info['baseline']))]
        s1_rows = {r['frame']: r for r in base['per_frame']}
        # Forecast fits (--predict): frames after start + fit_frames were never seen by Stage 2.
        # Stage 1's forecast is its velocity at the last fitted frame, held fixed.
        fit_end = int(info['start']) + int(saved.get('fit_frames', 0)) if 'windows' not in saved else None
        hold_path = (Path(info['baseline']) / 'frame_velocities' / f'frame_{fit_end:03d}_velocity.pth'
                     if fit_end is not None else None)
        per_frame = []
        for t in frames:
            if t not in grids or t not in s1_rows:
                continue
            vel, dens = gt_frame(t)
            v2 = sample_stage2(grids[t], saved['h'], saved.get('origin', 0.0), points).numpy()
            if t not in zero:
                zero[t] = frame_metrics(np.zeros((len(points), 3), np.float32), lengths, vel, dens)
            row = {'frame': t, 'stage2': frame_metrics(v2, lengths, vel, dens),
                   'stage1': {k: v for k, v in s1_rows[t].items() if k != 'frame'}, 'zero': zero[t]}
            if fit_end is not None and t > fit_end and hold_path.exists():
                key = (info['baseline'], fit_end)
                if key not in held:
                    held[key] = stage1_velocity(hold_path, points, args.device).numpy()
                row['stage1_hold'] = frame_metrics(held[key], lengths, vel, dens)
            per_frame.append(row)
            print(f"stage2 {fit.name} frame {t}: mse {row['stage2']['mse']:.5f} (S1 {row['stage1']['mse']:.5f}) "
                  f"cos {row['stage2']['cosine']:.4f} (S1 {row['stage1']['cosine']:.4f})")
        windows = [tuple(w) for w in saved.get('windows', [(int(info['start']), int(saved.get('fit_frames', 0)))])]
        results.append({
            'fit': str(fit), 'baseline': info['baseline'], 'beta': info.get('final', {}).get('beta'),
            'frames': [r['frame'] for r in per_frame],
            'mean': {m: summarise([r[m] for r in per_frame]) for m in ('stage2', 'stage1', 'zero')},
            'windows': {m: window_means(per_frame, windows, m) for m in ('stage2', 'stage1')},
            'forecast': forecast_block(per_frame, fit_end) if fit_end is not None else None,
            'per_frame': per_frame,
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {'grid': lengths, 'frames': [first, last], 'stage2_part': args.part, 'stage1': stage1,
               'fits': results}
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=True) + '\n')

    fmt = lambda v, d=5: '–' if v is None else f'{v:.{d}f}'
    lines = ['# Plan 3 velocity evaluation', '',
             f'visualize.py metrics at full resolution {lengths}, GT density > 0, frames {first}–{last}'
             + ('; Stage 2 = vortex part alone (without v_corr).' if args.part == 'vortex' else '.'), '',
             '## Stage 1 runs (check against metrics.txt)', '',
             '| run | vel MSE | cosine | vor MSE | div | metrics.txt MSE / cos | reproduced |', '|' + '---|' * 7]
    for run, s in stage1.items():
        m, ref = s['mean'], s['metrics_txt'] or {}
        ok = {True: 'yes', False: '**no**', None: 'n/a'}[s['reproduces_metrics_txt']]
        lines.append(f"| {Path(run).name} | {fmt(m['mse'])} | {fmt(m['cosine'], 4)} | {fmt(m['vor_mse'])} | "
                     f"{fmt(m['div'], 6)} | {fmt(ref.get('mse'))} / {fmt(ref.get('cosine'), 4)} | {ok} |")
    if results:
        lines += ['', '## Stage 2 vs its Stage 1 baseline (frames where both exist)', '',
                  '| fit | frames | method | vel MSE | rel L2 | cosine | vor MSE | div | MSE_w / cos_w |',
                  '|' + '---|' * 9]
        for e in results:
            for m in ('stage2', 'stage1', 'zero'):
                s = e['mean'][m]
                lines.append(f"| {Path(e['fit']).name} | {e['frames'][0]}–{e['frames'][-1]} | {m} | {fmt(s['mse'])} | "
                             f"{fmt(s['relative_l2'], 3)} | {fmt(s['cosine'], 4)} | {fmt(s['vor_mse'])} | "
                             f"{fmt(s['div'], 6)} | {fmt(s['mse_w'], 4)} / {fmt(s['cosine_w'], 3)} |")
        lines += ['', '## Per window (vel MSE / cosine)', '', '| fit | frames | Stage 2 | Stage 1 |', '|---|---|---|---|']
        for e in results:
            for w2, w1 in zip(e['windows']['stage2'], e['windows']['stage1']):
                lines.append(f"| {Path(e['fit']).name} | {w2['frames'][0]}–{w2['frames'][1]} | "
                             f"{fmt(w2['mse'])} / {fmt(w2['cosine'], 4)} | {fmt(w1['mse'])} / {fmt(w1['cosine'], 4)} |")
        forecasts = [e for e in results if e.get('forecast')]
        if forecasts:
            lines += ['', '## Forecast frames (after the fit; Stage 2 never saw them)', '',
                      'S1 = Stage 1 reconstruction (it trained on these frames); S1 hold = Stage 1 velocity at the '
                      'last fitted frame, held fixed (its forecast).', '',
                      '| fit | frames | method | vel MSE | rel L2 | cosine | vor MSE | MSE_w / cos_w |', '|' + '---|' * 8]
            for e in forecasts:
                f = e['forecast']
                for m in ('stage2', 'stage1', 'stage1_hold', 'zero'):
                    if m not in f:
                        continue
                    s = f[m]
                    lines.append(f"| {Path(e['fit']).name} | {f['frames'][0]}–{f['frames'][1]} | {m} | {fmt(s['mse'])} | "
                                 f"{fmt(s['relative_l2'], 3)} | {fmt(s['cosine'], 4)} | {fmt(s['vor_mse'])} | "
                                 f"{fmt(s['mse_w'], 4)} / {fmt(s['cosine_w'], 3)} |")
    md = args.out.with_suffix('.md')
    md.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'Wrote {args.out} and {md}')


if __name__ == '__main__':
    main()
