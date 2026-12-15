"""Image-only summary of Stage 2 forecast fits (train_vortex --predict), for scenes without GT.

Velocity scores need GT (analysis.stage2_velocity_eval); this reads only what each forecast fit
already wrote to fit.json: per-frame image scores on both camera splits for

  rollout  the Stage 2 rollout (fitted frames, then the predicted frames without their images)
  frozen   the smoke held at its last fitted position (the no-dynamics reference)

and the fitted beta. Means are over the fitted frames (start+1 .. start+frames) and the predicted
frames (after that) separately.

    uv run --no-sync python -m analysis.forecast_image_summary results/stage2_sreal_forecast_heldout_{s0,s1,l0} \\
        --out results/scalarreal/forecast_image_summary.json
Writes the .json and a .md table next to it.
"""

from __future__ import annotations

import json
from pathlib import Path


def mean_over(scores: dict, frames, key: str):
    """Mean of scores[frame][key] over the frames present (frame keys are strings in fit.json)."""
    vals = [scores[str(t)][key] for t in frames if str(t) in scores]
    return sum(vals) / len(vals) if vals else None


def summarise_fit(info: dict) -> dict:
    if 'prediction' not in info:
        raise ValueError('not a forecast fit (no "prediction" block; run train_vortex with --predict)')
    start, fitted, predicted = int(info['start']), int(info['frames']), int(info['predict'])
    fit_frames = range(start + 1, start + fitted + 1)
    pred_frames = range(start + fitted + 1, start + fitted + predicted + 1)
    out = {'baseline': info['baseline'], 'start': start, 'fit_frames': fitted, 'predicted_frames': predicted,
           'beta': info['final'].get('beta'), 'beta_range': info.get('beta_range'),
           'fix_beta': info.get('fix_beta'), 'prediction_error': info.get('prediction_error'), 'splits': {}}
    for split, sc in info['prediction'].items():
        out['splits'][split] = {
            name: {'fitted_psnr': mean_over(sc[name], fit_frames, 'psnr'),
                   'predicted_psnr': mean_over(sc[name], pred_frames, 'psnr'),
                   'predicted_l1': mean_over(sc[name], pred_frames, 'l1')}
            for name in ('rollout', 'frozen')}
    return out


def main():
    import argparse

    from utils.security import harden_runtime
    harden_runtime()

    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('fits', type=Path, nargs='+', help='train_vortex --predict output dirs (fit.json)')
    p.add_argument('--out', type=Path, default=Path('results/forecast_image_summary.json'))
    args = p.parse_args()

    rows = []
    for fit in args.fits:
        rows.append({'fit': str(fit), **summarise_fit(json.loads((fit / 'fit.json').read_text()))})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'fits': rows}, indent=2, allow_nan=False) + '\n')

    fmt = lambda v, d=2: '–' if v is None else f'{v:.{d}f}'
    lines = ['# Forecast image scores (no GT velocity needed)', '',
             'PSNR in dB, mean over frames. Frozen = smoke held at its last fitted position.', '',
             '| fit | beta | split | fitted (rollout) | predicted (rollout) | predicted (frozen) |',
             '|' + '---|' * 6]
    for r in rows:
        for split, s in r['splits'].items():
            lines.append(f"| {Path(r['fit']).name} | {fmt(r['beta'], 5)}{' (fixed)' if r['fix_beta'] else ''} | "
                         f"{split} | {fmt(s['rollout']['fitted_psnr'])} | {fmt(s['rollout']['predicted_psnr'])} | "
                         f"{fmt(s['frozen']['predicted_psnr'])} |")
        if r['prediction_error']:
            lines.append(f"|  | prediction failed: {r['prediction_error']} | | | | |")
    md = args.out.with_suffix('.md')
    md.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'Wrote {args.out} and {md}')


if __name__ == '__main__':
    main()
