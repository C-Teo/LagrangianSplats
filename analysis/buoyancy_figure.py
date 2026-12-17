"""Buoyancy figure (paper F5): the fitted images cannot tell beta apart, but the forecast needs it.

Left: forecast velocity error where the smoke is visible (density-weighted MSE, frames after the
fit) per beta setting, with Stage 1's forecast (its last fitted velocity held) as a reference line.
Right: test-view PSNR on the fitted frames and on the forecast frames, per setting.
Bars and lines are the mean over baselines, dots the individual baselines. Reads the JSON written
by `analysis.stage2_velocity_eval` and each fit's fit.json; no GPU.

    uv run --no-sync python -m analysis.buoyancy_figure results/stage2_velocity_eval_buoyancy_heldout.json \
        --setting "β = 0" results/stage2_forecast_drift100_beta0_heldout_{s0,s1,l0} \
        --setting "β = GT" results/stage2_forecast_drift100_betagt_heldout_{s0,s1,l0} \
        --setting "β learned" results/stage2_forecast_drift100_heldout_{s0,s1,l0} \
        --out results/figures/buoyancy_heldout.png
"""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis.visual_compare import INK, MUTED

GRID = '#e6e6e6'
STAGE1 = '#a3a3a3'
# Ours is the repo's blue; the ablations are lighter steps of the same hue (identity is also in the
# x labels, so colour is never the only cue).
SHADES = ['#a9c4ea', '#5f93d8', '#1b64be']


def fit_values(velocity_doc, fit_dir):
    """Forecast visible-smoke MSE, Stage 1 held MSE, and test PSNR on fitted / forecast frames."""
    key = str(Path(fit_dir))
    rows = [f for f in velocity_doc['fits'] if str(Path(f['fit'])) == key]
    if len(rows) != 1:
        raise SystemExit(f'{fit_dir}: {len(rows)} entries in the velocity eval (expected 1)')
    pred = rows[0]['mean_predicted']
    info = json.loads((Path(fit_dir) / 'fit.json').read_text())
    end = int(info['start']) + int(info['frames'])
    test = info['prediction']['test']['rollout']
    fitted = [v['psnr'] for t, v in test.items() if int(t) <= end]
    forecast = [v['psnr'] for t, v in test.items() if int(t) > end]
    if not fitted or not forecast:
        raise SystemExit(f'{fit_dir}: needs test scores on fitted and forecast frames')
    return {'mse_w': pred['stage2']['mse_w'], 'hold_mse_w': pred['stage1_hold']['mse_w'],
            'psnr_fitted': float(np.mean(fitted)), 'psnr_forecast': float(np.mean(forecast)),
            'beta': info.get('final', {}).get('beta')}


def collect(velocity_doc, settings):
    """settings: [(label, [fit dirs])] -> [(label, {key: array over baselines})]."""
    out = []
    for label, dirs in settings:
        vals = [fit_values(velocity_doc, d) for d in dirs]
        out.append((label, {k: np.array([v[k] for v in vals], dtype=float)
                            for k in ('mse_w', 'hold_mse_w', 'psnr_fitted', 'psnr_forecast')}))
    return out


def _style(ax):
    ax.grid(axis='y', color=GRID, zorder=0)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)


def buoyancy_figure(data, out, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if len(data) > len(SHADES):
        raise ValueError(f'At most {len(SHADES)} settings')
    shades = SHADES[-len(data):]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.5), gridspec_kw={'width_ratios': [1, 1.25]})
    x = np.arange(len(data))
    for i, (label, v) in enumerate(data):
        left.bar(i, v['mse_w'].mean(), 0.6, color=shades[i], zorder=2)
        left.scatter(np.full(len(v['mse_w']), i), v['mse_w'], s=14, color='white', edgecolor=INK,
                     linewidth=0.8, zorder=3)
        left.annotate(f"{v['mse_w'].mean():.3f}", (i, v['mse_w'].max()), xytext=(0, 4),
                      textcoords='offset points', ha='center', fontsize=8, color=INK)
    hold = np.concatenate([v['hold_mse_w'] for _, v in data]).mean()
    left.axhline(hold, color=STAGE1, linestyle='--', linewidth=1.5, zorder=1)
    left.text(len(data) - 0.5, hold, 'Stage 1 forecast', ha='right', va='bottom', fontsize=8, color=MUTED)
    left.set_xticks(x, [d[0] for d in data], color=INK, fontsize=9)
    left.set_ylim(0, max(hold, max(v['mse_w'].max() for _, v in data)) * 1.15)
    left.set_title('Forecast velocity error, visible smoke  (↓ better)', loc='left', color=INK, fontsize=10)
    _style(left)

    width = 0.24
    groups = [('psnr_fitted', 'frames 1–10, fitted\n(train views seen)'), ('psnr_forecast', 'frames 11–28, forecast\n(no images seen)')]
    for g, (key, _) in enumerate(groups):
        for i, (label, v) in enumerate(data):
            pos = g + (i - (len(data) - 1) / 2) * (width + 0.04)
            m = v[key].mean()
            right.hlines(m, pos - width / 2, pos + width / 2, color=shades[i], linewidth=4, zorder=2,
                         label=label if g == 0 else None)
            right.scatter(np.full(len(v[key]), pos), v[key], s=14, color='white', edgecolor=INK,
                          linewidth=0.8, zorder=3)
    allp = np.concatenate([v[k] for _, v in data for k, _ in groups])
    right.set_ylim(np.floor(allp.min() - 0.5), np.ceil(allp.max() + 0.5))
    right.set_xticks(range(len(groups)), [g[1] for g in groups], color=INK, fontsize=9)
    right.set_xlim(-0.6, len(groups) - 0.4)
    right.set_title('Test-view PSNR, dB  (↑ better)', loc='left', color=INK, fontsize=10)
    right.legend(frameon=False, fontsize=8, loc='upper right')
    _style(right)
    if title is not None:                   # None: no overall title (the paper caption says it)
        fig.suptitle(title, color=INK, fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches='tight' if title is None else None, pad_inches=0.03)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('velocity_json')
    ap.add_argument('--setting', nargs='+', action='append', required=True, metavar=('LABEL', 'FIT'),
                    help='A label then its fit dirs (one per baseline); repeat per setting')
    ap.add_argument('--out', required=True)
    ap.add_argument('--title', default=None)
    ap.add_argument('--no-title', action='store_true', help='no overall title above the panels')
    args = ap.parse_args()
    if any(len(s) < 2 for s in args.setting):
        ap.error('Each --setting needs a label and at least one fit dir')
    doc = json.loads(Path(args.velocity_json).read_text())
    data = collect(doc, [(s[0], s[1:]) for s in args.setting])
    n = len(data[0][1]['mse_w'])
    title = args.title or (f'Buoyancy: fitted images cannot tell β apart, the forecast needs it '
                           f'(mean of {n} baselines, dots = each)')
    buoyancy_figure(data, args.out, None if args.no_title else title)
    for label, v in data:
        print(label, {k: round(float(a.mean()), 4) for k, a in v.items()})
    print('wrote', args.out)


if __name__ == '__main__':
    main()
