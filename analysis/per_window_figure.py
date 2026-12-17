"""Per-window Stage 1 vs Stage 2 bars from the saved Plan 3 evaluations (paper figure F4).

Reads the JSONs written by `analysis.plan3_velocity_eval` and `analysis.plan3_image_eval`; no GPU.
Bars are the mean over fits, dots are the individual fits (baselines).

    uv run --no-sync python -m analysis.per_window_figure \
        results/plan3_velocity_eval_chain_drift100_heldout.json \
        results/plan3_image_eval_chain_drift100_heldout.json \
        --out results/figures/per_window_heldout.png
"""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis.visual_compare import INK, MUTED

STAGE1, STAGE2 = '#a3a3a3', '#1b64be'   # neutral grey for the baseline, the repo's blue for ours
GRID = '#e6e6e6'

# (label, source, metric, split, lower_is_better)
PANELS = [
    ('Velocity MSE', 'velocity', 'mse', None, True),
    ('Velocity cosine', 'velocity', 'cosine', None, False),
    ('Test-view PSNR (dB)', 'image', 'psnr', 'test', False),
]


def window_label(frames):
    a, b = frames
    return f'{a}–{b}'


def window_values(velocity, image):
    """Return {(metric, split): {'stage1'|'stage2': array (fits, windows)}} and per-panel labels.

    Labels are each eval's own saved window frames (both evals use 1–10, 11–20, 21–28)."""
    out, labels = {}, {}
    for _, source, metric, split, _ in PANELS:
        doc = velocity if source == 'velocity' else image
        if doc is None:
            continue
        per_method = {}
        for method in ('stage1', 'stage2'):
            rows = []
            for fit in doc['fits']:
                wins = fit['windows'] if split is None else fit['windows'][split]
                if split is None:
                    rows.append([w[metric] for w in wins[method]])
                else:
                    rows.append([w[method][metric] for w in wins])
            per_method[method] = np.array(rows, dtype=float)
        out[(metric, split)] = per_method
        wins = doc['fits'][0]['windows']
        frames = [w['frames'] for w in (wins['stage2'] if split is None else wins[split])]
        labels[(metric, split)] = [window_label(f) for f in frames]
    return out, labels


def per_window_figure(values, labels, out, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    panels = [p for p in PANELS if (p[2], p[3]) in values]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.4), squeeze=False)
    width = 0.36
    for ax, (name, _, metric, split, lower) in zip(axes[0], panels):
        v = values[(metric, split)]
        x = np.arange(len(labels[(metric, split)]))
        for k, (method, colour, label) in enumerate(
                [('stage1', STAGE1, 'Stage 1'), ('stage2', STAGE2, 'Stage 2 (ours)')]):
            pos = x + (k - 0.5) * (width + 0.04)
            mean = v[method].mean(axis=0)
            if metric == 'psnr':  # PSNR is not a quantity from zero: mark the mean, no bar
                ax.hlines(mean, pos - width / 2, pos + width / 2, color=colour, linewidth=4,
                          label=label, zorder=2)
            else:
                ax.bar(pos, mean, width, color=colour, label=label, zorder=2)
            for row in v[method]:
                ax.scatter(pos, row, s=14, color='white', edgecolor=INK, linewidth=0.8, zorder=3)
        lo = min(v['stage1'].min(), v['stage2'].min())
        hi = max(v['stage1'].max(), v['stage2'].max())
        if metric == 'psnr':
            ax.set_ylim(np.floor(lo - 0.5), np.ceil(hi + 0.3))
        else:
            ax.set_ylim(0, hi * 1.12)
        ax.set_xticks(x, labels[(metric, split)], color=INK, fontsize=9)
        ax.set_xlabel('frames', color=MUTED, fontsize=9)
        arrow = '↓ better' if lower else '↑ better'
        ax.set_title(f'{name}  ({arrow})', loc='left', color=INK, fontsize=10)
        ax.grid(axis='y', color=GRID, zorder=0)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(GRID)
    axes[0, 0].legend(frameon=False, fontsize=8, loc='upper left')
    if title is not None:                   # None: no overall title (the paper caption says it)
        fig.suptitle(title, color=INK, fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches='tight' if title is None else None, pad_inches=0.03)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('velocity_json')
    ap.add_argument('image_json', nargs='?')
    ap.add_argument('--out', required=True)
    ap.add_argument('--title', default=None)
    ap.add_argument('--no-title', action='store_true', help='no overall title above the panels')
    args = ap.parse_args()
    velocity = json.loads(Path(args.velocity_json).read_text())
    image = json.loads(Path(args.image_json).read_text()) if args.image_json else None
    values, labels = window_values(velocity, image)
    n = len(velocity['fits'])
    title = args.title or (f'Per window, Stage 1 vs Stage 2: bars and lines = mean of {n} '
                           'baselines, dots = each baseline')
    per_window_figure(values, labels, args.out, None if args.no_title else title)
    for (metric, split), v in values.items():
        name = metric if split is None else f'{split} {metric}'
        print(name, 'S1', np.round(v['stage1'].mean(0), 4), 'S2', np.round(v['stage2'].mean(0), 4))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
