"""Slide figure: how much of the motion the original model misses is explained by adding
buoyancy and viscosity. Reads the saved fits (no simulation):
    ref/results/pilot2d_vortex.json   2D test plume (midpoint least squares)
    ref/results/stage1_gt_fit.json    ScalarSyn ground truth, full resolution
Writes ref/results/figures/physics_terms.png.

Run: uv run --no-sync python -m analysis.physics_terms_figure
"""

from utils.security import harden_runtime
harden_runtime()

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
ONE, BOTH = '#a9c9f0', '#257de0'          # single term light, both terms full blue (one hue)


def main():
    res = Path('ref/results')
    pilot = json.loads((res / 'pilot2d_vortex.json').read_text())['midpoint_lstsq']
    gt = next(c for c in json.loads((res / 'stage1_gt_fit.json').read_text())['configs']
              if c['config'] == 'full_res')['fit_semi_lagrangian_fixed']
    panels = [
        ('2D test plume', [('+ buoyancy', pilot['explained_beta_only']),
                           ('+ buoyancy\n+ viscosity', pilot['explained_both'])]),
        ('3D ground-truth smoke', [('+ viscosity', gt['explained_nu_only']),
                                   ('+ buoyancy', gt['explained_beta_only']),
                                   ('+ buoyancy\n+ viscosity', gt['explained_both'])]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), dpi=200, gridspec_kw={'width_ratios': [2, 3]}, sharey=True)
    for ax, (title, bars) in zip(axes, panels):
        names = [b[0] for b in bars]
        vals = [100 * b[1] for b in bars]
        cols = [BOTH if 'viscosity' in n and 'buoyancy' in n else ONE for n in names]
        rects = ax.bar(range(len(vals)), vals, width=0.55, color=cols, edgecolor='white', linewidth=2, zorder=3)
        for r, v in zip(rects, vals):
            ax.annotate(f'{v:.0f}%', (r.get_x() + r.get_width() / 2, v), xytext=(0, 5), textcoords='offset points',
                        ha='center', va='bottom', fontsize=13, color=TEXT)
        ax.set_xticks(range(len(vals)), names, fontsize=11, color=TEXT)
        ax.set_ylim(0, 100)
        ax.set_title(title, loc='left', fontsize=13, color=TEXT)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(TEXT2)
        ax.tick_params(colors=TEXT2, labelsize=11)
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Missed motion now explained (%)', color=TEXT, fontsize=11)
    fig.suptitle('Adding buoyancy and viscosity explains motion the original model misses',
                 x=0.01, ha='left', fontsize=14, color=TEXT)
    fig.tight_layout()
    out = res / 'figures' / 'physics_terms.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
