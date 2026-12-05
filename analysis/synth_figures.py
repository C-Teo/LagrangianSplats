"""Slide figures for the synthetic plume validation.

Reads the JSON written by
    uv run --no-sync python -m analysis.synth_plume --checkpoint --modes lattice smoke seeded \
        --boundaries periodic --scan 0.5 0.6 ... 2 --out ref/results/figures/fig_data.json
and writes PNGs next to it:
    beta_fit.png      recovered beta over the fit iterations, per vortex scheme
    loss_vs_beta.png  rollout loss vs beta / beta_true (where the minimum sits)
    beta_error.png    final recovered-beta error per scheme, with the +-10% target band
    velocity.png      GT vs model velocity on a vertical slice (re-simulates; ~10 s on GPU)

Run: uv run --no-sync python -m analysis.synth_figures [--data PATH] [--no-velocity]
"""

from utils.security import harden_runtime
harden_runtime()

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

# Reference categorical palette (light mode), fixed order; text stays in text inks.
SERIES = {'seeded': '#257de0', 'smoke': '#f47230', 'lattice': '#00b894'}
LABEL = {'seeded': 'Swirl seeded at smoke edges (ours)',
         'smoke': 'Swirl carried by smoke particles',
         'lattice': 'Swirl on every grid point (reference)'}
SHORT = {'seeded': 'Seeded at edges\n(ours)', 'smoke': 'Carried by\nsmoke particles', 'lattice': 'Every grid point\n(reference)'}
ORDER = ['lattice', 'smoke', 'seeded']
TEXT, TEXT2, GRID, BAND = '#191919', '#666666', '#e6e6e6', '#ededed'


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=11)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def runs_by_mode(data):
    return {r['mode']: r for r in data['runs'] if r['boundary'] == 'periodic'}


def fig_beta_fit(data, out):
    beta = data['config']['beta']
    runs = runs_by_mode(data)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    style(ax)
    ax.axhspan(0.9, 1.1, color=BAND, zorder=0)
    ax.axhline(1.0, color=TEXT2, linewidth=1, linestyle='--', zorder=1)
    n = 0
    for m in ORDER:
        if m not in runs:
            continue
        h = runs[m]['fit']['history']
        it = [0] + [e['iter'] + 1 for e in h]
        b = [runs[m]['fit']['start'] / beta] + [e['beta'] / beta for e in h]
        ax.plot(it, b, color=SERIES[m], linewidth=2, label=LABEL[m], zorder=3)
        ax.annotate(f'{100 * (b[-1] - 1):+.0f}%', (it[-1], b[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=11, color=TEXT)
        n = max(n, it[-1])
    ax.text(n * 0.015, 1.1, '±10% target', ha='left', va='bottom', fontsize=10, color=TEXT2)
    ax.text(n * 0.015, 1.0, 'true β', ha='left', va='bottom', fontsize=10, color=TEXT2)
    ax.set_xlim(0, n * 1.08)
    ax.set_xlabel('Fit iteration')
    ax.set_ylabel('Recovered β / true β')
    ax.set_title('Fitting β from a 2× wrong start', loc='left', fontsize=14, color=TEXT)
    ax.legend(frameon=False, fontsize=11, labelcolor=TEXT, loc='upper right')
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_loss_vs_beta(data, out):
    runs = runs_by_mode(data)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    style(ax)
    ax.axvline(1.0, color=TEXT2, linewidth=1, linestyle='--', zorder=1)
    for m in ORDER:
        if m not in runs:
            continue
        scan = sorted((float(k), v) for k, v in runs[m]['beta_scan_loss'].items())
        x, y = zip(*scan)
        i = min(range(len(y)), key=y.__getitem__)
        ax.plot(x, y, color=SERIES[m], linewidth=2, marker='o', markersize=5, zorder=3,
                label=f'{LABEL[m]}: lowest at {x[i]:g}×', markeredgecolor='white', markeredgewidth=1)
        ax.plot(x[i], y[i], marker='o', markersize=11, color=SERIES[m], markeredgecolor='white',
                markeredgewidth=2, zorder=4)
    ax.text(1.0, 0.75, ' true β', va='center', fontsize=10, color=TEXT2)
    ax.set_xlabel('β used in the simulation / true β')
    ax.set_ylabel('Velocity error (relative)')
    ax.set_title('Where the error is smallest', loc='left', fontsize=14, color=TEXT)
    leg = ax.legend(frameon=True, fontsize=11, labelcolor=TEXT, loc='upper left', framealpha=1)
    leg.get_frame().set_edgecolor('none')
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_beta_error(data, out):
    runs = runs_by_mode(data)
    modes = [m for m in ORDER if m in runs]
    err = [100 * runs[m]['fit']['rel_error'] for m in modes]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    style(ax)
    ax.axhspan(-10, 10, color=BAND, zorder=0)
    ax.axhline(0, color=TEXT2, linewidth=1)
    bars = ax.bar(range(len(modes)), err, width=0.5, color=[SERIES[m] for m in modes], zorder=3,
                  edgecolor='white', linewidth=2)
    for b, e in zip(bars, err):
        ax.annotate(f'{e:+.1f}%', (b.get_x() + b.get_width() / 2, e), xytext=(0, 6 if e >= 0 else -6),
                    textcoords='offset points', ha='center', va='bottom' if e >= 0 else 'top', fontsize=12,
                    color=TEXT)
    ax.set_xticks(range(len(modes)), [SHORT[m] for m in modes], fontsize=11, color=TEXT)
    ax.text(len(modes) - 0.5, 10, '±10% target', ha='right', va='bottom', fontsize=10, color=TEXT2)
    lo, hi = min(err + [-10]), max(err + [10])
    ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
    ax.set_ylabel('Error in recovered β (%)')
    ax.set_title('How well each scheme recovers the true β', loc='left', fontsize=14, color=TEXT)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_velocity(data, out, device):
    from analysis.synth_plume import Plume3D, make_flow, rollout
    from vortex_gaussians import Grid
    c = data['config']
    args = SimpleNamespace(**c)
    dtype = torch.float64 if c['float64'] else torch.float32
    torch.manual_seed(c['seed'])
    plume = Plume3D(c['shape'], c['dt'], c['beta'], c['nu'], noise=c['noise'], device=device, dtype=dtype,
                    seed=c['seed'])
    gt = plume.run(c['steps'])
    grid = Grid(plume.shape, 1.0)
    rho = gt['rho'][-1]
    k = int(rho.sum(dim=(0, 1)).argmax())                    # z slice through the plume
    panels = [('Ground truth', gt['v'][-1])]
    with torch.no_grad():
        for m in ['smoke', 'seeded']:
            flow = make_flow(grid, 'periodic', c['beta'], args, device, dtype)
            panels.append((LABEL[m].replace(' (ours)', '\n(ours)').replace('by smoke', 'by\nsmoke'),
                           rollout(flow, plume, gt, m, args)[-1][0]))
    sl = [p[1][:, :, k].cpu().float() for p in panels]
    vmax = float(max(s.norm(dim=-1).max() for s in sl))
    nx, ny = sl[0].shape[:2]
    rows = (rho[:, :, k] > 0.01).any(dim=0).nonzero()
    ytop = min(ny - 0.5, float(rows.max()) + 10.5) if len(rows) else ny - 0.5   # crop empty sky
    fig, axes = plt.subplots(1, len(sl), figsize=(4 * len(sl), 3.9), dpi=200)
    xs, ys = torch.meshgrid(torch.arange(nx), torch.arange(ny), indexing='ij')
    for ax, (title, _), s in zip(axes, panels, sl):
        speed = s.norm(dim=-1)
        im = ax.imshow(speed.T, origin='lower', cmap='Blues', vmin=0, vmax=vmax, interpolation='bilinear')
        q = 2
        ax.quiver(xs[::q, ::q], ys[::q, ::q], s[::q, ::q, 0], s[::q, ::q, 1], color=TEXT, scale=vmax * 18,
                  width=0.004, alpha=0.75)
        ax.contour(rho[:, :, k].cpu().float().T, levels=[0.1], colors=[TEXT2], linewidths=1, linestyles='--')
        ax.set_ylim(-0.5, ytop)
        ax.set_title(title, fontsize=12, color=TEXT)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, shrink=0.55)
    cb.set_label('Speed (cells / step)', color=TEXT)
    cb.ax.tick_params(colors=TEXT2)
    cb.outline.set_visible(False)
    fig.suptitle('Flow after 40 steps, true β (vertical slice; dashed line = true smoke edge)',
                 x=0.02, ha='left', fontsize=14, color=TEXT)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='ref/results/figures/fig_data.json')
    ap.add_argument('--no-velocity', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args(argv)
    data = json.loads(Path(args.data).read_text())
    d = Path(args.data).parent
    fig_beta_fit(data, d / 'beta_fit.png')
    fig_loss_vs_beta(data, d / 'loss_vs_beta.png')
    fig_beta_error(data, d / 'beta_error.png')
    if not args.no_velocity:
        fig_velocity(data, d / 'velocity.png', args.device)
    print(f'wrote figures to {d}')


if __name__ == '__main__':
    main()
