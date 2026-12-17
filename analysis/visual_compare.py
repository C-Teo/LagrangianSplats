"""Side-by-side figures of saved Stage 2 fits: rendered images and mid-depth velocity slices.

Reads only saved outputs (rendered_/observed_*.png, velocity_grids.pt, the Stage 1 baseline's
per-frame velocity) and the GT volumes; nothing is fitted or rolled out.

    uv run --no-sync python -m analysis.visual_compare \
        results/stage2_chain_brange_s0 results/stage2_chain_vcorr1e4_s0 results/stage2_chain_vcorr1e4_w100_s0 \
        --labels "no field" "v_corr, weight 1" "v_corr, weight 100" --out results/figures/vcorr
"""
import json
from pathlib import Path

import numpy as np
import torch

# Sequential ramps (light -> dark): blue for speed, orange for image error.
BLUE = ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e']
ORANGE = ['#ffffff', '#fde3c8', '#f9b87a', '#f08a2c', '#c4610f', '#7f3b05']
INK, MUTED = '#1f1f1f', '#6b6b6b'


def ramp(name, colors):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)


def read_png(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 10 * np.log10(1.0 / mse) if mse > 0 else float('inf')


def style(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def image_figure(fits, labels, frames, out, title=True):
    import matplotlib.pyplot as plt
    cols = ['observed'] + labels + [f'|error|, {l}' for l in labels]
    fig, axes = plt.subplots(len(frames), len(cols), figsize=(2.1 * len(cols), 2.4 * len(frames)),
                             squeeze=False, constrained_layout=True)
    err_map = ramp('err', ORANGE)
    for r, t in enumerate(frames):
        obs = read_png(fits[0] / f'observed_{t:03d}.png')
        renders = [read_png(f / f'rendered_{t:03d}.png') for f in fits]
        errs = [np.abs(x - obs).mean(axis=2) for x in renders]
        vmax = max(float(np.quantile(e, 0.995)) for e in errs) or 1.0
        panels = [(obs, None)] + [(x, f'{psnr(x, obs):.2f} dB') for x in renders]
        for c, (img, note) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(np.clip(img, 0, 1))
            if note:
                ax.text(0.03, 0.03, note, transform=ax.transAxes, color=INK, fontsize=8,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.5))
        for k, e in enumerate(errs):
            ax = axes[r, 1 + len(fits) + k]
            im = ax.imshow(e, cmap=err_map, vmin=0, vmax=vmax)
        fig.colorbar(im, ax=axes[r, 1 + len(fits):].tolist(), shrink=0.8, label='mean |RGB error|')
        axes[r, 0].set_ylabel(f'frame {t}', color=INK)
    for c, name in enumerate(cols):
        axes[0, c].set_title(name, fontsize=9, color=INK)
    for ax in axes.ravel():
        style(ax)
    if title:
        fig.suptitle('Rendered vs observed, one training camera (PSNR on this view only)', color=INK)
    fig.savefig(out, dpi=130, bbox_inches=None if title else 'tight', pad_inches=0.03)
    plt.close(fig)


def eval_scores(path, fit):
    """Whole-volume per-frame (mse, cosine) for a fit from a plan3_velocity_eval JSON, if given."""
    if path is None or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text())
    for entry in data.get('fits', data.get('results', [])):
        if Path(entry.get('fit', '')).name == Path(fit).name:
            return {r['frame']: (r['stage2']['mse'], r['stage2']['cosine'])
                    for r in entry.get('per_frame', [])}
    return {}


def velocity_figure(fits, labels, frames, out, device, evals, title=True):
    import matplotlib.pyplot as plt
    from analysis.plan3_velocity_eval import (grid_points, load_gt, sample_stage2, stage1_velocity,
                                              stage2_frames)

    info = json.loads((fits[0] / 'fit.json').read_text())
    baseline = Path(info['baseline'])
    cfg = json.loads((baseline / 'args.json').read_text())
    lengths = tuple(int(cfg[k]) for k in ('Nx', 'Ny', 'Nz'))
    points = grid_points(lengths)
    nx, ny, nz = lengths
    zc = nz // 2
    keep = points[:, 2].round().long() == zc                      # mid-depth slice only
    if keep.sum() != nx * ny:
        keep = torch.zeros(len(points), dtype=torch.bool)
        keep.view(nx, ny, nz)[:, :, zc] = True
    pts = points[keep]

    def as_slice(flat):                                           # [nx*ny, 3] (x-major) -> [ny, nx, 3]
        return np.asarray(flat).reshape(nx, ny, 3).transpose(1, 0, 2)

    saved = [torch.load(f / 'velocity_grids.pt', map_location='cpu', weights_only=True) for f in fits]
    scores = [eval_scores(e, f) for e, f in zip(evals, fits)] if evals else [{} for _ in fits]
    with_corr = [k for k, s in enumerate(saved) if 'velocity_vortex' in s]
    cols = ['GT', 'Stage 1'] + labels + [f'v_corr alone ({labels[k].split(", ")[-1]})' for k in with_corr]
    fig, axes = plt.subplots(len(frames), len(cols), figsize=(2.2 * len(cols), 3.0 * len(frames)),
                             squeeze=False, constrained_layout=True)
    speed_map, corr_map = ramp('speed', BLUE), ramp('corr', ORANGE)
    yy, xx = np.mgrid[0:ny, 0:nx]
    step = 8
    for r, t in enumerate(frames):
        vel_gt, dens = load_gt((cfg['gt_prefix'], cfg['gt_prefix_vel']), (cfg['gt_ext'], cfg['gt_ext_vel']), t, lengths)
        dens = np.squeeze(dens)
        gt = vel_gt[zc]                                           # (y, x, 3)
        mask = dens[zc] > 0
        s1 = as_slice(stage1_velocity(baseline / 'frame_velocities' / f'frame_{t:03d}_velocity.pth', pts, device).numpy())
        fields = [(gt, None), (s1, None)]
        for k, s in enumerate(saved):
            v = as_slice(sample_stage2(stage2_frames(s)[t], s['h'], s.get('origin', 0.0), pts).numpy())
            sc = scores[k].get(t)
            fields.append((v, f'MSE {sc[0]:.3f}, cos {sc[1]:.2f}' if sc else None))
        for k in with_corr:
            s = saved[k]
            total = stage2_frames(s)[t]
            corr = total - stage2_frames(s, 'vortex')[t]
            fields.append((as_slice(sample_stage2(corr, s['h'], s.get('origin', 0.0), pts).numpy()), None))
        vmax = float(np.quantile(np.linalg.norm(gt, axis=2)[mask], 0.99)) if mask.any() else 1.0
        n_main = 2 + len(saved)
        corr_speeds = [np.linalg.norm(v, axis=2) for v, _ in fields[n_main:]]
        cmax = max((float(np.quantile(c, 0.995)) for c in corr_speeds), default=0.0) or 1.0
        for c, (v, note) in enumerate(fields):
            ax = axes[r, c]
            speed = np.linalg.norm(v, axis=2)
            is_corr = c >= n_main
            scale = cmax if is_corr else vmax
            im_c = ax.imshow(speed, origin='lower', cmap=corr_map if is_corr else speed_map, vmin=0, vmax=scale)
            if is_corr:
                im_corr = im_c
            else:
                im = im_c
            ax.contour(mask.astype(float), levels=[0.5], colors=MUTED, linewidths=0.6)
            sub = (slice(step // 2, None, step), slice(step // 2, None, step))
            m = mask[sub]
            ax.quiver(xx[sub][m], yy[sub][m], v[..., 0][sub][m], v[..., 1][sub][m], color=INK,
                      angles='xy', scale_units='xy', scale=scale / (0.9 * step), width=0.006)
            if note:
                ax.text(0.03, 0.97, note, transform=ax.transAxes, va='top', color=INK, fontsize=7,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.5))
        fig.colorbar(im, ax=axes[r, :n_main].tolist(), shrink=0.8, label='speed')
        if with_corr:
            fig.colorbar(im_corr, ax=axes[r, n_main:].tolist(), shrink=0.8, label='v_corr speed (own scale)')
        axes[r, 0].set_ylabel(f'frame {t}', color=INK)
    for c, name in enumerate(cols):
        axes[0, c].set_title(name, fontsize=9, color=INK)
    for ax in axes.ravel():
        style(ax)
    if title:
        fig.suptitle(f'Velocity, mid-depth slice z = {zc}. Colour: speed; arrows: in-plane velocity;\n'
                     'grey line: GT smoke boundary. Scores: whole volume, this frame', color=INK, fontsize=10)
    fig.savefig(out, dpi=130, bbox_inches=None if title else 'tight', pad_inches=0.03)
    plt.close(fig)


def main():
    import argparse

    import matplotlib
    matplotlib.use('Agg')
    from utils.security import harden_runtime
    harden_runtime()

    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('fits', type=Path, nargs='+', help='Stage 2 output dirs on the same baseline')
    p.add_argument('--labels', nargs='+', required=True)
    p.add_argument('--evals', nargs='+', default=None,
                   help='plan3_velocity_eval JSON per fit, for per-frame scores on the panels')
    p.add_argument('--image-frames', type=int, nargs='+', default=[1, 10, 20, 28])
    p.add_argument('--velocity-frames', type=int, nargs='+', default=[5, 15, 25])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', type=Path, required=True, help='output prefix')
    p.add_argument('--no-title', action='store_true', help='no overall title above the panels')
    args = p.parse_args()
    if len(args.labels) != len(args.fits) or (args.evals and len(args.evals) != len(args.fits)):
        p.error('give one label (and one eval JSON, if any) per fit')
    bases = {json.loads((f / 'fit.json').read_text())['baseline'] for f in args.fits}
    if len(bases) != 1:
        p.error(f'fits use different Stage 1 baselines: {sorted(bases)}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    image_figure(args.fits, args.labels, args.image_frames, Path(f'{args.out}_images.png'), not args.no_title)
    velocity_figure(args.fits, args.labels, args.velocity_frames, Path(f'{args.out}_velocity.png'),
                    args.device, args.evals, not args.no_title)
    print(f'Wrote {args.out}_images.png and {args.out}_velocity.png')


if __name__ == '__main__':
    main()
