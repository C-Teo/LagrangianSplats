"""Teaser figure: the training views a forecast fit saw, then the held-out camera on unseen frames.

Left: the training cameras at the last fitted frame. Right, for a few predicted frames: the held-out
camera's observed image, the smoke frozen at the last fitted frame (the no-dynamics reference of
train_vortex --predict) and the vortex-Gaussian forecast, each with its PSNR.

The forecast is rebuilt by replaying the saved --predict fit (initial flow, fitted beta, appearance
drift; nothing is fitted). The replay must reproduce the saved velocity grids and the fit's own
per-frame PSNR on the held-out camera before anything is drawn.

    uv run --no-sync python -m analysis.teaser_figure results/stage2_forecast_drift100_heldout_s1 \\
        --frames 16 22 28 --out results/figures/teaser.pdf
Writes the .pdf and a .png next to it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from analysis.visual_compare import INK, psnr, style


def crop_box(images, threshold=0.02, margin=6):
    """(top, bottom, left, right) bounding all pixels brighter than `threshold` in any image."""
    mask = np.zeros(images[0].shape[:2], dtype=bool)
    for img in images:
        mask |= img.max(axis=2) > threshold
    if not mask.any():
        return 0, mask.shape[0], 0, mask.shape[1]
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    h, w = mask.shape
    return (max(rows[0] - margin, 0), min(rows[-1] + 1 + margin, h),
            max(cols[0] - margin, 0), min(cols[-1] + 1 + margin, w))


def crop(img, box):
    t, b, l, r = box
    return img[t:b, l:r]


def teaser_figure(inputs, columns, out, *, fit_end, width=6.9):
    """inputs: training-view images [H, W, 3] at frame fit_end.
    columns: [(frame, observed, frozen, forecast)] on the held-out camera, images in [0, 1].
    PSNR is scored on the full images, before cropping to the smoke. One strip: the training
    views (two rows), then observed / frozen / forecast for each frame, all at the same height.
    Writes `out` (and a .png next to a .pdf)."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    scores = [(psnr(frozen, obs), psnr(ours, obs)) for _, obs, frozen, ours in columns]
    inputs = [crop(img, crop_box([img])) for img in inputs]
    box = crop_box([im for _, *ims in columns for im in ims])
    columns = [(t, *(crop(im, box) for im in ims)) for t, *ims in columns]
    n_in, n_col = len(inputs), len(columns)
    in_cols = (n_in + 1) // 2
    a_in = max(im.shape[1] / im.shape[0] for im in inputs)        # width / height
    a_out = columns[0][1].shape[1] / columns[0][1].shape[0]
    gap = 0.12
    units = [in_cols * a_in / 2, gap] + sum(([3 * a_out, gap] for _ in range(n_col)), [])[:-1]
    left, right, top_pad = 0.01, 0.01, 0.45                         # inches
    strip = (width - left - right) / sum(units)                     # strip height, inches
    fig = plt.figure(figsize=(width, strip + top_pad))
    gs = GridSpec(1, len(units), figure=fig, width_ratios=units, left=left / width, right=1 - right / width,
                  top=strip / (strip + top_pad), bottom=0.0, wspace=0.0)
    sub = gs[0, 0].subgridspec(2, in_cols, wspace=0.03, hspace=0.03)
    in_axes = []
    for k, img in enumerate(inputs):                                # training views, two rows
        ax = fig.add_subplot(sub[k % 2, k // 2])
        ax.imshow(np.clip(img, 0, 1), aspect='auto')
        style(ax)
        in_axes.append(ax)
    names = ['observed', f'frozen at {fit_end}', 'ours']
    groups = []
    for c, ((t, obs, frozen, ours), (p_frozen, p_ours)) in enumerate(zip(columns, scores)):
        g = gs[0, 2 + 2 * c].subgridspec(1, 3, wspace=0.03)
        axes = []
        for r, (img, note) in enumerate(((obs, None), (frozen, p_frozen), (ours, p_ours))):
            ax = fig.add_subplot(g[0, r])
            ax.imshow(np.clip(img, 0, 1), aspect='auto')
            style(ax)
            ax.set_title(names[r], fontsize=6, color=INK, pad=1.5)
            if note is not None:
                ax.text(0.5, 0.02, f'{note:.1f} dB', transform=ax.transAxes, color=INK, fontsize=6,
                        ha='center', va='bottom',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.8))
            axes.append(ax)
        groups.append((t, axes))

    def span(axes):
        boxes = [a.get_position() for a in axes]
        return (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2

    y = 1 - 0.13 / (strip + top_pad)
    fig.text(span(in_axes), y, f'input: {n_in} views,\nframes 0–{fit_end}', ha='center', va='center',
             color=INK, fontsize=7)
    for t, axes in groups:
        fig.text(span(axes), y, f'held-out camera, frame {t}\n({t - fit_end} frames after the last image)', ha='center',
                 va='center', color=INK, fontsize=7)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    if out.suffix == '.pdf':
        fig.savefig(out.with_suffix('.png'), dpi=200)
    plt.close(fig)
    return scores


def replay_forecast(fit, device):
    """Rebuild a train_vortex --predict fit's rollout at its fitted beta.

    Returns (setup, full, states {frame: state}, frozen {frame: centres}, appearance, info)."""
    from analysis.plan3_image_eval import load_flow
    from vortex_gaussians.model import VortexFlow
    from vortex_gaussians.train_vortex import (frozen_positions, image_observer, load_scalarsyn, window_loss,
                                               with_initial_circulation)

    info = json.loads((fit / 'fit.json').read_text())
    if not info.get('predict') or 'prediction' not in info:
        raise SystemExit(f'{fit} is not a --predict fit')
    if info.get('chain') or info.get('band') or info.get('velocity_correction') or info.get('inflow_jet'):
        raise SystemExit(f'{fit}: only plain forecast fits (no chain, band, v_corr or jet) are supported')
    if info.get('forcing', 'splat') != 'splat' or info.get('nu_init') or info.get('fit_nu'):
        raise SystemExit(f'{fit}: only splat forcing without viscosity can be replayed')
    if info.get('prediction_error'):
        raise SystemExit(f'{fit}: the prediction rollout failed ({info["prediction_error"]})')
    baseline = Path(info['baseline'])
    cfg = json.loads((baseline / 'args.json').read_text())
    grid_scale = round(int(cfg['Nx']) / int(info['grid'][0]))
    start, frames, predict = int(info['start']), int(info['frames']), int(info['predict'])
    setup = load_scalarsyn(baseline, info.get('data_dir'), start, frames + predict, grid_scale=grid_scale,
                           rho_scale=info['rho_scale'], split=info.get('split', 'train'),
                           inflow=bool(info.get('inflow_births')), fill_inflow=bool(info.get('filled_inflow_births')))
    if list(setup.grid.shape) != list(info['grid']):
        raise SystemExit(f'{fit}: grid {setup.grid.shape} does not match the fit ({info["grid"]})')
    full = setup.window
    if (fit / 'initial_flow.pt').exists():
        initial = load_flow(fit / 'initial_flow.pt', setup.grid, setup.device)
        with torch.no_grad():
            full = with_initial_circulation(full, initial(full.initial.x))
    appearance = full.appearance
    if info.get('appearance_drift'):
        from vortex_gaussians.appearance_drift import AppearanceDrift
        appearance = AppearanceDrift.from_state(
            torch.load(fit / 'appearance_drift.pt', map_location='cpu', weights_only=True), full.appearance)
    flow = VortexFlow(setup.grid, info['boundary'], beta_init=float(info['final']['beta']), device=setup.device,
                      volume_max=info.get('volume_max'), torque_inside_only=info.get('torque_inside_only', False),
                      stretch_rate_max=info.get('stretch_rate_max'), gamma_clip=info.get('gamma_clip'))
    observe = image_observer(setup.cameras, appearance, setup.render, setup.to_world)
    with torch.no_grad():
        _, _, states = window_loss(flow, full, setup.dt, observe, backward=False, keep_states=True,
                                   substeps=info['substeps'], integrator=info.get('integrator', 'midpoint'),
                                   max_cfl=info.get('max_cfl'), max_substeps=info.get('max_substeps', 64))
        states = {start + 1 + k: s for k, s in enumerate(states)}
        saved = torch.load(fit / 'velocity_grids.pt', map_location='cpu', weights_only=True)['velocity']
        diff = max(float((flow.fields(states[int(t)])['v'].cpu() - v).abs().max() / v.abs().max().clamp_min(1e-12))
                   for t, v in saved.items())
    frozen = frozen_positions(full, frames, states[start + frames].x)
    return setup, full, states, frozen, appearance, info, diff


def main():
    import argparse

    import matplotlib
    matplotlib.use('Agg')
    from utils.security import harden_runtime
    harden_runtime()
    from vortex_gaussians.train_vortex import appearance_at

    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('fit', type=Path, help='train_vortex --predict output dir')
    p.add_argument('--frames', type=int, nargs='+', default=[16, 22, 28], help='predicted frames to show')
    p.add_argument('--tolerance', type=float, default=0.01,
                   help='largest relative replay-vs-saved velocity difference allowed')
    p.add_argument('--psnr-tolerance', type=float, default=0.05,
                   help='largest replay-vs-fit.json PSNR difference (dB) allowed on the held-out camera')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if not torch.cuda.is_available():
        p.error('The camera renderer requires CUDA')

    setup, full, states, frozen, appearance, info, diff = replay_forecast(args.fit, 'cuda')
    if not diff <= args.tolerance:
        raise SystemExit(f'{args.fit}: the replay does not reproduce the saved velocity ({diff:.2e})')
    fit_end = int(info['start']) + int(info['frames'])
    bad = [t for t in args.frames if t not in frozen]
    if bad:
        p.error(f'frames {bad} are not predicted frames ({min(frozen)}–{max(frozen)})')
    held = 'test' if info.get('split', 'train') == 'train' else 'train'
    test_cams = setup.load_cameras(args.frames, held)
    saved = info['prediction'][held]

    def render(cam, t, x):
        with torch.no_grad():
            img = setup.render(cam, appearance_at(appearance, t).view(setup.to_world(x))).clamp(0, 1)
        return img.permute(1, 2, 0).cpu().numpy().astype(np.float64)

    columns = []
    for t in args.frames:
        cams = test_cams.get(t) or []
        if len(cams) != 1:
            raise SystemExit(f'frame {t}: expected one {held} camera, found {len(cams)}')
        cam = cams[0]
        obs = cam.original_image[:3].clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float64)
        ours, still = render(cam, t, states[t].x), render(cam, t, frozen[t])
        for name, img in (('rollout', ours), ('frozen', still)):
            ref = saved[name][str(t)]['psnr']
            if abs(psnr(img, obs) - ref) > args.psnr_tolerance:
                raise SystemExit(f'frame {t} {name}: replay {psnr(img, obs):.3f} dB vs fit.json {ref:.3f} dB')
        print(f'frame {t}: frozen {psnr(still, obs):.2f} dB, forecast {psnr(ours, obs):.2f} dB (match fit.json)')
        columns.append((t, obs, still, ours))
    inputs = [c.original_image[:3].clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float64)
              for c in setup.cameras[fit_end]]
    teaser_figure(inputs, columns, args.out, fit_end=fit_end)
    print(f'replay within {diff:.1e}; wrote {args.out}')


if __name__ == '__main__':
    main()
