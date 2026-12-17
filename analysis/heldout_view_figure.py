"""Figure of a held-out camera: observed vs Stage 1 vs Stage 2, with per-pixel error.

Stage 2 is rendered by replaying the saved --chain fit (as plan3_image_eval does; nothing is
fitted). Stage 1's render is the one its own evaluation saved
(full_reconstruction_evaluation/images/<split>/cam_*_frame_*_render.png), matched to the Stage 2
camera by its saved target image. The figure says whether Stage 1 trained on that camera.

    uv run --no-sync python -m analysis.heldout_view_figure results/stage2_chain_drift100_heldout_s0 \
        --out results/figures/heldout_s0_testview.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from analysis.visual_compare import INK, ORANGE, psnr, ramp, read_png, style


def stage1_render(baseline, split, frame, camera):
    """Stage 1's saved render [H, W, 3] in [0, 1] for (camera, frame)."""
    path = Path(baseline) / 'full_reconstruction_evaluation' / 'images' / split / \
        f'cam_{camera:03d}_frame_{frame:03d}_render.png'
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found')
    return read_png(path)


def to_8bit(image):
    """[H, W, 3] float -> the 8-bit image evaluate.py would save, back in [0, 1]."""
    return np.round(np.clip(image, 0.0, 1.0) * 255.0) / 255.0


def heldout_figure(rows, out, title):
    """rows: [(frame, observed, stage1, stage2)], each image [H, W, 3] in [0, 1]. Writes `out`."""
    import matplotlib.pyplot as plt
    cols = ['observed', 'Stage 1', 'Stage 2', '|error|, Stage 1', '|error|, Stage 2']
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.7 * len(cols), 2.9 * len(rows)),
                             squeeze=False, constrained_layout=True)
    err_map = ramp('err', ORANGE)
    for r, (t, obs, s1, s2) in enumerate(rows):
        errs = [np.abs(x - obs).mean(axis=2) for x in (s1, s2)]
        vmax = max(float(np.quantile(e, 0.995)) for e in errs) or 1.0
        for c, (img, note) in enumerate([(obs, None), (s1, f'{psnr(s1, obs):.2f} dB'),
                                         (s2, f'{psnr(s2, obs):.2f} dB')]):
            ax = axes[r, c]
            ax.imshow(np.clip(img, 0, 1))
            if note:
                ax.text(0.03, 0.03, note, transform=ax.transAxes, color=INK, fontsize=8,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.5))
        for k, e in enumerate(errs):
            im = axes[r, 3 + k].imshow(e, cmap=err_map, vmin=0, vmax=vmax)
        fig.colorbar(im, ax=axes[r, 3:].tolist(), shrink=0.8, label='mean |RGB error|')
        axes[r, 0].set_ylabel(f'frame {t}', color=INK)
    for c, name in enumerate(cols):
        axes[0, c].set_title(name, fontsize=9, color=INK)
    for ax in axes.ravel():
        style(ax)
    if title is not None:                   # None: no overall title (the paper caption says it)
        fig.suptitle(title, color=INK, fontsize=9)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches='tight' if title is None else None, pad_inches=0.03)
    plt.close(fig)


def main():
    import argparse

    import matplotlib
    matplotlib.use('Agg')
    from utils.security import harden_runtime
    harden_runtime()

    from analysis.plan3_image_eval import match_camera, replay_fit, stage1_saw_test_view, stage1_targets

    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('fit', type=Path, help='Stage 2 --chain output dir')
    p.add_argument('--frames', type=int, nargs='+', default=[1, 10, 20, 28])
    p.add_argument('--split', default='test', help='camera split to show (default: the held-out test view)')
    p.add_argument('--tolerance', type=float, default=0.1,
                   help='largest relative replay-vs-saved velocity difference allowed')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--no-title', action='store_true', help='no overall title above the panels')
    args = p.parse_args()
    if not torch.cuda.is_available():
        p.error('The camera renderer requires CUDA')

    from vortex_gaussians.train_vortex import appearance_at
    info = json.loads((args.fit / 'fit.json').read_text())
    baseline = Path(info['baseline'])
    if args.split == info.get('split', 'train'):
        p.error(f'{args.split} is the split Stage 2 was fitted on; choose the held-out one')
    setup, _, replay, check, appearance = replay_fit(args.fit, 'cuda')
    diff = check['max_relative_velocity_difference']
    if not diff <= args.tolerance:
        raise SystemExit(f'{args.fit}: the replay does not reproduce the saved rollout ({diff:.2e})')
    missing = [t for t in args.frames if t not in replay['states']]
    if missing:
        p.error(f'frames {missing} are not in the fit ({min(replay["states"])}–{max(replay["states"])})')
    cams = setup.load_cameras(args.frames, args.split)
    rows = []
    for t in args.frames:
        targets = stage1_targets(baseline, args.split, t)
        chosen = None
        for cam in cams.get(t) or []:
            match = match_camera(cam.original_image[:3], targets)
            if match is not None:
                chosen = (cam, match)
                break
        if chosen is None:
            raise SystemExit(f'frame {t}: no {args.split} camera matches a Stage 1 saved target')
        cam, match = chosen
        with torch.no_grad():
            image = setup.render(cam, appearance_at(appearance, t).view(setup.to_world(replay['states'][t].x)))
        s2 = to_8bit(image.permute(1, 2, 0).cpu().numpy())
        obs = to_8bit(cam.original_image[:3].permute(1, 2, 0).cpu().numpy())
        rows.append((t, obs, stage1_render(baseline, args.split, t, match), s2))
        print(f'frame {t}: Stage 1 {psnr(rows[-1][2], obs):.2f} dB, Stage 2 {psnr(s2, obs):.2f} dB')
    seen = 'Stage 1 trained on this camera' if stage1_saw_test_view(baseline) and args.split == 'test' \
        else 'neither stage trained on this camera'
    title = (f'{args.split} camera: {seen}\n'
             f'PSNR of this view, 8-bit images; {args.fit.name}, replay within {diff:.1e}')
    print(title)
    heldout_figure(rows, args.out, None if args.no_title else title)
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
