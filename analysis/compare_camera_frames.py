"""Compare a saved RGB render with its observed camera frame on CPU."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path, background):
    with Image.open(path) as image:
        rgba = np.asarray(image.convert('RGBA'), dtype=np.float32) / 255.0
    alpha = rgba[..., 3:4]
    return rgba[..., :3] * alpha + background * (1 - alpha)


def pixel_metrics(observed, predicted):
    if observed.shape != predicted.shape:
        raise ValueError(f'Image sizes differ ({observed.shape[:2]} vs {predicted.shape[:2]} in height, width). '
                         'Export both images at the same resolution and crop.')
    difference = predicted - observed
    error = np.abs(difference).mean(axis=-1)
    mse = float(np.mean(difference ** 2))
    return error, {
        'rgb_l1': float(error.mean()),
        'rgb_mse': mse,
        'psnr_db': -10 * math.log10(mse) if mse else None,
        'identical_pixels': mse == 0,
    }


def save_comparison(observed, rendered, error, path, prediction_label='Saved render'):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 4.5), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    axes[0].imshow(observed)
    axes[1].imshow(rendered)
    heatmap = axes[2].imshow(error, cmap='magma', vmin=0,
                            vmax=max(float(error.max()), 1 / 255))
    for ax, title in zip(axes, ('Observed frame', prediction_label, 'Mean absolute RGB error')):
        ax.set_title(title)
        ax.set_axis_off()
    fig.colorbar(heatmap, ax=axes[2], shrink=0.75)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observed', type=Path, required=True)
    parser.add_argument('--rendered', type=Path, required=True)
    parser.add_argument('--background', choices=('black', 'white'), default='black',
                        help='Background for transparent pixels, matching the training run')
    parser.add_argument('--out', type=Path, default=Path('ref/results/camera_comparison.png'))
    args = parser.parse_args()

    background = float(args.background == 'white')
    try:
        observed = load_rgb(args.observed, background)
        rendered = load_rgb(args.rendered, background)
        error, metrics = pixel_metrics(observed, rendered)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    save_comparison(observed, rendered, error, args.out)
    print(json.dumps({
        'observed': str(args.observed),
        'rendered': str(args.rendered),
        'width': observed.shape[1],
        'height': observed.shape[0],
        **metrics,
    }, indent=2))
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
