"""Isolate the 20-30% gap between autograd and finite differences in the Stage 2 beta gradient.

The full check (vortex_gaussians.train_vortex --fd-check) chains two parts: the vortex rollout
(beta -> particle positions) and the CUDA rasterizer (positions -> image L1). This script
checks each part on its own, on the same ScalarSyn window:

  1. rasterizer only: move the frame-0 Gaussians along a fixed direction d by s and compare
     the autograd slope dL/ds at s=0 with central differences for several step sizes. L is the
     summed image L1 over the frame-1 cameras. Directions: a uniform upward shift, random unit
     directions per particle, and the rollout's own first-step displacement direction.
  2. dynamics only: the full 10-frame rollout with the image loss replaced by a smooth one
     (a fixed random linear function of the positions at every frame), in float32 and float64.

If (1) shows the gap and (2) does not, the rasterizer's cutoffs (alpha < 1/255 skip, opacity
clamp, fixed 3-sigma footprint) make the image loss non-smooth in the positions, which the
analytic gradient does not see.

    uv run --no-sync python -m analysis.stage2_gradient_isolation \\
        --baseline log/stage1/orig_lam0.1/seed0_... --data-dir data/smoke/scalarsyn
Writes ref/results/stage2_gradient_isolation.json.
"""

from __future__ import annotations

import math

import torch

from vortex_gaussians.dynamics import VortexState
from vortex_gaussians.train_vortex import STATE_FIELDS, Window, finite_difference_check

EPS_DEFAULT = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3)


def directional_check(loss_fn, x0, direction, eps_list, scale=1.0):
    """Autograd slope of loss_fn(x0 + s * scale * direction) at s=0 vs central differences.

    loss_fn maps positions [N, 3] to a scalar tensor. eps is in units of s (so the
    displacement is eps * scale * direction). Returns a dict with relative errors per eps."""
    d = direction * scale
    s = torch.zeros((), dtype=x0.dtype, device=x0.device, requires_grad=True)
    loss = loss_fn(x0.detach() + s * d)
    (slope,) = torch.autograd.grad(loss, s)
    slope = float(slope)
    rows = []
    with torch.no_grad():
        for eps in eps_list:
            hi = float(loss_fn(x0 + eps * d))
            lo = float(loss_fn(x0 - eps * d))
            fd = (hi - lo) / (2 * eps)
            rows.append({'eps': eps, 'finite_difference': fd,
                         'relative_error': abs(slope - fd) / max(abs(slope), abs(fd), 1e-30)})
    return {'loss': float(loss.detach()), 'autograd': slope, 'fd': rows}


def smooth_observer(seed=0):
    """observe() with a smooth loss: per frame, a fixed random linear function of the centres.

    The weights for frame t are drawn once (generator seeded with seed + t) with one row per
    particle; the count grows with inflow, so draws are cached by (frame, count)."""
    cache = {}

    def weights(frame, n, like):
        key = (frame, n)
        if key not in cache:
            g = torch.Generator().manual_seed(seed + frame)
            cache[key] = torch.randn((n, 3), generator=g, dtype=torch.float64)
        return cache[key].to(like)

    def observe(frame, centres, need_grad):
        w = weights(frame, len(centres), centres)
        loss = float((centres.detach() * w).sum() / len(centres))
        return loss, (w / len(centres)) if need_grad else None
    return observe


def cast_window(window: Window, dtype) -> Window:
    def cast(state: VortexState):
        return VortexState(**{k: None if getattr(state, k) is None else getattr(state, k).to(dtype)
                              for k in STATE_FIELDS})
    return Window(window.start, window.frames, cast(window.initial),
                  {b: cast(g) for b, g in window.inflow.items()}, window.appearance)


def main():
    import argparse
    import json
    from pathlib import Path

    from utils.security import harden_runtime
    harden_runtime()

    import torch.nn.functional as F
    from vortex_gaussians import VortexFlow
    from vortex_gaussians.train_vortex import load_scalarsyn

    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--frames', type=int, default=10)
    p.add_argument('--substeps', type=int, default=4)
    p.add_argument('--beta', type=float, default=0.009)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=Path('ref/results/stage2_gradient_isolation.json'))
    args = p.parse_args()
    if not torch.cuda.is_available():
        p.error('The camera renderer requires CUDA')

    setup = load_scalarsyn(args.baseline, args.data_dir, 0, args.frames)
    window, cams = setup.window, setup.cameras
    report = {'baseline': str(args.baseline), 'frames': args.frames, 'substeps': args.substeps,
              'beta': args.beta, 'eps': list(EPS_DEFAULT)}

    # ---- 1. rasterizer only: frame-0 Gaussians observed by the frame-1 cameras -------------
    x0 = setup.to_world(window.initial.x).detach()
    n = window.initial.n
    typical = float(torch.exp(window.appearance.scaling[:n]).median())   # world units

    def image_loss(xyz):
        view = window.appearance.view(xyz)
        return sum(F.l1_loss(img := setup.render(c, view), c.original_image[:3].to(img)) for c in cams[1])

    g = torch.Generator().manual_seed(args.seed)
    random_dir = torch.randn(x0.shape, generator=g).to(x0)
    random_dir = random_dir / random_dir.norm(dim=-1, keepdim=True)
    up_world = setup.to_world(window.initial.x + window.initial.x.new_tensor([0.0, 1.0, 0.0])) - \
        setup.to_world(window.initial.x)
    up = up_world / up_world.norm(dim=-1, keepdim=True)
    flow = VortexFlow(setup.grid, 'free', beta_init=args.beta, fit_beta=False, device=setup.device)
    with torch.no_grad():
        moved = window.initial
        for _ in range(args.substeps):
            moved, _ = flow.step(moved, setup.dt / args.substeps)
        step_disp = setup.to_world(moved.x) - x0
    rollout_dir = step_disp / step_disp.norm(dim=-1).max().clamp_min(1e-30)

    report['rasterizer'] = {'typical_gaussian_scale': typical, 'particles': n,
                            'max_first_step_displacement': float(step_disp.norm(dim=-1).max())}
    for name, d in (('uniform_up', up), ('random_per_particle', random_dir), ('rollout_first_step', rollout_dir)):
        r = directional_check(image_loss, x0, d, EPS_DEFAULT, scale=typical)
        report['rasterizer'][name] = r
        print(f'rasterizer {name:20s} autograd {r["autograd"]:+.4e}  ' +
              '  '.join(f'eps {row["eps"]:g}: {row["relative_error"]:.1%}' for row in r['fd']))

    # ---- 2. dynamics only: smooth loss through the full rollout ------------------------------
    report['dynamics'] = {}
    for dtype in (torch.float32, torch.float64):
        name = str(dtype).split('.')[-1]
        w = cast_window(window, dtype)
        rows = []
        for eps in (1e-1, 1e-2, 1e-3):
            f = VortexFlow(setup.grid, 'free', beta_init=args.beta, device=setup.device, dtype=dtype)
            rows.append(finite_difference_check(f, w, setup.dt, smooth_observer(args.seed), eps=eps,
                                                substeps=args.substeps, checkpoint=True))
        report['dynamics'][name] = rows
        print(f'dynamics {name}: ' + '  '.join(f'eps {r["eps"]:g}: {r["relative_error"]:.2e}' for r in rows))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
