"""Which particles blow up in long Stage 2 rollouts, and why?

Rolls a Stage 2 window out at a fixed beta (no rendering, no gradient) and, after every
frame, records for the particles with the largest circulation |Gamma|: their group (initial
or inflow birth), volume V = mass / rho(x) as the torque uses it, the splat density at x
(the floor is flow.rho_floor), mass, position, whether they are inside the grid, and the
two sources of dGamma/dt: baroclinic beta * V * |grad rho x e_up| and stretching |(Gamma.grad) v|.
Also the percentiles of V and |Gamma| over all particles, and how many particles sit at the
density floor or outside the grid, and how many sit at the circulation clip (|Gamma| at
--gamma-clip, i.e. the clip is active for them).

--initial-flow loads a learned initial flow (initial_flow.pt from train_vortex --learn-initial)
so the fixed Stage 2 configuration can be checked:

    uv run --no-sync python -m analysis.stage2_blowup_diagnostic --baseline log/stage1/... \\
        --frames 20 --beta 0.0075 --initial-flow results/<fit>/initial_flow.pt \\
        --torque-inside-only --stretch-rate-max 1.0 --gamma-clip 85 --tag <name>

    uv run --no-sync python -m analysis.stage2_blowup_diagnostic --baseline log/stage1/... \\
        --frames 20 --beta 0.008 --init-circulation gt
Writes results/stage2_blowup_diagnostic[_<tag>].json.
"""

from __future__ import annotations

import torch

QUANTILES = (0.5, 0.9, 0.99, 0.999, 1.0)


def at_clip(gamma_norm: torch.Tensor, clip: float | None, rtol: float = 1e-4) -> torch.Tensor:
    """Boolean mask of particles whose |Gamma| sits at the clip (clip_norm scaled them down)."""
    if clip is None:
        return torch.zeros_like(gamma_norm, dtype=torch.bool)
    return gamma_norm >= clip * (1 - rtol)


def group_labels(window) -> list[str]:
    """Label per particle in state order: 'initial' then 'birth<t>' for each inflow group."""
    labels = ['initial'] * window.initial.n
    for birth, g in sorted(window.inflow.items()):
        labels += [f'birth{birth}'] * g.n
    return labels


def particle_terms(flow, state):
    """Per-particle quantities that drive dGamma/dt (as in VortexFlow.rates)."""
    from vortex_gaussians.dynamics import baroclinic, stretching
    from vortex_gaussians.splat import grid_gradient, sample_trilinear
    f = flow.fields(state)
    x, grid = state.x, flow.grid
    rho_x = sample_trilinear(f['rho'], x, grid)
    vol = flow.volumes(state, rho_x)
    grad_rho = sample_trilinear(grid_gradient(f['rho'], grid), x, grid)
    grad_v = sample_trilinear(f['grad'].reshape(*grid.shape, 9), x, grid).view(-1, 3, 3)
    return {
        'gamma': state.gamma.norm(dim=-1),
        'volume': vol,
        'rho_x': rho_x,
        'mass': state.mass,
        'torque': flow.beta.abs() * vol * baroclinic(grad_rho, flow.up_axis).norm(dim=-1),
        'stretch': stretching(grad_v, state.gamma).norm(dim=-1),
        'speed': sample_trilinear(f['v'], x, grid).norm(dim=-1),
        'inside': grid.inside(x),
        'grid_max_speed': float(f['v'].norm(dim=-1).max()),
    }


def frame_report(flow, state, labels, top=10):
    t = particle_terms(flow, state)
    q = torch.tensor(QUANTILES, dtype=t['volume'].dtype, device=t['volume'].device)
    floor = t['rho_x'] <= flow.rho_floor
    clipped = at_clip(t['gamma'], flow.gamma_clip)
    order = torch.argsort(t['gamma'], descending=True)
    top_idx = order[:top]
    top50 = order[:50]
    rows = []
    for i in top_idx.tolist():
        rows.append({'index': i, 'group': labels[i], 'gamma': float(t['gamma'][i]), 'volume': float(t['volume'][i]),
                     'rho_x': float(t['rho_x'][i]), 'mass': float(t['mass'][i]), 'x': state.x[i].tolist(),
                     'inside': bool(t['inside'][i]), 'torque': float(t['torque'][i]),
                     'stretch': float(t['stretch'][i]), 'speed': float(t['speed'][i])})
    return {
        'particles': state.n,
        'grid_max_speed': t['grid_max_speed'],
        'gamma_quantiles': torch.quantile(t['gamma'].double(), q.double()).tolist(),
        'volume_quantiles': torch.quantile(t['volume'].double(), q.double()).tolist(),
        'mass_quantiles': torch.quantile(t['mass'].double(), q.double()).tolist(),
        'at_density_floor': int(floor.sum()),
        'outside_grid': int((~t['inside']).sum()),
        'at_gamma_clip': int(clipped.sum()),
        'at_gamma_clip_groups': {g: sum(labels[i] == g for i in torch.where(clipped)[0].tolist())
                                 for g in sorted({labels[i] for i in torch.where(clipped)[0].tolist()})},
        'top50_at_floor': int(floor[top50].sum()),
        'top50_outside': int((~t['inside'][top50]).sum()),
        'top50_groups': {g: sum(labels[i] == g for i in top50.tolist()) for g in sorted({labels[i] for i in top50.tolist()})},
        'top': rows,
    }


def main():
    import argparse
    import json
    import math
    from pathlib import Path

    from utils.security import harden_runtime
    harden_runtime()

    from vortex_gaussians import VortexFlow
    from vortex_gaussians.train_vortex import gt_circulation, gt_frames, load_scalarsyn, window_loss, \
        with_initial_circulation

    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--frames', type=int, default=20)
    p.add_argument('--beta', type=float, default=0.008)
    p.add_argument('--init-circulation', choices=('zero', 'gt'), default='gt')
    p.add_argument('--gt-dir', type=Path, default=None,
                   help="GT for --init-circulation gt (default: from the baseline's args.json)")
    p.add_argument('--substeps', type=int, default=6)
    p.add_argument('--max-cfl', type=float, default=0.5)
    p.add_argument('--max-substeps', type=int, default=64)
    p.add_argument('--volume-max', type=float)
    p.add_argument('--torque-inside-only', action='store_true')
    p.add_argument('--stretch-rate-max', type=float)
    p.add_argument('--gamma-clip', type=float)
    p.add_argument('--fill-missing-inflow', action='store_true')
    p.add_argument('--initial-flow', type=Path,
                   help='Learned initial flow (initial_flow.pt); overrides --init-circulation')
    p.add_argument('--tag', default='')
    args = p.parse_args()
    if not torch.cuda.is_available():
        p.error('The ScalarSyn loader requires CUDA')
    if not (math.isfinite(args.beta) and args.frames > 0):
        p.error('Need a finite beta and a positive frame count')

    setup = load_scalarsyn(args.baseline, args.data_dir, args.start, args.frames, max_cameras=1,
                           fill_inflow=args.fill_missing_inflow)
    window, grid = setup.window, setup.grid
    if args.initial_flow:
        from vortex_gaussians.initial_flow import InitialFlow
        saved = torch.load(args.initial_flow, map_location=setup.device, weights_only=True)  # our own output
        initial = InitialFlow(grid, int(saved['factor']), trainable=False, device=setup.device)
        if tuple(saved['u'].shape) != tuple(initial.u.shape):
            p.error(f"Initial flow {tuple(saved['u'].shape)} does not match the grid ({tuple(initial.u.shape)})")
        with torch.no_grad():
            initial.u.copy_(saved['u'])
            window = with_initial_circulation(window, initial(window.initial.x))
    elif args.init_circulation == 'gt':
        from analysis.stage2_velocity_eval import gt_velocity_dir
        gt_dir = gt_velocity_dir(setup.settings, args.baseline, args.gt_dir)   # the scene's own GT, or exit
        gt = gt_frames(gt_dir, [args.start], setup.lengths, 2, setup.device)
        window = with_initial_circulation(window, gt_circulation(window.initial.x, gt[args.start][0], grid))
    flow = VortexFlow(grid, 'free', beta_init=args.beta, fit_beta=False, device=setup.device,
                      volume_max=args.volume_max, torque_inside_only=args.torque_inside_only,
                      stretch_rate_max=args.stretch_rate_max, gamma_clip=args.gamma_clip)
    labels = group_labels(window)

    report = {'baseline': str(args.baseline), 'start': args.start, 'frames': args.frames, 'beta': args.beta,
              'filled_inflow': setup.filled_inflow,
              'init_circulation': 'learned' if args.initial_flow else args.init_circulation,
              'initial_flow': str(args.initial_flow) if args.initial_flow else None, 'rho_floor': flow.rho_floor,
              'volume_max': flow.volume_max, 'gamma_clip': flow.gamma_clip,
              'torque_inside_only': flow.torque_inside_only, 'stretch_rate_max': flow.stretch_rate_max,
              'quantiles': list(QUANTILES)}
    with torch.no_grad():
        report['initial'] = frame_report(flow, window.initial, labels)
        blank = lambda frame, centres, need_grad: (0.0, None)
        frames = {}
        # Step one frame at a time (as window_loss does) so a divergence still leaves the earlier frames.
        for k in range(1, args.frames + 1):
            try:
                _, records, states = window_loss(flow, window.truncate(k), setup.dt, blank, backward=False,
                                                 keep_states=True, substeps=args.substeps, max_cfl=args.max_cfl,
                                                 max_substeps=args.max_substeps)
            except RuntimeError as exc:
                report['diverged'] = {'frame': args.start + k, 'error': str(exc)}
                print(f'diverged at frame {args.start + k}: {exc}')
                break
            frame = args.start + k
            r = frame_report(flow, states[-1], labels)
            r['substeps'] = records[-1]['substeps']
            frames[frame] = r
            top = r['top'][0]
            print(f"frame {frame}: max|G| {r['gamma_quantiles'][-1]:.1f} (p99 {r['gamma_quantiles'][2]:.2f}), "
                  f"V p50/p99/max {r['volume_quantiles'][0]:.3g}/{r['volume_quantiles'][2]:.3g}/"
                  f"{r['volume_quantiles'][-1]:.3g}, floor {r['at_density_floor']}, outside {r['outside_grid']}, "
                  f"at clip {r['at_gamma_clip']} {r['at_gamma_clip_groups']}; "
                  f"top: {top['group']} V {top['volume']:.3g} rho {top['rho_x']:.3g} torque {top['torque']:.3g} "
                  f"stretch {top['stretch']:.3g} inside {top['inside']} y {top['x'][1]:.1f}; "
                  f"top50 at floor {r['top50_at_floor']}, outside {r['top50_outside']}, groups {r['top50_groups']}")
        report['frames'] = frames
    out = Path('results') / f"stage2_blowup_diagnostic{'_' + args.tag if args.tag else ''}.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
