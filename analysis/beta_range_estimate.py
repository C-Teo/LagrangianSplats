"""A GT-free estimate of the buoyancy coefficient beta from the observed smoke motion.

In the vortex model the baroclinic torque is dGamma/dt = V beta (grad rho x e_up), i.e. the
Boussinesq vorticity source grad b x e_up with buoyant acceleration b = beta * rho. Only the
product b matters physically: the fitted beta scales as 1 / rho_scale, and so does every estimate
here, because rho is computed with the trainer's own splat and rho_scale. No GT velocity, GT
density or GT beta is used.

The smoke's position over time is what the cameras determine well: Stage 1 reproduces the
images at ~47 dB, so its per-frame Gaussians (frame_gaussians/) are a good record of where the
smoke is, even though its velocity is not. Individual Gaussian trajectories are not trusted, only
the smoke density they splat to (the trainer's splat, density_sigma = h) at each frame. Particle
statistics are not used either: Stage 1 also places faint, broad Gaussians over the whole box
whose summed mass rivals the plume's, so mass percentiles track them rather than the smoke. They
stay below ~2 % of the plume's peak density, so a density threshold separates the two:

  threshold      a fraction of the first frame's peak density (so independent of rho_scale and of
                 the source's later pile-up); several fractions are reported
  front height   the top of the region above the threshold (interpolated between grid nodes)
  cap            the above-threshold cells within `band` of the front; R = sqrt(footprint / pi)
                 from its horizontal footprint, rho_cap its mean density

From the front height h(t) (t in model time, sim_steps per frame):

  acceleration   a from a quadratic fit over the first frames. A buoyant parcel cannot
                 accelerate faster than its buoyancy; added mass and drag only slow it, so
                 b >= a and beta >= a / rho_cap (a lower bound).
  rise speed     U from a linear fit over the later frames. A buoyant cap of radius R rises at
                 U = C sqrt(b R) with C of order one (thermals and starting-plume heads), so
                 beta = U^2 / (C^2 rho_cap R); C in [C_LO, C_HI] gives a range.

    uv run --no-sync python -m analysis.beta_range_estimate log/stage1/... [--frames 0 20]
Writes results/beta_range_estimate.json and .md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

C_LO, C_HI = 0.5, 1.2          # U = C sqrt(b R): order-one constant, taken generously wide
UP = 1                          # the vortex model's up axis (VortexFlow up_axis)


def plume_profile(rho, h, threshold, band, up=UP):
    """Front height, cap radius and cap density of one frame's density grid (see the module doc).
    Node i is at height i * h. None if no cell exceeds the threshold."""
    rho = torch.as_tensor(rho).double()
    rho = rho.movedim(up, 0)                                  # [height, a, b]
    above = rho > threshold
    layers = above.flatten(1).any(1).nonzero().flatten()
    if not len(layers):
        return None
    j = int(layers.max())
    front = j * h
    if j + 1 < rho.shape[0]:                                  # linear crossing of the layer maxima
        top, nxt = float(rho[j].max()), float(rho[j + 1].max())
        front += h * (top - threshold) / (top - nxt)
    lo = max(0, math.ceil((front - band) / h))
    cap = above[lo:j + 1]
    footprint = int(cap.any(0).sum()) * h * h
    return {'front': front, 'cap_radius': math.sqrt(footprint / math.pi),
            'rho_cap': float(rho[lo:j + 1][cap].mean()), 'cap_cells': int(cap.sum()),
            'at_top': j == rho.shape[0] - 1}                 # front reached the grid top: height is clipped


def fit_kinematics(t, h):
    """Quadratic fit h = h0 + u0 t + a t^2 / 2 -> (u0, a), and linear fit slope U."""
    t, h = np.asarray(t, float), np.asarray(h, float)
    c2, c1, _ = np.polyfit(t, h, 2)
    return {'u0': float(c1), 'a': float(2 * c2), 'U': float(np.polyfit(t, h, 1)[0])}


def beta_estimates(a, rho_a, U, R, rho_u, c_lo=C_LO, c_hi=C_HI):
    """beta lower bound from the acceleration a (cap density rho_a), and the range from the rise
    speed U of a cap of radius R and density rho_u. None where the motion gives no estimate."""
    return {'beta_min_from_acceleration': a / rho_a if a > 0 else None,
            'beta_from_rise': [U ** 2 / (c_hi ** 2 * rho_u * R), U ** 2 / (c_lo ** 2 * rho_u * R)] if U > 0 else None}


def frame_density(run, frame, grid, rho_scale, device='cpu'):
    from analysis.stage2_scalarsyn import baseline_particles
    from vortex_gaussians.splat import splat_gaussians
    state, _ = baseline_particles(Path(run), frame, grid, grid.h, rho_scale, device, None)
    with torch.no_grad():
        return splat_gaussians(state.x, state.mass, grid.h ** 2, grid)  # density_sigma = h, as the trainer


def main():
    import argparse

    from utils.security import harden_runtime
    harden_runtime()
    from vortex_gaussians.splat import Grid

    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('runs', type=Path, nargs='+', help='Stage 1 runs with frame_gaussians/')
    p.add_argument('--frames', type=int, nargs=2, default=(0, 20), metavar=('FIRST', 'LAST'))
    p.add_argument('--early', type=int, default=8, help='frames from FIRST used for the acceleration fit')
    p.add_argument('--late', type=int, default=10, help='frames up to LAST used for the rise-speed fit')
    p.add_argument('--grid-scale', type=int, default=2)
    p.add_argument('--rho-scale', type=float, default=1.3e7, help='as the Stage 2 trainer (--rho-scale)')
    p.add_argument('--thresholds', type=float, nargs='+', default=(0.025, 0.05, 0.1),
                   help="density thresholds as fractions of the first frame's peak")
    p.add_argument('--band', type=float, default=8.0, help='cap thickness below the front (grid units)')
    p.add_argument('--out', type=Path, default=Path('results/beta_range_estimate.json'))
    args = p.parse_args()

    results = []
    for run in args.runs:
        cfg = json.loads((run / 'args.json').read_text())
        lengths = [int(cfg[k]) for k in ('Nx', 'Ny', 'Nz')]
        grid = Grid(tuple(n // args.grid_scale for n in lengths), float(args.grid_scale))
        dt = float(cfg.get('sim_steps', 2))
        frames = list(range(args.frames[0], args.frames[1] + 1))
        rho = {t: frame_density(run, t, grid, args.rho_scale) for t in frames}
        peak = float(rho[frames[0]].max())
        early, late = frames[:args.early], frames[-args.late:]
        for fraction in args.thresholds:
            prof = {t: plume_profile(rho[t], grid.h, fraction * peak, args.band) for t in frames}
            if any(v is None for v in prof.values()):
                print(f'{run.name} threshold {fraction}: no smoke above the threshold in some frame; skipped')
                continue
            print(f'{run.name} threshold {fraction}: front ' +
                  ' '.join(f"{t}:{prof[t]['front']:.1f}" for t in frames))
            kin_early = fit_kinematics([t * dt for t in early], [prof[t]['front'] for t in early])
            kin_late = fit_kinematics([t * dt for t in late], [prof[t]['front'] for t in late])
            rho_early = float(np.mean([prof[t]['rho_cap'] for t in early]))
            rho_late = float(np.mean([prof[t]['rho_cap'] for t in late]))
            R_late = float(np.mean([prof[t]['cap_radius'] for t in late]))
            est = beta_estimates(kin_early['a'], rho_early, kin_late['U'], R_late, rho_late)
            at_top = [t for t in frames if prof[t]['at_top']]
            if at_top:
                print(f'{run.name} threshold {fraction}: WARNING front at the grid top in frames {at_top}; '
                      f'the rise speed is underestimated (use an earlier --frames range)')
            results.append({'run': str(run), 'threshold_fraction': fraction, 'threshold': fraction * peak,
                            'first_frame_peak': peak, 'dt_per_frame': dt,
                            'early_frames': [early[0], early[-1]], 'late_frames': [late[0], late[-1]],
                            'early': kin_early, 'late': kin_late, 'rho_cap_early': rho_early,
                            'rho_cap_late': rho_late, 'cap_radius_late': R_late, **est,
                            'frames_at_top': at_top, 'profile': prof})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'c_range': [C_LO, C_HI], 'rho_scale': args.rho_scale, 'band': args.band,
                                    'runs': results}, indent=2) + '\n')
    fmt = lambda v: '–' if v is None else f'{v:.4f}'
    lines = ['# GT-free beta estimate from the smoke motion', '',
             f'Front = top of the density above threshold x first-frame peak; cap = {args.band:g} below it; '
             f'time in model units; C in [{C_LO}, {C_HI}].', '',
             '| run | threshold | early a | late U | cap R | rho_cap | beta >= (accel.) | beta (rise) | front at top |',
             '|' + '---|' * 9]
    for e in results:
        rise = e['beta_from_rise']
        lines.append(f"| {Path(e['run']).parent.name}/{Path(e['run']).name} | {e['threshold_fraction']:g} | "
                     f"{e['early']['a']:.4f} | {e['late']['U']:.4f} | {e['cap_radius_late']:.2f} | "
                     f"{e['rho_cap_late']:.4g} | {fmt(e['beta_min_from_acceleration'])} | "
                     f"{'–' if rise is None else f'{rise[0]:.4f}–{rise[1]:.4f}'} | "
                     f"{', '.join(map(str, e['frames_at_top'])) or 'no'} |")
    md = args.out.with_suffix('.md')
    md.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'Wrote {args.out} and {md}')


if __name__ == '__main__':
    main()
