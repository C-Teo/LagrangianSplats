"""Run the guide's Step 4 forward-only checks on ScalarSyn."""
from utils.security import harden_runtime

harden_runtime()

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis.stage1_gt_fit import (curl_from_grad, downsample, grad_v, laplacian, load_gt_velocity,
                                    resolve_velocity_layout, staggered_to_centered)
from utils.splat_grid import gaussian_mass
from vortex_gaussians import Grid, VortexFlow, VortexState
from vortex_gaussians.dynamics import baroclinic, stretching
from vortex_gaussians.splat import grid_gradient, sample_trilinear, scatter_trilinear


def load_frames(root, indices, shape, scale, device):
    nx, ny, nz = shape
    velocities, densities = [], []
    for t in indices:
        velocities.append(load_gt_velocity(root, t, shape).float())
        with np.load(root / f'density_{t:04d}.npz') as data:
            rho = data['arr_0'][:nz, :ny, :nx, 0].transpose(2, 1, 0)
            densities.append(downsample(torch.from_numpy(np.ascontiguousarray(rho)).float(), scale))
        if tuple(rho.shape) != shape:
            raise ValueError(f'{root}: GT density at frame {t} has shape {tuple(rho.shape)}, expected {shape}')
    probe = max(velocities, key=lambda v: float(v.square().mean()))
    order, layout, _ = resolve_velocity_layout([probe], device)
    for i, v in enumerate(velocities):
        v = v if order == 'xyz' else v.flip(-1)
        v = staggered_to_centered(v) if layout == 'staggered' else v
        velocities[i] = downsample(v, scale).contiguous()
    return dict(zip(indices, zip(velocities, densities))), f'{order}_{layout}'


def baseline_particles(run, frame, grid, sigma, rho_scale, device, data_dir):
    args = json.loads((run / 'args.json').read_text())
    metadata = json.loads(((data_dir or Path(args['datadir'])) / 'info.json').read_text())
    scene_scale = args.get('scene_scale', 1.0)
    matrix = np.asarray(metadata['voxel_matrix'], dtype=np.float32)[:, [2, 1, 0, 3]].copy()
    matrix[:3, 3] *= scene_scale
    rotation = torch.as_tensor(matrix[:3, :3], device=device)
    translation = torch.as_tensor(matrix[:3, 3], device=device)
    voxel_scale = torch.as_tensor(np.broadcast_to(metadata['voxel_scale'], (3,)) * scene_scale,
                                  device=device, dtype=rotation.dtype)

    def particles(xyz, log_scale, opacity):
        # Grid nodes represent the centres of downsampled GT cells.
        lengths = xyz.new_tensor([args[key] for key in ('Nx', 'Ny', 'Nz')])
        smoke = torch.linalg.solve(rotation, (xyz.float() - translation).T).T / voxel_scale
        x = smoke * lengths - grid.h / 2
        inside = grid.inside(x)
        x = x[inside]
        mass = gaussian_mass(opacity[inside].float().sigmoid(), log_scale[inside].float().exp())
        mass = mass * rho_scale
        return VortexState(x, torch.zeros_like(x), x.new_full((len(x),), sigma ** 2), mass=mass)

    path = run / 'frame_gaussians' / f'frame_{frame:03d}_gaussian.pth'
    state, *_ = torch.load(path, map_location=device, weights_only=True)
    initial = particles(state[1], state[6], state[8])
    if not initial.n:
        raise ValueError(f'No in-domain baseline Gaussians at frame {frame}')

    # Use the earliest window that contains each group's original birth.
    inflow = {}
    windows = sorted(run.glob('window_*_*'), key=lambda p: int(p.name.split('_')[1]))
    for window in windows:
        paths = list(window.glob('inflow_gaussians_epoch_*.pth'))
        if not paths:
            continue
        latest = max(paths, key=lambda p: int(p.stem.rsplit('_', 1)[1]))
        saved, *_ = torch.load(latest, map_location=device, weights_only=True)
        start, end = map(int, window.name.split('_')[1:])
        for i, (initialized, birth) in enumerate(zip(saved['initialized_groups'],
                                                    saved['group_origin_frames'])):
            if initialized and birth is not None and start < birth < end and birth not in inflow:
                inflow[birth] = particles(saved['xyz_groups'][i], saved['scaling_groups'][i],
                                          saved['opacity_groups'][i])
    return initial, inflow


def source_share(x, source, grid):
    count = scatter_trilinear(x, torch.ones_like(x[:, 0]), grid) * grid.cell_volume
    share = torch.where(count[..., None] > 1e-8,
                        source * grid.cell_volume / count[..., None].clamp_min(1e-8), 0)
    return sample_trilinear(share, x, grid, outside='zeros')


class GuideFlow(VortexFlow):
    """Reuse the RK2 vortex solver with the guide's grid-source formulation."""

    def __init__(self, grid, beta, viscosity, stretching_mode, device):
        super().__init__(grid, 'free', beta_init=beta, fit_beta=False, device=device)
        self.viscosity = viscosity
        self.stretching_mode = stretching_mode

    def density_grid(self, state):
        return scatter_trilinear(state.x, state.mass, self.grid)

    def rates(self, state, fields):
        x = state.x
        velocity = sample_trilinear(fields['v'], x, self.grid, outside='zeros')
        gradient = sample_trilinear(fields['grad'].flatten(-2), x, self.grid,
                                    outside='zeros').reshape(-1, 3, 3)
        if self.stretching_mode == 'transpose':
            gradient = gradient.transpose(-1, -2)
        source = self.beta * baroclinic(grid_gradient(fields['rho'], self.grid))
        if self.viscosity:
            source = source + self.viscosity * laplacian(fields['omega'], self.grid.h)
        return velocity, stretching(gradient, state.gamma) + source_share(x, source, self.grid)


def advance(flow, state, dt, rho):
    """RK2 with a one-cell CFL limit and a circulation budget."""
    remaining, steps, max_cfl = dt, 0, 0.0
    circulation_added = state.gamma.new_zeros(3)
    # The explicit 3D Laplacian also imposes a diffusion timestep limit.
    diffusion_dt = flow.grid.h ** 2 / (6 * flow.viscosity) if flow.viscosity else dt
    while remaining > dt * 1e-7:
        fields = flow.fields(state, rho)
        velocity, torque = flow.rates(state, fields)
        speed = float(fields['v'].norm(dim=-1).max())
        if not np.isfinite(speed):
            raise RuntimeError('Non-finite velocity during rollout')
        step = min(remaining, diffusion_dt, flow.grid.h / max(speed, 1e-12))
        for _ in range(32):
            midpoint = flow._advance(state, step / 2, velocity, torque)
            mid_fields = flow.fields(midpoint, rho)
            mid_speed = float(mid_fields['v'].norm(dim=-1).max())
            if not np.isfinite(mid_speed):
                raise RuntimeError('Non-finite midpoint velocity during rollout')
            cfl = step * max(speed, mid_speed) / flow.grid.h
            if cfl <= 1:
                break
            step *= 0.9 / cfl
        else:
            raise RuntimeError('Could not find a stable midpoint timestep')
        velocity, torque = flow.rates(midpoint, mid_fields)
        state = flow._advance(state, step, velocity, torque)
        circulation_added += step * torque.sum(dim=0)
        remaining -= step
        steps += 1
        max_cfl = max(max_cfl, cfl)
        if steps >= 256 and remaining > dt * 1e-7:
            raise RuntimeError('CFL limit requires more than 256 substeps in one frame')
    return state, circulation_added, steps, max_cfl


def compare(estimate, truth, border=2):
    interior = (slice(border, -border),) * 3
    a, b = estimate[interior], truth[interior].to(estimate.device)
    return {
        'relative_l2': float((a - b).norm() / b.norm().clamp_min(1e-12)),
        'cosine': float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12)),
    }


def rollout(flow, state, frames, start, steps, dt, inflow, gt_force):
    initial_total = state.gamma.sum(dim=0)
    sources = torch.zeros_like(initial_total)
    diagnostics = []
    for t in range(start, start + steps):
        _, density = frames[t]
        truth, next_density = frames[t + 1]
        forcing = density.to(state.x.device) if gt_force else None
        state, added, substeps, cfl = advance(flow, state, dt, forcing)
        if t + 1 in inflow:
            state = state.append(inflow[t + 1])
        sources += added
        fields = flow.fields(state)
        velocity = fields['v']
        divergence = fields['grad'].diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        diagnostics.append({
            'frame': t + 1,
            'velocity': compare(velocity, truth),
            'density': compare(fields['rho'], next_density),
            'max_speed': float(velocity.norm(dim=-1).max()),
            'max_spectral_divergence': float(divergence.abs().max()),
            'circulation': state.gamma.sum(dim=0).tolist(),
            'integrated_circulation_sources': sources.tolist(),
            'circulation_budget_error': float((state.gamma.sum(dim=0) - initial_total - sources).norm()),
            'outside_particles': int((~flow.grid.inside(state.x)).sum()),
            'inflow_particles': inflow[t + 1].n if t + 1 in inflow else 0,
            'substeps': substeps,
            'max_cfl': cfl,
        })
    return diagnostics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--gt-dir', type=Path, default=Path('gt/scalarsyn'))
    p.add_argument('--data-dir', type=Path, help='Override the baseline run’s datadir')
    p.add_argument('--stage1-fit', type=Path, required=True)
    p.add_argument('--frame', type=int, default=8)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--scan-steps', type=int, default=10)
    p.add_argument('--scan-start', type=int, default=0)
    p.add_argument('--rest-tolerance', type=float, default=0.05)
    p.add_argument('--grid-scale', type=int, default=2)
    p.add_argument('--sigma-cells', type=float, default=1.0)
    p.add_argument('--rho-scale', type=float, default=1.3e7)
    p.add_argument('--nu', type=float, help='Override Stage 1 viscosity in GT units')
    p.add_argument('--stretching', choices=('transpose', 'corrected'), default='transpose')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', type=Path, default=Path('results/stage2_scalarsyn.json'))
    args = p.parse_args()
    if min(args.frame, args.scan_start, args.scan_steps) < 0 or min(args.steps, args.grid_scale) < 1:
        p.error('Frame indices and scan steps must be nonnegative, and steps and grid scale positive')
    if args.sigma_cells <= 0 or args.rho_scale <= 0 or args.rest_tolerance < 0:
        p.error('Sigma and density scale must be positive, and rest tolerance nonnegative')
    if args.nu is not None and args.nu < 0:
        p.error('Viscosity must be nonnegative')

    with torch.no_grad():
        validate(args, p)


def validate(args, parser):
    result = json.loads(args.stage1_fit.read_text())
    conventions = result['conventions']
    config = next(c for c in result['configs'] if c['config'] == result['decision_config'])
    fit = config['fit_semi_lagrangian_fixed']
    beta = fit['beta']
    nu = max(0.0, fit['nu']) if args.nu is None else args.nu
    dt = config['k_steps_per_frame']
    # Convert a -y buoyancy convention to the solver's signed +y coefficient.
    up_sign = conventions['buoyant_direction_y']
    shape = tuple(conventions['cropped_grid_xyz'])
    if min(n // args.grid_scale for n in shape) <= 4:
        parser.error('Grid must have at least five cells per axis after downsampling')
    if not np.isfinite([beta, nu, dt, up_sign]).all() or dt <= 0:
        parser.error('Stage 1 coefficients and timestep must be finite, with positive timestep')
    indices = set(range(args.frame, args.frame + args.steps + 1))
    if args.scan_steps:
        indices.update(range(args.scan_start, args.scan_start + args.scan_steps + 1))
    frames, layout = load_frames(args.gt_dir, sorted(indices), shape, args.grid_scale, args.device)
    grid = Grid(tuple(frames[args.frame][1].shape), h=float(args.grid_scale))
    state, inflow = baseline_particles(args.baseline, args.frame, grid, args.sigma_cells * grid.h,
                                       args.rho_scale, args.device, args.data_dir)
    velocity, density = (x.to(args.device) for x in frames[args.frame])
    omega = curl_from_grad(grad_v(velocity, grid.h))
    flow = GuideFlow(grid, beta * up_sign, nu, args.stretching, args.device)
    grid_velocity, _ = flow.poisson.velocity(omega, with_grad=False)
    state.gamma = source_share(state.x, omega, grid)

    report = {
        'frame': args.frame, 'grid': grid.shape, 'spacing': grid.h, 'dt': dt,
        'layout': layout, 'beta': beta, 'nu': nu, 'stretching': args.stretching,
        'nu_from_fit': fit['nu'], 'rho_scale': args.rho_scale, 'buoyant_direction_y': up_sign,
        'baseline_inflow_frames': sorted(inflow),
        'one_frame_density': 'ground truth at the initial frame',
        'rollout_density': 'particle mass splat',
        'poisson_roundtrip': compare(grid_velocity, velocity),
        'particle_roundtrip': compare(flow.fields(state, density)['v'], velocity),
    }
    print('Running one-frame comparisons and the density-coupled rollout', flush=True)
    buoyant = rollout(flow, state, frames, args.frame, 1, dt, inflow, gt_force=True)
    report['rollout'] = rollout(flow, state, frames, args.frame, args.steps, dt, inflow, gt_force=False)
    zero = GuideFlow(grid, 0, nu, args.stretching, args.device)
    without_buoyancy = rollout(zero, state, frames, args.frame, 1, dt, inflow, gt_force=True)
    persistence = compare(velocity, frames[args.frame + 1][0].to(args.device))
    report['one_frame'] = {'buoyant': buoyant[0]['velocity'], 'zero_beta': without_buoyancy[0]['velocity'],
                           'persistence': persistence}
    error = buoyant[0]['velocity']['relative_l2']
    beats_baselines = error < min(without_buoyancy[0]['velocity']['relative_l2'], persistence['relative_l2'])
    scan = beta_scan(args, frames, grid, inflow, beta, nu, dt, up_sign)
    report['beta_scan'] = scan
    scan_pass = scan.get('within_25_percent')
    report['gate_g2'] = {'beats_both_baselines': beats_baselines, 'scan_within_25_percent': scan_pass,
                         'pass': False if not beats_baselines else scan_pass}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if 'samples' in scan:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([s['beta'] for s in scan['samples']], [s['density_mse'] for s in scan['samples']], 'o-')
        ax.axvline(beta, linestyle='--', label='Stage 1 fit')
        ax.set(xlabel='Buoyancy beta', ylabel='Mean density MSE')
        ax.legend()
        fig.savefig(args.out.with_name(args.out.stem + '_beta_scan.png'), dpi=150)
        plt.close(fig)
    print(json.dumps({'one_frame': report['one_frame'], 'gate_g2': report['gate_g2']}, indent=2))
    print(f'Wrote {args.out}')


def beta_scan(args, frames, grid, inflow, beta, nu, dt, up_sign):
    if not args.scan_steps:
        return {'status': 'disabled'}
    if beta == 0:
        return {'status': 'Stage 1 beta is zero; a relative recovery criterion is undefined'}
    times = range(args.scan_start, args.scan_start + args.scan_steps + 1)
    v0, rho0 = frames[times.start]
    mass_ratio = float(rho0.sum()) / max(max(float(frames[t][1].sum()) for t in times), 1e-12)
    speed_ratio = float(v0.norm()) / max(max(float(frames[t][0].norm()) for t in times), 1e-12)
    report = {'initial_mass_ratio': mass_ratio, 'initial_speed_ratio': speed_ratio}
    if max(mass_ratio, speed_ratio) > args.rest_tolerance:
        return dict(report, status='initial reference state is not near rest')
    missing = [t for t in times if t > times.start and (t not in inflow or not inflow[t].n)]
    if missing:
        return dict(report, status='missing baseline inflow', missing_frames=missing)

    samples = []
    trials = np.linspace(0, 2 * beta, 10)
    for i, trial in enumerate(trials, 1):
        print(f'Buoyancy scan {i}/{len(trials)}: beta={trial:.5g}', flush=True)
        flow = GuideFlow(grid, float(trial) * up_sign, nu, args.stretching, args.device)
        state = inflow.get(times.start)
        errors = []
        for t in range(times.start + 1, times.stop):
            if state is not None:
                state, _, _, _ = advance(flow, state, dt, None)
                state = state.append(inflow[t])
            else:
                state = inflow[t]
            rho = frames[t][1].to(args.device)
            errors.append(float((flow.density_grid(state) - rho).square().mean()))
        samples.append({'beta': float(trial), 'density_mse': float(np.mean(errors))})
    best = min(samples, key=lambda s: s['density_mse'])
    worst = max(s['density_mse'] for s in samples)
    flat = worst - best['density_mse'] <= 1e-6 * max(worst, 1e-12)
    return dict(report, status='flat scan' if flat else 'complete', samples=samples,
                best_beta=None if flat else best['beta'],
                within_25_percent=None if flat else abs(best['beta'] - beta) <= 0.25 * abs(beta))


if __name__ == '__main__':
    main()
