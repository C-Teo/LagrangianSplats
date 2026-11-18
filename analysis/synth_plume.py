"""Plan 2, section 1.5: validate VortexFlow on a synthetic 3D plume before ScalarSyn.

1. Ground truth: a periodic 3D Boussinesq plume from a velocity-pressure stable-fluids
   solver (semi-Lagrangian advection + FFT projection, the 2D pilot's scheme with a z axis).
   It starts from rest, the source keeps rho = 1, and buoyancy is beta * rho * e_y. The
   vorticity equation is never used to make the data, so matching it is a fair test.
   The mean velocity is removed each step (hydrostatic balance), as a velocity recovered
   from vorticity has no mean.
2. VortexFlow from Gamma = 0 at rest, in one of two particle modes:
     lattice  vortex Gaussians on every grid node with V = h^3; the torque uses the GT
              density. Isolates the vortex operators (Poisson, stretching, torque, RK2).
     smoke    Gamma rides on smoke Gaussians emitted in the source with the GT injected
              mass; rho is their own splat and V = m / rho. This is the Stage 2 setting.
3. Milestones: with the true (beta, nu) and no correction field, the field cosine
   similarity to GT v is > 0.9; started at beta = 2x truth, gradient descent through the
   rollout recovers beta within 10%.

The GT solver has numerical viscosity from semi-Lagrangian advection on top of the explicit
nu; VortexFlow's core growth only models the explicit part, so some mismatch is expected.

Run from the repo root (GPU recommended; ~1-3 min for the defaults on an 8 GB laptop GPU):
    uv run --no-sync python -m analysis.synth_plume
    uv run --no-sync python -m analysis.synth_plume --modes lattice smoke --boundaries periodic free
Writes ref/results/synth_plume.json.
"""

from utils.security import harden_runtime
harden_runtime()

import argparse
import json
import math
import time
from pathlib import Path

import torch

from vortex_gaussians import Grid, VortexFlow, VortexState


# --------------------------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------------------------
def periodic_trilerp(f: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Periodic trilinear sampling of f [Nx,Ny,Nz,C] at fractional node indices pos [...,3]."""
    dims = torch.tensor(f.shape[:3], device=f.device)
    p = torch.remainder(pos, dims.to(pos.dtype))
    i0 = torch.floor(p).long()
    t = p - i0.to(p.dtype)
    i1 = (i0 + 1) % dims
    i0 = i0 % dims
    out = 0
    for cx, wx in ((i0[..., 0], 1 - t[..., 0]), (i1[..., 0], t[..., 0])):
        for cy, wy in ((i0[..., 1], 1 - t[..., 1]), (i1[..., 1], t[..., 1])):
            for cz, wz in ((i0[..., 2], 1 - t[..., 2]), (i1[..., 2], t[..., 2])):
                out = out + f[cx, cy, cz] * (wx * wy * wz)[..., None]
    return out


class Plume3D:
    def __init__(self, shape=(32, 48, 32), dt=1.0, beta=0.02, nu=0.0, source_center=None,
                 source_radii=(4.0, 2.5, 4.0), noise=0.0, device='cpu', dtype=torch.float32, seed=0):
        self.shape, self.dt, self.beta, self.nu, self.noise = tuple(shape), dt, beta, nu, noise
        self.device, self.dtype = device, dtype
        self.gen = torch.Generator(device='cpu').manual_seed(seed)
        nx, ny, nz = self.shape
        axes = [torch.arange(n, device=device, dtype=dtype) for n in self.shape]
        self.X = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1)
        c = torch.tensor(source_center or ((nx - 1) / 2, 6.0, (nz - 1) / 2), device=device, dtype=dtype)
        r = torch.tensor(source_radii, device=device, dtype=dtype)
        self.source_center, self.source_radii = c, r
        self.src = (((self.X - c) / r) ** 2).sum(-1) < 1.0
        k = []
        for n in self.shape:
            kn = 2 * math.pi * torch.fft.fftfreq(n, device=device, dtype=dtype)
            if n % 2 == 0:
                kn[n // 2] = 0                                # no Nyquist in first derivatives
            k.append(kn)
        self.K = torch.stack(torch.meshgrid(*k, indexing='ij'), -1)
        K2 = (self.K ** 2).sum(-1)
        self.K2 = torch.where(K2 > 0, K2, torch.ones_like(K2))

    def project(self, v):
        vh = torch.fft.fftn(v, dim=(0, 1, 2))
        vh = vh - self.K * ((self.K * vh).sum(-1, keepdim=True) / self.K2[..., None])
        vh[0, 0, 0] = 0                                       # no mean flow
        if self.nu > 0:
            vh = vh / (1 + self.nu * self.dt * (self.K ** 2).sum(-1, keepdim=True))
        return torch.fft.ifftn(vh, dim=(0, 1, 2)).real

    def advect(self, f, v):
        return periodic_trilerp(f, self.X - self.dt * v)

    def run(self, steps):
        v = torch.zeros(*self.shape, 3, device=self.device, dtype=self.dtype)
        rho = torch.zeros(*self.shape, 1, device=self.device, dtype=self.dtype)
        out = {'v': [], 'rho_force': [], 'rho': [], 'injected': []}
        n_src = int(self.src.sum())
        for _ in range(steps):
            out['injected'].append(float((1 - rho[..., 0][self.src]).sum()))
            rho[..., 0][self.src] = 1.0
            if self.noise > 0:
                kick = self.noise * torch.randn(n_src, 2, generator=self.gen, dtype=self.dtype).to(self.device)
                v[self.src] = v[self.src] + torch.stack([kick[:, 0], torch.zeros_like(kick[:, 0]), kick[:, 1]], -1)
            out['rho_force'].append(rho[..., 0].clone())
            v = v + self.dt * self.beta * rho * torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=self.dtype)
            v = self.project(v)
            v = self.project(self.advect(v, v))
            rho = self.advect(rho, v)
            out['v'].append(v.clone())
            out['rho'].append(rho[..., 0].clone())
        return out


# --------------------------------------------------------------------------------------------
# VortexFlow rollouts
# --------------------------------------------------------------------------------------------
def lattice_state(grid, sigma0, device, dtype):
    x = grid.points(device=device, dtype=dtype).reshape(-1, 3)
    n = x.shape[0]
    return VortexState(x, torch.zeros_like(x), torch.full((n,), sigma0 ** 2, device=device, dtype=dtype),
                       volume=torch.full((n,), grid.cell_volume, device=device, dtype=dtype))


def emit(plume, k, mass, sigma0, sigma_rho, gen):
    """k smoke Gaussians uniformly inside the source ellipsoid, total mass `mass`."""
    pts = []
    while sum(len(p) for p in pts) < k:
        u = torch.rand(2 * k, 3, generator=gen, dtype=plume.dtype) * 2 - 1
        pts.append(u[(u ** 2).sum(-1) < 1])
    u = torch.cat(pts)[:k].to(plume.device)
    x = plume.source_center + u * plume.source_radii
    d, dt = plume.device, plume.dtype
    return VortexState(x, torch.zeros_like(x), torch.full((k,), sigma0 ** 2, device=d, dtype=dt),
                       mass=torch.full((k,), mass / k, device=d, dtype=dt),
                       s2_rho=torch.full((k,), sigma_rho ** 2, device=d, dtype=dt))


def rollout(flow, plume, gt, mode, args, checkpoint=False):
    """Yields model velocity grids aligned with gt['v'] (after each step)."""
    grid = flow.grid
    gen = torch.Generator(device='cpu').manual_seed(args.seed + 1)
    state = lattice_state(grid, args.sigma0, plume.device, plume.dtype) if mode == 'lattice' else None
    outs = []
    for n in range(len(gt['v'])):
        if mode == 'smoke':
            new = emit(plume, args.emit, gt['injected'][n], args.sigma0, args.sigma_rho, gen)
            state = new if state is None else state.append(new)
            rho = None
        else:
            rho = gt['rho_force'][n]
        if checkpoint:
            fn = lambda *t: _step_tensors(flow, VortexState(*t[:3], *t[3:]), plume.dt, rho)
            res = torch.utils.checkpoint.checkpoint(fn, state.x, state.gamma, state.s2, state.mass, state.s2_rho,
                                                    state.volume, use_reentrant=False)
            state = VortexState(*res[:6])
            v = res[6]
        else:
            state, _ = flow.step(state, plume.dt, rho=rho)
            v = flow.fields(state, rho if mode == 'lattice' else None)['v']
        outs.append((v, state))
    return outs


def _step_tensors(flow, state, dt, rho):
    new, _ = flow.step(state, dt, rho=rho)
    v = flow.fields(new, rho)['v']
    return new.x, new.gamma, new.s2, new.mass, new.s2_rho, new.volume, v


def frame_metrics(v, v_gt, rho_gt):
    speed = v_gt.norm(dim=-1)
    mask = (rho_gt > 0.01) | (speed > 0.05 * speed.max())
    a, b = v[mask], v_gt[mask]
    cos = float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))
    rel = float((a - b).norm() / b.norm().clamp_min(1e-30))
    ratio = float(a.norm() / b.norm().clamp_min(1e-30))
    return {'cosine': cos, 'rel_l2': rel, 'speed_ratio': ratio, 'mask_frac': float(mask.float().mean())}


def velocity_loss(outs, gt, skip):
    loss = 0
    for n, (v, _) in enumerate(outs):
        if n < skip:
            continue
        loss = loss + ((v - gt['v'][n]) ** 2).sum() / (gt['v'][n] ** 2).sum().clamp_min(1e-30)
    return loss / max(1, len(outs) - skip)


def make_flow(grid, boundary, beta, args, device, dtype, fit_beta=False):
    return VortexFlow(grid, boundary, beta_init=beta, nu_init=args.nu, fit_beta=fit_beta, fit_nu=False,
                      volume_max=args.volume_max, device=device, dtype=dtype)


def evaluate(plume, gt, mode, boundary, args, device, dtype):
    grid = Grid(plume.shape, 1.0)
    res = {'mode': mode, 'boundary': boundary}
    t0 = time.time()
    with torch.no_grad():
        flow = make_flow(grid, boundary, args.beta, args, device, dtype)
        outs = rollout(flow, plume, gt, mode, args)
        frames = [frame_metrics(v, gt['v'][n], gt['rho'][n]) for n, (v, _) in enumerate(outs)]
        later = frames[args.skip:]
        res['true_coeffs'] = {
            'per_frame': frames,
            'mean_cosine': sum(f['cosine'] for f in later) / len(later),
            'final_cosine': frames[-1]['cosine'],
            'mean_speed_ratio': sum(f['speed_ratio'] for f in later) / len(later),
            'n_particles': int(outs[-1][1].n),
        }
        if mode == 'smoke':
            rho_m = flow.density_grid(outs[-1][1])
            a, b = rho_m.flatten(), gt['rho'][-1].flatten()
            res['true_coeffs']['final_density_corr'] = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
        del outs
        scan = {}
        for f in args.scan:
            flow = make_flow(grid, boundary, f * args.beta, args, device, dtype)
            scan[f'{f:g}'] = float(velocity_loss(rollout(flow, plume, gt, mode, args), gt, args.skip))
        res['beta_scan_loss'] = scan
    res['forward_seconds'] = time.time() - t0

    flow = make_flow(grid, boundary, args.beta_start * args.beta, args, device, dtype, fit_beta=True)
    opt = torch.optim.Adam([flow.raw_beta], lr=args.lr)
    hist = []
    t0 = time.time()
    for it in range(args.iters):
        opt.zero_grad()
        loss = velocity_loss(rollout(flow, plume, gt, mode, args, checkpoint=args.checkpoint), gt, args.skip)
        loss.backward()
        opt.step()
        hist.append({'iter': it, 'loss': loss.item(), 'beta': flow.beta.item()})
        print(f'  [{mode}/{boundary}] iter {it:3d} loss {hist[-1]["loss"]:.4f} beta {hist[-1]["beta"]:.5f}')
    beta_fit = flow.beta.item()
    res['fit'] = {'start': args.beta_start * args.beta, 'beta': beta_fit, 'rel_error': beta_fit / args.beta - 1,
                  'history': hist, 'seconds': time.time() - t0}
    res['milestones'] = {'cosine_gt_0.9': res['true_coeffs']['mean_cosine'] > 0.9,
                         'beta_within_10pct': abs(beta_fit / args.beta - 1) < 0.1}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shape', type=int, nargs=3, default=[32, 48, 32])
    ap.add_argument('--steps', type=int, default=40)
    ap.add_argument('--dt', type=float, default=1.0)
    ap.add_argument('--beta', type=float, default=0.02)
    ap.add_argument('--nu', type=float, default=0.0)
    ap.add_argument('--noise', type=float, default=0.0, help='random kicks at the source (unmodelled forcing)')
    ap.add_argument('--modes', nargs='+', default=['lattice', 'smoke'], choices=['lattice', 'smoke'])
    ap.add_argument('--boundaries', nargs='+', default=['periodic', 'free'])
    ap.add_argument('--sigma0', type=float, default=1.0, help='vortex core std at birth (cells)')
    ap.add_argument('--sigma-rho', type=float, default=1.0, help='smoke Gaussian std (cells)')
    ap.add_argument('--emit', type=int, default=400, help='smoke Gaussians emitted per step')
    ap.add_argument('--volume-max', type=float, default=8.0, help='cap on m / rho volumes (cells^3)')
    ap.add_argument('--skip', type=int, default=5, help='early frames left out of the metrics (tiny flow)')
    ap.add_argument('--scan', type=float, nargs='*', default=[0.5, 1.0, 1.5, 2.0])
    ap.add_argument('--beta-start', type=float, default=2.0, help='fit starts at this multiple of the true beta')
    ap.add_argument('--iters', type=int, default=40)
    ap.add_argument('--lr', type=float, default=0.2, help='Adam lr on beta / BETA_SCALE')
    ap.add_argument('--checkpoint', action='store_true', help='activation checkpointing per step (less memory)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--float64', action='store_true')
    ap.add_argument('--out', default='ref/results/synth_plume.json')
    args = ap.parse_args(argv)

    dtype = torch.float64 if args.float64 else torch.float32
    torch.manual_seed(args.seed)
    plume = Plume3D(args.shape, args.dt, args.beta, args.nu, noise=args.noise, device=args.device, dtype=dtype,
                    seed=args.seed)
    t0 = time.time()
    gt = plume.run(args.steps)
    print(f'GT plume: {args.steps} steps in {time.time() - t0:.1f}s, max |v| {float(gt["v"][-1].norm(dim=-1).max()):.3f} '
          f'cells/step, top of smoke y = {float((gt["rho"][-1] > 0.05).nonzero()[:, 1].max()) if (gt["rho"][-1] > 0.05).any() else 0:.0f}')

    results = {'config': vars(args), 'runs': []}
    for mode in args.modes:
        for boundary in args.boundaries:
            r = evaluate(plume, gt, mode, boundary, args, args.device, dtype)
            results['runs'].append(r)
            tc = r['true_coeffs']
            print(f'{mode}/{boundary}: mean cosine {tc["mean_cosine"]:.3f} (final {tc["final_cosine"]:.3f}), '
                  f'speed ratio {tc["mean_speed_ratio"]:.2f}; beta fit {r["fit"]["beta"]:.5f} '
                  f'({100 * r["fit"]["rel_error"]:+.1f}%); milestones {r["milestones"]}')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f'wrote {out}')
    return results


if __name__ == '__main__':
    main()
