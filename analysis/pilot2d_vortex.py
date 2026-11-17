"""Plan 1, step 1.4: the 2D buoyancy pilot in PyTorch, with beta fitted by gradient descent
through a differentiable vortex-particle step.

Port of ref/buoyancy_residual_toy.py:
  1. Simulate a 2D Boussinesq plume with a velocity-pressure stable-fluids solver
     (semi-Lagrangian advection + FFT projection). The vorticity equation is never used
     to make the data, so fitting it is a fair test.
  2. Midpoint Eulerian least squares for (beta, nu), exactly as the toy does.
  3. New: a vortex-particle step. Particles start on the grid with w_t, are moved by
     u_t (RK2), pick up dt * (beta * d(rho)/dx + nu * lap(w)), and are splatted back
     bilinearly. beta and nu are learned with Adam by matching w_{t+1}. This is the
     differentiable building block Stage 2 needs, and a check that gradient descent
     recovers the coefficient that generated the data.

Run from the repo root:
    uv run --no-sync python -m analysis.pilot2d_vortex
Writes ref/results/pilot2d_vortex.json.
"""

from utils.security import harden_runtime
harden_runtime()

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

DTYPE = torch.float64


class Plume2D:
    """Periodic 2D stable-fluids Boussinesq plume (same scheme as the numpy toy)."""

    def __init__(self, nx=128, ny=192, dt=0.5, beta=0.02, device='cpu', seed=0):
        self.nx, self.ny, self.dt, self.beta = nx, ny, dt, beta
        self.gen = torch.Generator(device=device).manual_seed(seed)
        kx = torch.fft.fftfreq(nx, device=device, dtype=DTYPE) * 2 * torch.pi
        ky = torch.fft.fftfreq(ny, device=device, dtype=DTYPE) * 2 * torch.pi
        self.KX, self.KY = torch.meshgrid(kx, ky, indexing='ij')
        self.K2 = self.KX**2 + self.KY**2
        self.K2[0, 0] = 1.0
        self.X, self.Y = torch.meshgrid(torch.arange(nx, device=device, dtype=DTYPE),
                                        torch.arange(ny, device=device, dtype=DTYPE), indexing='ij')
        self.src = ((self.X - nx / 2) ** 2 / 10**2 + (self.Y - 18) ** 2 / 5**2) < 1.0

    def advect(self, f, u, v):
        return bilerp(f, self.X - self.dt * u, self.Y - self.dt * v)

    def project(self, u, v):
        uh, vh = torch.fft.fft2(u), torch.fft.fft2(v)
        ph = (1j * self.KX * uh + 1j * self.KY * vh) / (-self.K2)
        return (torch.fft.ifft2(uh - 1j * self.KX * ph).real,
                torch.fft.ifft2(vh - 1j * self.KY * ph).real)

    def run(self, steps=260, save_from=120):
        u = torch.zeros_like(self.X); v = torch.zeros_like(self.X); rho = torch.zeros_like(self.X)
        frames = []
        n_src = int(self.src.sum())
        for n in range(steps):
            rho[self.src] = 1.0
            u[self.src] += 0.02 * torch.randn(n_src, generator=self.gen, device=u.device, dtype=DTYPE)
            v = v + self.dt * self.beta * rho
            u, v = self.project(u, v)
            u, v = self.advect(u, u, v), self.advect(v, u, v)
            u, v = self.project(u, v)
            rho = self.advect(rho, u, v)
            if n >= save_from:
                frames.append((u.clone(), v.clone(), rho.clone()))
        return frames


def bilerp(f, x, y):
    """Periodic bilinear sampling of f [NX,NY] at fractional index positions."""
    nx, ny = f.shape
    x = torch.remainder(x, nx); y = torch.remainder(y, ny)
    x0 = torch.floor(x).long(); y0 = torch.floor(y).long()
    fx = x - x0; fy = y - y0
    x1 = (x0 + 1) % nx; y1 = (y0 + 1) % ny
    return ((1 - fx) * (1 - fy) * f[x0, y0] + fx * (1 - fy) * f[x1, y0]
            + (1 - fx) * fy * f[x0, y1] + fx * fy * f[x1, y1])


def ddx(f): return (torch.roll(f, -1, 0) - torch.roll(f, 1, 0)) / 2
def ddy(f): return (torch.roll(f, -1, 1) - torch.roll(f, 1, 1)) / 2
def lap(f): return (torch.roll(f, -1, 0) + torch.roll(f, 1, 0) + torch.roll(f, -1, 1)
                    + torch.roll(f, 1, 1) - 4 * f)
def curl(u, v): return ddx(v) - ddy(u)


def splat(values, x, y, shape):
    """Bilinear periodic scatter of particle values; returns (sum of weighted values, weights)."""
    nx, ny = shape
    x = torch.remainder(x, nx); y = torch.remainder(y, ny)
    x0 = torch.floor(x).long(); y0 = torch.floor(y).long()
    fx = x - x0; fy = y - y0
    acc = torch.zeros(nx * ny, dtype=values.dtype, device=values.device)
    wsum = torch.zeros(nx * ny, dtype=values.dtype, device=values.device)
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                      (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        idx = (((x0 + dx) % nx) * ny + (y0 + dy) % ny).reshape(-1)
        acc = acc.index_add(0, idx, (w * values).reshape(-1))
        wsum = wsum.index_add(0, idx, w.reshape(-1))
    return acc.view(nx, ny), wsum.view(nx, ny)


class VortexParticleStep:
    """w_{t+1} = splat( w_t + dt * (beta * d(rho_t)/dx + nu * lap(w_t)) ) at RK2-advected positions.

    Particle positions and splat weights do not depend on (beta, nu), so they are
    precomputed; the step is then linear in the two coefficients.
    """

    def __init__(self, sim, u, v, rho):
        X, Y, dt = sim.X, sim.Y, sim.dt
        xm = X + 0.5 * dt * u
        ym = Y + 0.5 * dt * v
        xn = X + dt * bilerp(u, xm, ym)
        yn = Y + dt * bilerp(v, xm, ym)
        self.dt = dt
        self.w = curl(u, v)
        self.b = ddx(rho)
        self.l = lap(self.w)
        shape = X.shape
        self.carry = lambda q: splat(q, xn, yn, shape)
        _, wsum = self.carry(torch.ones_like(X))
        self.inv_w = torch.where(wsum > 1e-8, 1 / wsum, torch.zeros_like(wsum))
        self.base = self.carry(self.w)[0] * self.inv_w
        self.b_moved = self.carry(self.b)[0] * self.inv_w
        self.l_moved = self.carry(self.l)[0] * self.inv_w

    def __call__(self, beta, nu):
        return self.base + self.dt * (beta * self.b_moved + nu * self.l_moved)


def midpoint_lstsq(sim, frames):
    """The toy's analysis: Dw/Dt at the midpoint, fitted to beta * d(rho)/dx + nu * lap(w)."""
    ys, bs, vs = [], [], []
    for (u0, v0, r0), (u1, v1, r1) in zip(frames[:-1], frames[1:]):
        w0, w1 = curl(u0, v0), curl(u1, v1)
        um, vm, rm, wm = (u0 + u1) / 2, (v0 + v1) / 2, (r0 + r1) / 2, (w0 + w1) / 2
        dwdt = (w1 - w0) / sim.dt + um * ddx(wm) + vm * ddy(wm)
        m = analysis_mask(sim, rm)
        ys.append(dwdt[m]); bs.append(ddx(rm)[m]); vs.append(lap(wm)[m])
    y = torch.cat(ys); A = torch.stack([torch.cat(bs), torch.cat(vs)], 1)
    coef = torch.linalg.solve(A.T @ A, A.T @ y)
    beta_only = float((A[:, 0] @ y) / (A[:, 0] @ A[:, 0]))
    ex = lambda r: 1 - float(r @ r / (y @ y))
    return {'beta': float(coef[0]), 'nu': float(coef[1]), 'explained_both': ex(y - A @ coef),
            'beta_only': beta_only, 'explained_beta_only': ex(y - A[:, 0] * beta_only)}


def analysis_mask(sim, rho):
    return (rho > 0.05) & (sim.Y > 30) & (sim.Y < sim.ny - 10)


def fit_particles(sim, frames, iters, lr):
    steps, targets, masks = [], [], []
    for (u0, v0, r0), (u1, v1, _) in zip(frames[:-1], frames[1:]):
        steps.append(VortexParticleStep(sim, u0, v0, r0))
        targets.append(curl(u1, v1))
        masks.append(analysis_mask(sim, r0))

    def loss_fn(beta, nu):
        sq = sum(((s(beta, nu) - t)[m] ** 2).sum() for s, t, m in zip(steps, targets, masks))
        return sq / sum(int(m.sum()) for m in masks)

    # beta is a plain parameter (its sign matters); nu = softplus(raw_nu) >= 0, as in plan 1.
    # beta is stored x10 so one Adam learning rate suits both (beta itself is ~1e-2).
    beta = torch.zeros((), dtype=DTYPE, requires_grad=True)
    raw_nu = torch.tensor(-6.0, dtype=DTYPE, requires_grad=True)
    opt = torch.optim.Adam([beta, raw_nu], lr=lr)
    history = []
    for i in range(iters):
        opt.zero_grad()
        loss = loss_fn(beta * 0.1, F.softplus(raw_nu))
        loss.backward()
        opt.step()
        if i % max(1, iters // 10) == 0 or i == iters - 1:
            history.append({'iter': i, 'loss': loss.item(), 'beta': beta.item() * 0.1,
                            'nu': F.softplus(raw_nu).item()})
    with torch.no_grad():
        b, n = beta.item() * 0.1, F.softplus(raw_nu).item()
        l_fit, l_none = float(loss_fn(b, n)), float(loss_fn(0.0, 0.0))
        # Closed-form optimum of the same (linear) objective, to confirm GD converged.
        rows = [(s.dt * s.b_moved[m], s.dt * s.l_moved[m], (t - s.base)[m]) for s, t, m in zip(steps, targets, masks)]
        A = torch.stack([torch.cat([r[0] for r in rows]), torch.cat([r[1] for r in rows])], 1)
        y = torch.cat([r[2] for r in rows])
        closed = torch.linalg.solve(A.T @ A, A.T @ y)
    return {'beta': b, 'nu': n, 'explained_vs_buoyancy_free': 1 - l_fit / l_none,
            'closed_form_beta': float(closed[0]), 'closed_form_nu': float(closed[1]),
            'history': history}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--beta_true', type=float, default=0.02)
    p.add_argument('--steps', type=int, default=260)
    p.add_argument('--save_from', type=int, default=120)
    p.add_argument('--iters', type=int, default=600)
    p.add_argument('--lr', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='ref/results/pilot2d_vortex.json')
    args = p.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    sim = Plume2D(beta=args.beta_true, seed=args.seed)
    frames = sim.run(args.steps, args.save_from)
    ls = midpoint_lstsq(sim, frames)
    gd = fit_particles(sim, frames, args.iters, args.lr)
    result = {'beta_true': args.beta_true, 'frames': len(frames), 'midpoint_lstsq': ls,
              'vortex_particle_gd': gd, 'runtime_s': round(time.time() - t0, 1)}

    print(f"true beta                              : {args.beta_true:.4f}")
    print(f"midpoint lstsq (toy method)            : beta={ls['beta']:.4f} nu={ls['nu']:+.4f}  "
          f"explained {ls['explained_both']:.1%} (beta only {ls['explained_beta_only']:.1%})")
    print(f"vortex-particle step, Adam             : beta={gd['beta']:.4f} nu={gd['nu']:.4f}  "
          f"explained vs buoyancy-free {gd['explained_vs_buoyancy_free']:.1%}")
    print(f"same objective, closed form            : beta={gd['closed_form_beta']:.4f} nu={gd['closed_form_nu']:+.4f}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"Wrote {out} ({result['runtime_s']} s)")


if __name__ == '__main__':
    main()
