"""CPU smoke test for the gradient bridge used by the Stage 2 camera fit."""
from utils.security import harden_runtime

harden_runtime()

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from vortex_gaussians import Grid, VortexFlow
from vortex_gaussians.video import backward_position_loss, state_from_gaussians, world_positions


class SyntheticTransform:
    """A fixed smoke-to-world transform for the CPU fixture."""

    def smoke2world(self, positions):
        return positions.roll(1, dims=-1) * positions.new_tensor([2.0, 3.0, 1.0]) + 0.5

    def world2smoke(self, positions):
        return ((positions - 0.5) / positions.new_tensor([2.0, 3.0, 1.0])).roll(-1, dims=-1)


def plot_fit(path, beta_history, loss_history, target_beta, target_dy, before_dy, after_dy):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 3.8), layout='constrained')
    FigureCanvasAgg(fig)
    beta_ax, loss_ax, motion_ax = fig.subplots(1, 3)

    beta_ax.plot(beta_history, 'o-', color='#176b87', markersize=4)
    beta_ax.axhline(target_beta, color='#555555', linestyle='--', label='Target')
    beta_ax.set(xlabel='Optimizer step', ylabel='Buoyancy coefficient', title='Buoyancy fit')
    beta_ax.legend(frameon=False)

    loss_ax.semilogy(loss_history, 'o-', color='#176b87', markersize=4)
    loss_ax.set(xlabel='Optimizer step', ylabel='Position mean squared error', title='Position loss')

    lo, hi = target_dy.min().item(), target_dy.max().item()
    motion_ax.plot([lo, hi], [lo, hi], '--', color='#555555', label='Perfect agreement')
    motion_ax.scatter(target_dy.numpy(), before_dy.numpy(), s=10, alpha=0.55,
                      color='#b55b34', label='Before fit')
    motion_ax.scatter(target_dy.numpy(), after_dy.numpy(), s=10, alpha=0.65,
                      color='#176b87', label='After fit')
    motion_ax.set(xlabel='Target displacement (grid cells)',
                  ylabel='Predicted displacement (grid cells)', title='Vertical particle motion')
    motion_ax.legend(frameon=False, fontsize=8)
    for ax in fig.axes:
        ax.grid(alpha=0.2)
    fig.suptitle('Stage 2 CPU check · synthetic particle targets')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot', type=Path, help='Save a PNG of the fit and particle motion')
    parser.add_argument('--iters', type=int, default=12, help='Number of optimizer steps')
    args = parser.parse_args()
    if args.iters < 1:
        parser.error('--iters must be at least 1')
    dtype = torch.float64
    grid = Grid((12, 14, 12))
    generator = torch.Generator().manual_seed(0)
    positions = torch.randn((120, 3), generator=generator, dtype=dtype)
    positions = positions + positions.new_tensor([5.0, 5.0, 5.0])
    transform = SyntheticTransform()
    origin = 0.5
    gaussians = SimpleNamespace(
        get_xyz=world_positions(positions, transform, grid.lengths, origin),
        get_opacity=positions.new_full((len(positions), 1), 0.2),
        get_scaling=torch.ones_like(positions),
    )
    initial = state_from_gaussians(gaussians, transform, grid.lengths, grid_origin=origin,
                                   vortex_sigma=1.5 ** 0.5, density_sigma=2.0 ** 0.5, rho_scale=1)
    torch.testing.assert_close(initial.x, positions)

    def rollout(flow):
        updated, _ = flow.step(initial, 1.0)
        return updated.x

    truth = VortexFlow(grid, 'periodic', beta_init=0.08, fit_beta=False, dtype=dtype)
    with torch.no_grad():
        target_centers = rollout(truth)
        target = world_positions(target_centers, transform, grid.lengths, origin)

    def position_loss(centers):
        return F.mse_loss(world_positions(centers, transform, grid.lengths, origin), target)

    flow = VortexFlow(grid, 'periodic', beta_init=0.02, dtype=dtype)
    before_centers = rollout(flow)
    loss = backward_position_loss(before_centers, position_loss)
    gradient = flow.raw_beta.grad.item()

    eps = 1e-4
    with torch.no_grad():
        original = flow.raw_beta.clone()
        flow.raw_beta.copy_(original + eps)
        high = position_loss(rollout(flow)).item()
        flow.raw_beta.copy_(original - eps)
        low = position_loss(rollout(flow)).item()
        flow.raw_beta.copy_(original)
    finite_difference = (high - low) / (2 * eps)
    if abs(gradient) < 1e-12:
        raise RuntimeError('Position loss did not produce a measurable buoyancy gradient')
    torch.testing.assert_close(torch.tensor(gradient), torch.tensor(finite_difference),
                               atol=1e-12, rtol=1e-4)

    optimizer = torch.optim.Adam([flow.raw_beta], lr=0.3, eps=1e-12)
    beta_history, loss_history = [], []
    for _ in range(args.iters):
        optimizer.zero_grad()
        beta_history.append(flow.beta.item())
        loss_history.append(backward_position_loss(rollout(flow), position_loss).item())
        optimizer.step()
    with torch.no_grad():
        after_centers = rollout(flow)
        final_loss = position_loss(after_centers).item()
    beta_history.append(flow.beta.item())
    loss_history.append(final_loss)
    if final_loss >= loss.item():
        raise RuntimeError('Fitting buoyancy did not lower the position loss')
    print(json.dumps({
        'optimizer_steps': args.iters,
        'target_beta': truth.beta.item(),
        'fitted_beta': flow.beta.item(),
        'initial_position_loss': loss.item(),
        'final_position_loss': final_loss,
        'autograd_raw_beta_gradient': gradient,
        'finite_difference_raw_beta_gradient': finite_difference,
    }, indent=2))
    if args.plot:
        y = initial.x[:, 1]
        plot_fit(args.plot, beta_history, loss_history, truth.beta.item(),
                 target_centers[:, 1] - y, before_centers.detach()[:, 1] - y, after_centers[:, 1] - y)
        print(f'Wrote {args.plot}')


if __name__ == '__main__':
    main()
