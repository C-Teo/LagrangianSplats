"""Learnable initial circulation for the Stage 2 window trainer (Plan 2, item D).

The window's initial Gaussians need a circulation Gamma_0. The C1 oracle takes it from the GT
velocity: omega = curl(v_gt) on the solver grid, shared among the particles in each cell
(`circulation_from_vorticity`). Here the same map is applied to a field u that is learned:

    u      [cx, cy, cz, 3]   velocity-like field on a coarse grid (solver grid / factor)
    u_fine trilinear upsampling of u to the solver nodes
    omega  curl(u_fine)      divergence-free by construction
    Gamma_0 = circulation_from_vorticity(x_0, omega)

With factor 1 and u = v_gt this is exactly the C1 oracle. The coarse grid and an L2 penalty
on u keep the inverse problem small and smooth; u can start at zero, at GT or at the Stage 1
reconstruction's velocity for the start frame.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .splat import Grid, grid_gradient, sample_trilinear, scatter_trilinear


def curl(v: torch.Tensor, grid: Grid) -> torch.Tensor:
    """curl of a node field [X, Y, Z, 3] (central differences, one-sided at the faces)."""
    g = grid_gradient(v, grid)                      # g[..., i, j] = d v_i / d x_j
    return torch.stack([g[..., 2, 1] - g[..., 1, 2],
                        g[..., 0, 2] - g[..., 2, 0],
                        g[..., 1, 0] - g[..., 0, 1]], -1)


def circulation_from_vorticity(x: torch.Tensor, omega: torch.Tensor, grid: Grid) -> torch.Tensor:
    """Per-particle circulation carrying the grid vorticity: each node's omega x cell volume,
    shared among the particles that deposit onto it (as analysis/stage2_scalarsyn.source_share).
    Differentiable in omega."""
    count = scatter_trilinear(x, torch.ones_like(x[:, 0]), grid) * grid.cell_volume
    share = torch.where(count[..., None] > 1e-8, omega * grid.cell_volume / count[..., None].clamp_min(1e-8), 0)
    return sample_trilinear(share, x, grid, outside='zeros')


def coarse_shape(shape, factor: int):
    return tuple(math.ceil(n / factor) for n in shape)


def _resize(field: torch.Tensor, shape) -> torch.Tensor:
    """Trilinear resize of [X, Y, Z, C] node data to `shape` (corner nodes aligned)."""
    if tuple(field.shape[:3]) == tuple(shape):
        return field
    out = F.interpolate(field.permute(3, 0, 1, 2)[None], size=tuple(shape), mode='trilinear', align_corners=True)
    return out[0].permute(1, 2, 3, 0)


class InitialFlow(nn.Module):
    """Gamma_0(x) = circulation_from_vorticity(x, curl(upsample(u)))."""

    def __init__(self, grid: Grid, factor: int = 2, init: torch.Tensor | None = None, *, trainable: bool = True,
                 device=None, dtype=torch.float32):
        super().__init__()
        if factor < 1:
            raise ValueError('factor must be >= 1')
        self.grid, self.factor = grid, factor
        shape = coarse_shape(grid.shape, factor)
        u = torch.zeros(*shape, 3, device=device, dtype=dtype)
        if init is not None:
            if tuple(init.shape) != (*grid.shape, 3):
                raise ValueError(f'Initial velocity {tuple(init.shape)} is not on the solver grid {grid.shape}')
            u = _resize(init.to(u), shape)
        self.u = nn.Parameter(u, requires_grad=trainable)

    def velocity(self) -> torch.Tensor:
        """u on the solver nodes."""
        return _resize(self.u, self.grid.shape)

    def vorticity(self) -> torch.Tensor:
        return curl(self.velocity(), self.grid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return circulation_from_vorticity(x, self.vorticity().to(x), self.grid)

    def penalty(self) -> torch.Tensor:
        """Mean squared u (velocity units squared)."""
        return self.u.square().mean()
