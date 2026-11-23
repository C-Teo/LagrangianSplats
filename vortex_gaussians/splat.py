"""Grid, splatting and sampling for vortex Gaussians (Plan 2, section 1.1).

Conventions (shared by the whole package):
  * A field is a tensor [Nx, Ny, Nz] or [Nx, Ny, Nz, C]; node (i, j, k) sits at (i*h, j*h, k*h),
    so the domain is [0, (N-1) h] on each axis. This matches the training grid
    (nodes at linspace(0, L, n) in utils/splat_grid.py) when h = L / (n - 1).
  * Positions x are [N, 3] in the same physical units, components in (x, y, z) order.
  * Gradients grad[..., i, j] = d v_i / d x_j (same as compute_velocity_gradient_torch).

Everything here is differentiable (positions, values and core variances), unlike
utils/splat_grid.splat_density, which is a detached conditioning input for Stage 1.

A Gaussian i deposits values_i * G(x - x_i; s2_i I) with G normalised to unit integral,
so a circulation vector Gamma_i gives vorticity omega(x) = sum_i Gamma_i G(x - x_i).
Implementation: trilinear scatter onto nodes, then a separable Gaussian blur whose variance
is s2 minus the trilinear hat's own variance (h^2/6 per axis). Gaussians are grouped by
core variance so each group needs one blur; with uniform viscous growth the variance only
depends on the Gaussian's age, so there are only a few distinct values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

HAT_VARIANCE = 1.0 / 6.0      # variance of the trilinear hat kernel, in cells^2


@dataclass(frozen=True)
class Grid:
    shape: tuple            # (Nx, Ny, Nz)
    h: float = 1.0          # node spacing

    @property
    def lengths(self):
        return tuple((n - 1) * self.h for n in self.shape)

    @property
    def cell_volume(self) -> float:
        return self.h ** 3

    def points(self, device=None, dtype=torch.float32) -> torch.Tensor:
        """Node positions [Nx, Ny, Nz, 3]."""
        axes = [torch.arange(n, device=device, dtype=dtype) * self.h for n in self.shape]
        return torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1)

    def inside(self, x: torch.Tensor) -> torch.Tensor:
        L = torch.tensor(self.lengths, device=x.device, dtype=x.dtype)
        return ((x >= 0) & (x <= L)).all(-1)


def scatter_trilinear(x: torch.Tensor, values: torch.Tensor, grid: Grid) -> torch.Tensor:
    """Deposit values [N] or [N, C] at x [N, 3] onto nodes; returns a density (per volume).

    Points outside the domain are dropped. sum(result) * h^3 equals the sum of the values
    that were inside.
    """
    squeeze = values.dim() == 1
    if squeeze:
        values = values[:, None]
    nx, ny, nz = grid.shape
    C = values.shape[1]
    # Outside points get zero weight rather than being indexed out, so shapes never depend on
    # the data (activation checkpointing recomputes the step and CUDA index_add is not
    # bit-deterministic, so a point on the boundary could otherwise flip in or out).
    keep = grid.inside(x)
    values = values * keep[:, None].to(values.dtype)
    dims = torch.tensor(grid.shape, device=x.device)
    idx = x / grid.h
    base = torch.clamp(torch.floor(idx.detach()).long(), min=torch.zeros_like(dims), max=dims - 2)
    frac = (idx - base.to(idx.dtype)).clamp(0.0, 1.0)   # differentiable in x inside the domain
    out = torch.zeros(nx * ny * nz, C, device=x.device, dtype=values.dtype)
    for dx in (0, 1):
        wx = frac[:, 0] if dx else 1 - frac[:, 0]
        for dy in (0, 1):
            wy = frac[:, 1] if dy else 1 - frac[:, 1]
            for dz in (0, 1):
                wz = frac[:, 2] if dz else 1 - frac[:, 2]
                lin = ((base[:, 0] + dx) * ny + (base[:, 1] + dy)) * nz + (base[:, 2] + dz)
                out = out.index_add(0, lin, values * (wx * wy * wz)[:, None])
    out = out.view(nx, ny, nz, C) / grid.cell_volume
    return out[..., 0] if squeeze else out


def sample_trilinear(field: torch.Tensor, x: torch.Tensor, grid: Grid, outside: str = 'border') -> torch.Tensor:
    """Sample field [Nx,Ny,Nz] or [Nx,Ny,Nz,C] at x [N, 3]; returns [N] or [N, C].

    outside='border' clamps to the boundary value, 'zeros' returns 0 outside the domain.
    Differentiable in both the field and x.
    """
    squeeze = field.dim() == 3
    f = field[..., None] if squeeze else field
    vol = f.permute(3, 0, 1, 2)[None]                       # [1, C, Nx, Ny, Nz]  (D=x, H=y, W=z)
    L = torch.tensor(grid.lengths, device=x.device, dtype=x.dtype)
    g = 2 * x / L - 1                                       # align_corners=True mapping
    g = g[:, [2, 1, 0]].view(1, -1, 1, 1, 3).to(vol.dtype)  # grid_sample wants (W, H, D) = (z, y, x)
    out = F.grid_sample(vol, g, mode='bilinear', padding_mode='border' if outside == 'border' else 'zeros',
                        align_corners=True)
    out = out.view(f.shape[-1], -1).t()
    return out[:, 0] if squeeze else out


def _kernel1d(var: torch.Tensor, h: float, radius: int) -> torch.Tensor:
    t = torch.arange(-radius, radius + 1, device=var.device, dtype=var.dtype) * h
    k = torch.exp(-0.5 * t ** 2 / var)
    return k / k.sum()


def gaussian_blur(field: torch.Tensor, var, grid: Grid) -> torch.Tensor:
    """Separable Gaussian blur with zero padding. var (physical units^2) may be a tensor
    that requires grad. field is [Nx,Ny,Nz] or [Nx,Ny,Nz,C]."""
    var = torch.as_tensor(var, device=field.device, dtype=field.dtype)
    if float(var.detach()) <= 1e-4 * grid.h ** 2:
        return field
    squeeze = field.dim() == 3
    f = field[..., None] if squeeze else field
    radius = max(1, int(math.ceil(4 * math.sqrt(float(var.detach())) / grid.h)))
    k = _kernel1d(var, grid.h, radius)
    out = f.permute(3, 0, 1, 2)[:, None]                    # [C, 1, Nx, Ny, Nz]
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = -1
        pad = [0, 0, 0]
        pad[axis] = radius
        out = F.conv3d(out, k.view(shape), padding=tuple(pad))
    out = out[:, 0].permute(1, 2, 3, 0)
    return out[..., 0] if squeeze else out


def variance_groups(s2: torch.Tensor, max_groups: int = 8, tol: float = 1e-4):
    """Group Gaussians by core variance. Returns [(index tensor, group variance)], where the
    group variance is the mean of its members' s2 (so it stays differentiable)."""
    key = s2.detach()
    uniq, inv = torch.unique(torch.round(key / tol), return_inverse=True)
    if len(uniq) > max_groups:
        edges = torch.quantile(key.float(), torch.linspace(0, 1, max_groups + 1, device=key.device)[1:-1])
        inv = torch.bucketize(key.float(), edges)
    groups = []
    for g in torch.unique(inv):
        idx = (inv == g).nonzero(as_tuple=True)[0]
        groups.append((idx, s2[idx].mean()))
    return groups


def splat_gaussians(x: torch.Tensor, values: torch.Tensor, s2, grid: Grid, max_groups: int = 8) -> torch.Tensor:
    """sum_i values_i G(. - x_i; s2_i) on the grid nodes. values [N] or [N, C]; s2 [N] or scalar."""
    s2 = torch.as_tensor(s2, device=x.device, dtype=x.dtype)
    if s2.dim() == 0:
        s2 = s2.expand(x.shape[0])
    hat = HAT_VARIANCE * grid.h ** 2
    total = None
    for idx, var in variance_groups(s2, max_groups):
        part = gaussian_blur(scatter_trilinear(x[idx], values[idx], grid), torch.clamp(var - hat, min=0.0), grid)
        total = part if total is None else total + part
    if total is None:
        C = () if values.dim() == 1 else (values.shape[1],)
        total = torch.zeros(*grid.shape, *C, device=x.device, dtype=values.dtype)
    return total


def grid_gradient(field: torch.Tensor, grid: Grid) -> torch.Tensor:
    """Central-difference gradient (one-sided at the faces). [Nx,Ny,Nz] -> [...,3];
    [Nx,Ny,Nz,C] -> [..., C, 3] with out[..., i, j] = d f_i / d x_j."""
    grads = torch.gradient(field, spacing=grid.h, dim=(0, 1, 2))
    return torch.stack(grads, dim=-1)
