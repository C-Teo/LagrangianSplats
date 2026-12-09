"""The correction field v_corr of Plan 2 (section 1.3): a divergence-free RBF velocity added to
the vortex velocity, v = poisson_velocity(splat_vorticity(...)) + v_corr.

The kernel is TiDFRBF's (velocity_common/dfrbf.py) with the Wendland C4 radial function: a
kernel with centre c, radius R and weight w contributes M((x - c) / R) w, where for y with
r = |y| < 1

    M(y) = (2 c2(r) - c1(r) r^2) I + c1(r) y y^T,   c1 = 30 (1 - r)^4,   c2 = (1 + 4r - 5r^2)(1 - r)^4,

i.e. (grad grad^T - I laplacian) of a Wendland C4 function up to a constant, so every kernel is
divergence-free. TiDFRBF evaluates every kernel at every query point, which is too slow for the
solver grid at every substep. Here the centres sit on a lattice aligned with the grid (every
`stride`-th node in each axis, starting at node 0) and all kernels share one radius, so on the
grid the field is a strided transposed convolution of the weights with one fixed 3x3 stencil:
exact, and as cheap as a few small convolutions. `forward(points)` evaluates the same field at
arbitrary points directly (for checks and for the model's generic correction hook).

The field is scaled so that independent unit weights give an rms velocity of about 1 whatever
the lattice spacing and radius (`scale`, from the stencil): the kernels overlap more on finer
lattices, and without it the same learning rate would mean a different velocity step for each
kernel count of the ablation. TiDFRBF with weights scale * w gives the same field.

Weights start at zero, so a fit starts from the pure vortex model; `kernels=0` (no correction)
is the pure vortex model, the key ablation of Plan 2 (kernel_num in {0, 1e3, 1e4, 1e5}).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .splat import Grid


def dfrbf_matrix(y: torch.Tensor) -> torch.Tensor:
    """TiDFRBF's Wendland C4 kernel matrix M(y) [..., 3, 3] for normalised offsets y [..., 3];
    zero for |y| >= 1."""
    r = y.norm(dim=-1)
    t = (1 - r).clamp_min(0) ** 4
    c1 = 30 * t
    c2 = (1 + 4 * r - 5 * r * r) * t
    eye = torch.eye(3, dtype=y.dtype, device=y.device)
    m = (2 * c2 - c1 * r * r)[..., None, None] * eye + c1[..., None, None] * y[..., :, None] * y[..., None, :]
    return torch.where((r < 1)[..., None, None], m, torch.zeros_like(m))


def lattice_count(shape, stride: int) -> int:
    """Kernels on a lattice of every stride-th node, covering the grid (last centre >= last node)."""
    return math.prod(math.ceil((n - 1) / stride) + 1 for n in shape)


def stride_for_kernels(shape, kernels: int) -> int:
    """The lattice stride whose kernel count is closest to `kernels` (in ratio)."""
    if kernels < 1:
        raise ValueError('kernels must be positive')
    return min(range(1, max(shape) + 1), key=lambda s: (abs(math.log(lattice_count(shape, s) / kernels)), s))


class LatticeDFRBF(nn.Module):
    """v_corr on a lattice of divergence-free RBF kernels (see the module doc).

    stride         lattice spacing in grid nodes
    radius_factor  kernel radius R in lattice spacings (R = radius_factor * stride * h)"""

    def __init__(self, grid: Grid, stride: int, radius_factor: float = 2.0, *, device=None,
                 dtype=torch.float32, trainable: bool = True):
        super().__init__()
        if stride < 1:
            raise ValueError('stride must be a positive integer')
        if not radius_factor > 0:
            raise ValueError('radius_factor must be positive')
        self.grid, self.stride, self.radius_factor = grid, int(stride), float(radius_factor)
        self.lattice = tuple(math.ceil((n - 1) / self.stride) + 1 for n in grid.shape)
        self.radius = self.radius_factor * self.stride * grid.h
        self.weights = nn.Parameter(torch.zeros(*self.lattice, 3, device=device, dtype=dtype),
                                    requires_grad=trainable)
        # Stencil over node offsets o in [-P, P]^3; conv_transpose3d weight [in = weight
        # component j, out = velocity component i, offsets] = M_ij(o h / R).
        self.reach = int(math.floor(self.radius / grid.h))
        o = torch.arange(-self.reach, self.reach + 1, device=device, dtype=dtype) * grid.h / self.radius
        y = torch.stack(torch.meshgrid(o, o, o, indexing='ij'), dim=-1)
        m = dfrbf_matrix(y)
        # Independent unit weights: E|v|^2 at a node = sum over the kernels reaching it of
        # |M|_F^2, averaged over the node's position relative to the lattice.
        self.scale = math.sqrt(self.stride ** 3 / float(m.square().sum()))
        self.register_buffer('stencil', (self.scale * m).permute(4, 3, 0, 1, 2).contiguous(), persistent=False)

    @property
    def n_kernels(self) -> int:
        return math.prod(self.lattice)

    def centers(self) -> torch.Tensor:
        """Kernel centres [n_kernels, 3] in grid coordinates (node i at i * h), lattice order."""
        axes = [torch.arange(n, device=self.weights.device, dtype=self.weights.dtype) * self.stride * self.grid.h
                for n in self.lattice]
        return torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1).reshape(-1, 3)

    def grid_velocity(self) -> torch.Tensor:
        """v_corr on the grid nodes [Nx, Ny, Nz, 3]."""
        w = self.weights.permute(3, 0, 1, 2)[None]
        v = F.conv_transpose3d(w, self.stencil, stride=self.stride, padding=self.reach)[0]
        nx, ny, nz = self.grid.shape
        return v[:, :nx, :ny, :nz].permute(1, 2, 3, 0)

    def forward(self, points: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        """v_corr at arbitrary points [N, 3] (direct sum over all kernels, in chunks)."""
        c, w = self.centers(), self.weights.reshape(-1, 3)
        out = []
        for q in points.split(chunk):
            m = dfrbf_matrix((q[:, None, :] - c[None]) / self.radius)          # [n, K, 3, 3]
            out.append(self.scale * torch.einsum('nkij,kj->ni', m, w))
        return torch.cat(out) if out else points.new_zeros(0, 3)

    def penalty(self) -> torch.Tensor:
        """mean |v_corr|^2 over the grid nodes (Plan 2's lambda_c term, without lambda_c)."""
        return self.grid_velocity().square().sum(-1).mean()

    def config(self) -> dict:
        return {'stride': self.stride, 'radius_factor': self.radius_factor, 'n_kernels': self.n_kernels,
                'scale': self.scale,
                'grid_shape': list(self.grid.shape), 'h': self.grid.h}

    def state(self) -> dict:
        """What run outputs save: the config and the weights (CPU)."""
        return {**self.config(), 'weights': self.weights.detach().cpu()}

    @classmethod
    def from_state(cls, saved: dict, grid: Grid, *, device=None, trainable: bool = False) -> LatticeDFRBF:
        if list(saved['grid_shape']) != list(grid.shape) or float(saved['h']) != float(grid.h):
            raise ValueError(f"Saved correction is for grid {saved['grid_shape']} h={saved['h']}, "
                             f'not {list(grid.shape)} h={grid.h}')
        module = cls(grid, int(saved['stride']), float(saved['radius_factor']), device=device,
                     dtype=saved['weights'].dtype, trainable=trainable)
        with torch.no_grad():
            module.weights.copy_(saved['weights'].to(module.weights))
        return module
