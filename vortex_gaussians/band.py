"""Invisible vortex particles in a band around the smoke (report Section 27).

The vortex Gaussians are Stage 1's smoke Gaussians, so vorticity outside the visible smoke has no
particle to carry it. Band particles fill that gap. They carry circulation and move with the
flow, but have zero smoke mass (no density, no buoyancy torque) and zero opacity (never seen),
and appearance drift skips them.

Placement uses no GT: the grid nodes within `width` nodes of those the smoke particles deposit
onto, minus those nodes themselves, grouped into block^3 blocks of the grid; one particle per
block sits at the centroid of its band nodes and owns their volume. A band particle's circulation
is omega(x) times that volume (BandCirculation), so a few particles carry the vorticity of the
whole band; sharing node vorticity as the smoke particles do would give each only its own node's.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from .dynamics import VortexState
from .splat import Grid, sample_trilinear, scatter_trilinear

HIDDEN_OPACITY_LOGIT = -30.0     # sigmoid = 9e-14: far below the rasterizer's 1/255 alpha cut
NEVER_BORN = 1e9                 # birth frame for drift: never alive, so never drifts or penalised


def covered_nodes(x: torch.Tensor, grid: Grid) -> torch.Tensor:
    """Grid nodes the particles deposit onto (trilinear), [Nx, Ny, Nz] bool."""
    return scatter_trilinear(x, torch.ones_like(x[:, 0]), grid) > 1e-8


def band_particles(x: torch.Tensor, grid: Grid, *, width: int = 1, block: int = 3):
    """Positions [m, 3] and owned volumes [m] of band particles around particles x (see module doc)."""
    if width < 1 or block < 1:
        raise ValueError('width and block must be >= 1')
    cover = covered_nodes(x, grid)
    near = F.max_pool3d(cover.float()[None, None], 2 * width + 1, stride=1, padding=width)[0, 0] > 0
    band = near & ~cover
    idx = band.nonzero()                                     # [k, 3] node indices
    if len(idx) == 0:
        return x.new_zeros((0, 3)), x.new_zeros((0,))
    blocks = idx // block
    dims = torch.tensor([math.ceil(n / block) for n in grid.shape], device=idx.device)
    key = (blocks[:, 0] * dims[1] + blocks[:, 1]) * dims[2] + blocks[:, 2]
    _, owner = torch.unique(key, return_inverse=True)
    m = int(owner.max()) + 1
    count = torch.zeros(m, device=x.device, dtype=x.dtype).index_add_(0, owner, torch.ones_like(owner, dtype=x.dtype))
    nodes = idx.to(x.dtype) * grid.h
    pos = torch.zeros(m, 3, device=x.device, dtype=x.dtype).index_add_(0, owner, nodes) / count[:, None]
    return pos, count * grid.cell_volume


def add_band(window, positions: torch.Tensor, s2: float):
    """The window with band particles appended to its initial particles (zero circulation, zero
    mass, hidden appearance). Returns (window, (start, stop)) with the band's index range."""
    from .train_vortex import Appearance, Window
    s, a = window.initial, window.appearance
    m, n0 = len(positions), s.n
    if s.volume is not None:
        raise ValueError('Band particles need volumes from mass / rho (state.volume is set)')
    zeros = positions.new_zeros(m)
    band = VortexState(positions.to(s.x), torch.zeros_like(positions).to(s.gamma),
                       s.s2.new_full((m,) + tuple(s.s2.shape[1:]), s2),
                       None if s.mass is None else zeros.to(s.mass),
                       None if s.s2_rho is None else s.s2_rho.new_full((m,) + tuple(s.s2_rho.shape[1:]), s2))
    hidden = Appearance(a.features_dc[:1].expand(m, -1, -1).clone(), a.features_rest[:1].expand(m, -1, -1).clone(),
                        a.opacity.new_full((m, 1), HIDDEN_OPACITY_LOGIT), a.scaling.amin(0, keepdim=True).expand(m, -1).clone(),
                        a.rotation[:1].expand(m, -1).clone(), sh_degree=a.sh_degree)
    rest = Appearance(*(getattr(a, k)[n0:] for k in ('features_dc', 'features_rest', 'opacity', 'scaling',
                                                     'rotation')), sh_degree=a.sh_degree)
    appearance = a.head(n0).cat(hidden).cat(rest)
    return Window(window.start, window.frames, s.append(band), window.inflow, appearance), (n0, n0 + m)


def hide_from_drift(drift, span):
    """Band rows of an AppearanceDrift never become alive: no drift, not in its penalty."""
    with torch.no_grad():
        drift.births[span[0]:span[1]] = NEVER_BORN


class BandCirculation(nn.Module):
    """An InitialFlow-like module with band particles at indices [start, stop).

    Other particles get inner(x) (node vorticity shared among them, as before); band particles
    get inner's vorticity at their position times their owned volume. Exposes u, factor,
    penalty(), velocity() and vorticity() of inner, so fit_window, fit_chain and the saved
    initial_flow.pt / correction_*.pt are unchanged."""

    def __init__(self, inner: nn.Module, span, volume: torch.Tensor):
        super().__init__()
        self.inner = inner
        self.start, self.stop = int(span[0]), int(span[1])
        if self.stop - self.start != len(volume):
            raise ValueError(f'{len(volume)} band volumes for indices {self.start}..{self.stop}')
        self.register_buffer('volume', volume.detach().clone())

    @property
    def u(self):
        return self.inner.u

    @property
    def factor(self):
        return self.inner.factor

    def penalty(self):
        return self.inner.penalty()

    def velocity(self):
        return self.inner.velocity()

    def vorticity(self):
        return self.inner.vorticity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.start, self.stop
        if len(x) < b:
            raise ValueError(f'{len(x)} positions, band ends at {b}')
        visible = self.inner(torch.cat([x[:a], x[b:]]))
        omega = self.inner.vorticity().to(x)
        band = sample_trilinear(omega, x[a:b], self.inner.grid, outside='zeros') * self.volume[:, None].to(x)
        return torch.cat([visible[:a], band, visible[a:]])
