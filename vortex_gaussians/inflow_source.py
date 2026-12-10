"""Inflow source: newborn inflow Gaussians carry the vorticity of an upward jet.

In GT the smoke enters through a fixed inlet with a strong upward jet. Stage 2's inflow groups
appear at their birth frames with zero circulation, so nothing pushes them and the bottom of the
plume is slow (technical report, Section 22). In a vortex model a jet leaving a nozzle is a
cylindrical vortex sheet at the jet's edge. Each inflow group is therefore born with the
circulation of the jet profile

    u(x)   = a * g(r) * e_up,     g(r) = (1 - tanh((r - R) / w)) / 2
    omega  = curl(u)              azimuthal, concentrated in a shell of width ~w at r = R
    Gamma  = circulation_from_vorticity(x_group, omega)       (as the learned initial flow)

where r is the horizontal distance from the group's centre and R the group's radius, both
measured from the group itself: centre = per-axis median of the horizontal coordinates,
R = sqrt(2) * median horizontal distance (exact for a uniform disc). The vorticity reaches only
the grid nodes the group deposits onto, so each birth adds a ring stack of the group's height H.

a (`strength`, velocity units) is the velocity jump across the sheet that a group carries; it is
the only parameter, shared by every birth and fitted with the flow. It is not the exit speed:
in the slug model a jet of speed U sheds circulation at U^2 / 2 per unit time, so a birth every
dt_frame corresponds to a = U^2 * dt_frame / (2 H) (`exit_speed` inverts this for reporting).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .initial_flow import circulation_from_vorticity, curl
from .splat import Grid


class InflowJet(nn.Module):
    def __init__(self, grid: Grid, strength: float = 0.0, *, width: float | None = None, up_axis: int = 1,
                 trainable: bool = True, device=None, dtype=torch.float32):
        super().__init__()
        width = grid.h if width is None else float(width)
        if not math.isfinite(strength):
            raise ValueError('The jet strength must be finite')
        if not (math.isfinite(width) and width > 0):
            raise ValueError('The jet edge width must be positive')
        if up_axis not in (0, 1, 2):
            raise ValueError('up_axis must be 0, 1 or 2')
        self.grid, self.width, self.up_axis = grid, width, up_axis
        self.horizontal = [a for a in range(3) if a != up_axis]
        self.strength = nn.Parameter(torch.tensor(float(strength), device=device, dtype=dtype),
                                     requires_grad=trainable)
        self.register_buffer('_points', grid.points(device=device, dtype=dtype), persistent=False)

    def geometry(self, x: torch.Tensor):
        """(centre [2], radius, height) of a group at x [N, 3]; fixed by the group, no gradient."""
        x = x.detach()
        horiz = x[:, self.horizontal]
        centre = horiz.median(dim=0).values
        radius = math.sqrt(2.0) * float((horiz - centre).norm(dim=1).median())
        up = x[:, self.up_axis]
        return centre, max(radius, self.width), float(up.max() - up.min())

    def velocity(self, x: torch.Tensor) -> torch.Tensor:
        """The jet profile u on the grid nodes [X, Y, Z, 3] for the group at x."""
        centre, radius, _ = self.geometry(x)
        p = self._points.to(x.dtype)
        r = (p[..., self.horizontal] - centre.to(p)).norm(dim=-1)
        g = 0.5 * (1.0 - torch.tanh((r - radius) / self.width))
        e = torch.zeros(3, device=p.device, dtype=p.dtype)
        e[self.up_axis] = 1.0
        return self.strength.to(p) * g[..., None] * e

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Circulation [N, 3] for a group born at x [N, 3]."""
        if x.shape[0] == 0:
            return torch.zeros_like(x)
        omega = curl(self.velocity(x), self.grid)
        return circulation_from_vorticity(x, omega, self.grid).to(x.dtype)

    def exit_speed(self, x: torch.Tensor, frame_dt: float) -> float:
        """Slug-model exit speed U for a birth every frame_dt: a = U^2 frame_dt / (2 H), signed."""
        _, _, height = self.geometry(x)
        a = float(self.strength)
        return math.copysign(math.sqrt(2.0 * abs(a) * height / frame_dt), a) if frame_dt > 0 else float('nan')

    def config(self) -> dict:
        return {'strength': float(self.strength), 'width': self.width, 'up_axis': self.up_axis}

    @classmethod
    def from_config(cls, config: dict, grid: Grid, *, strength: float | None = None, device=None,
                    dtype=torch.float32, trainable: bool = False) -> 'InflowJet':
        """Rebuild a saved jet (fit.json's 'inflow_jet'); strength overrides the saved value."""
        return cls(grid, config['strength'] if strength is None else strength, width=config['width'],
                   up_axis=config['up_axis'], trainable=trainable, device=device, dtype=dtype)
