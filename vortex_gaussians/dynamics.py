"""One vortex-Gaussian step (Plan 2, section 1.2): advect, stretch, baroclinic torque, diffuse.

    v       = poisson_velocity(splat_vorticity(x, Gamma, s2)) + v_corr
    dx/dt     = v(x)
    dGamma/dt = (grad v(x)) Gamma + V beta (grad rho(x) x e_up)
    ds2/dt    = 2 nu                      vortex core diffusion
    ds2_rho/dt= 2 kappa                   smoke diffusion

integrated with midpoint RK2 (VortexFlow.step; the field is re-solved at the midpoint). The
stretching term uses the corrected contraction (Gamma . grad) v = sum_j Gamma_j dv_i/dx_j
from Plan 1's bug check, not the original transposed einsum.

V_i is the volume a Gaussian stands for. On a regular particle lattice it is the lattice
cell volume; for smoke Gaussians it is mass / rho(x_i) (an SPH-style partition of unity,
so sum_i V_i f(x_i) approximates the integral of f over the smoke). The torque must use the
total splatted rho: a Gaussian's own density has zero gradient at its own centre.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class VortexState:
    """Vortex Gaussians. Gamma is a circulation vector (vorticity x volume)."""
    x: torch.Tensor                       # [N, 3] positions
    gamma: torch.Tensor                   # [N, 3] circulation
    s2: torch.Tensor                      # [N] vortex core variance
    mass: torch.Tensor | None = None      # [N] smoke mass carried (None: no density)
    s2_rho: torch.Tensor | None = None    # [N] smoke kernel variance
    volume: torch.Tensor | None = None    # [N] fixed volume; None means mass / rho(x)

    @property
    def n(self) -> int:
        return self.x.shape[0]

    def append(self, other: 'VortexState') -> 'VortexState':
        """Concatenate (inflow Gaussians enter the window this way, with Gamma = 0)."""
        def cat(a, b):
            if a is None and b is None:
                return None
            if a is None or b is None:
                raise ValueError('both states must define the same optional fields')
            return torch.cat([a, b])
        return VortexState(torch.cat([self.x, other.x]), torch.cat([self.gamma, other.gamma]),
                           torch.cat([self.s2, other.s2]), cat(self.mass, other.mass),
                           cat(self.s2_rho, other.s2_rho), cat(self.volume, other.volume))

    def detach(self) -> 'VortexState':
        d = lambda t: None if t is None else t.detach()
        return VortexState(d(self.x), d(self.gamma), d(self.s2), d(self.mass), d(self.s2_rho), d(self.volume))


def stretching(grad_v: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """(Gamma . grad) v with grad_v[..., i, j] = d v_i / d x_j."""
    return torch.einsum('...ij,...j->...i', grad_v, gamma)


def baroclinic(grad_rho: torch.Tensor, up_axis: int = 1) -> torch.Tensor:
    """curl(rho e_up) = grad(rho) x e_up, for grad_rho [..., 3]."""
    e = torch.zeros(3, device=grad_rho.device, dtype=grad_rho.dtype)
    e[up_axis] = 1.0
    return torch.linalg.cross(grad_rho, e.expand_as(grad_rho), dim=-1)


def clip_norm(gamma: torch.Tensor, max_norm: float | None) -> torch.Tensor:
    if max_norm is None:
        return gamma
    norm = gamma.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    return gamma * torch.clamp(max_norm / norm, max=1.0)
