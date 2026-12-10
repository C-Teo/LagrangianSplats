"""VortexFlow: the learnable Stage 2 flow model (Plan 2, sections 1.2-1.4).

Holds the global physical coefficients (beta, nu, kappa), the Poisson solver and an optional
correction field v_corr. The state (positions, circulation, core variances) lives in a
VortexState and is advanced by `step`, so a window is just a Python loop that autograd can
see through.

Parameterisation follows Stage 1 (velocity_training/momentum.py): beta is a plain parameter
(its sign matters) stored divided by BETA_SCALE; nu and kappa are softplus(raw) * NU_SCALE so
they stay >= 0. A coefficient that is not fitted and initialised at 0 is exactly 0.

Correction field (Plan 2, 1.3): any nn.Module mapping points [M, 3] to velocities [M, 3]
(TiDFRBF in Week 3). It is evaluated on the grid nodes and added to the vortex velocity; its
gradient for the stretching term is taken by central differences. `correction=None` is the
pure-vortex model (the kernel_num=0 ablation). The penalty lambda_c * mean |v_corr|^2 is
returned in the step info for the training loop to add.

Inflow source: an optional nn.Module mapping a newborn inflow group's positions [N, 3] to its
circulation [N, 3] (vortex_gaussians.inflow_source.InflowJet). `born(group)` adds it to the
group's own circulation; the rollout calls it whenever an inflow group enters.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dynamics import VortexState, baroclinic, clip_norm, stretching
from .poisson import SpectralPoisson
from .splat import Grid, grid_gradient, sample_trilinear, splat_gaussians


def _inv_softplus(y: float) -> float:
    y = max(float(y), 1e-8)
    return y + math.log(-math.expm1(-y))


def limit_rate(rate: torch.Tensor, gamma: torch.Tensor, max_rate: float) -> torch.Tensor:
    """Scale each row of rate [N, 3] down so |rate| <= max_rate * |gamma| (rows already within
    the bound are returned unchanged; zero gamma gives zero rate)."""
    bound = max_rate * gamma.norm(dim=-1, keepdim=True)
    norm = rate.norm(dim=-1, keepdim=True)
    scale = torch.where(norm > bound, bound / norm.clamp_min(torch.finfo(rate.dtype).tiny), torch.ones_like(norm))
    return rate * scale


class VortexFlow(nn.Module):
    BETA_SCALE = 1e-2
    NU_SCALE = 1e-2

    def __init__(self, grid: Grid, boundary: str = 'free', *, beta_init=0.0, nu_init=0.0, kappa_init=0.0,
                 fit_beta=True, fit_nu=False, fit_kappa=False, up_axis=1, correction: nn.Module | None = None,
                 gamma_clip: float | None = None, rho_floor: float = 1e-3, volume_max: float | None = None,
                 max_groups: int = 8, volumes_from_state: bool = False, torque_inside_only: bool = False,
                 stretch_rate_max: float | None = None, inflow_source: nn.Module | None = None,
                 device=None, dtype=torch.float32):
        super().__init__()
        # Stability guards for long rollouts (off by default; see analysis/stage2_blowup_diagnostic.py):
        #   volume_max          caps V = mass / rho(x); particles in near-empty cells otherwise get V
        #                       up to mass / rho_floor and a large baroclinic torque.
        #   torque_inside_only  no baroclinic torque on particles outside the grid, where rho and its
        #                       gradient are only the clamped border values.
        #   stretch_rate_max    caps the stretching term per particle at stretch_rate_max * |Gamma|
        #                       (relative growth rate, 1 / time unit), so close particle pairs cannot
        #                       amplify each other without bound. Below the cap the term is unchanged.
        if stretch_rate_max is not None and not stretch_rate_max > 0:
            raise ValueError('stretch_rate_max must be positive')
        if volume_max is not None and not volume_max > 0:
            raise ValueError('volume_max must be positive')
        self.torque_inside_only, self.stretch_rate_max = torque_inside_only, stretch_rate_max
        # With a conditioning density (fields(state, rho)), particle volumes mass / rho(x) come
        # from that density by default; volumes_from_state takes them from the particles' own
        # splat instead, so an external rho only supplies the torque's density gradient.
        self.volumes_from_state = volumes_from_state
        self.grid, self.up_axis = grid, up_axis
        self.gamma_clip, self.rho_floor, self.volume_max, self.max_groups = gamma_clip, rho_floor, volume_max, max_groups
        self.poisson = SpectralPoisson(grid, boundary, device=device, dtype=dtype)
        self.raw_beta = nn.Parameter(torch.tensor(beta_init / self.BETA_SCALE, device=device, dtype=dtype),
                                     requires_grad=fit_beta)
        self._zero = {}
        for name, init, fit in (('nu', nu_init, fit_nu), ('kappa', kappa_init, fit_kappa)):
            raw = torch.tensor(_inv_softplus(init / self.NU_SCALE), device=device, dtype=dtype)
            setattr(self, f'raw_{name}', nn.Parameter(raw, requires_grad=fit))
            self._zero[name] = (not fit) and init == 0
        self.correction = correction
        self.inflow_source = inflow_source
        self._points = grid.points(device=device, dtype=dtype)

    # ---- coefficients --------------------------------------------------------------------
    @property
    def beta(self) -> torch.Tensor:
        return self.raw_beta * self.BETA_SCALE

    def _positive(self, name):
        raw = getattr(self, f'raw_{name}')
        if self._zero[name]:
            return torch.zeros((), device=raw.device, dtype=raw.dtype)
        return F.softplus(raw) * self.NU_SCALE

    @property
    def nu(self) -> torch.Tensor:
        return self._positive('nu')

    @property
    def kappa(self) -> torch.Tensor:
        return self._positive('kappa')

    def summary(self) -> dict:
        return {'beta': self.beta.item(), 'nu': self.nu.item(), 'kappa': self.kappa.item(),
                'boundary': self.poisson.boundary, 'correction': self.correction is not None,
                'inflow_source': self.inflow_source is not None}

    def born(self, group: VortexState) -> VortexState:
        """An inflow group as it enters the flow: plus the inflow source's circulation, if any."""
        if self.inflow_source is None:
            return group
        gamma = group.gamma + self.inflow_source(group.x).to(group.gamma)
        return VortexState(group.x, gamma, group.s2, group.mass, group.s2_rho, group.volume)

    # ---- fields --------------------------------------------------------------------------
    def vorticity_grid(self, state: VortexState) -> torch.Tensor:
        return splat_gaussians(state.x, state.gamma, state.s2, self.grid, self.max_groups)

    def density_grid(self, state: VortexState) -> torch.Tensor | None:
        if state.mass is None:
            return None
        return splat_gaussians(state.x, state.mass, state.s2_rho, self.grid, self.max_groups)

    def fields(self, state: VortexState, rho: torch.Tensor | None = None) -> dict:
        """Velocity, its gradient and density on the grid for the current state.

        rho: optional density grid [Nx,Ny,Nz] used instead of the state's own smoke (a
        conditioning input, e.g. the GT density in the synthetic validation)."""
        omega = self.vorticity_grid(state)
        v, grad = self.poisson.velocity(omega)
        out = {'omega': omega, 'v_vortex': v, 'projection_residual': self.poisson.last_projection_residual}
        if self.correction is not None:
            if hasattr(self.correction, 'grid_velocity'):      # e.g. LatticeDFRBF: exact on the nodes
                v_corr = self.correction.grid_velocity()
            else:
                v_corr = self.correction(self._points.reshape(-1, 3)).reshape(*self.grid.shape, 3)
            out['v_corr'] = v_corr
            v = v + v_corr
            grad = grad + grid_gradient(v_corr, self.grid)
            out['correction_penalty'] = (v_corr ** 2).mean()
        if rho is None:
            rho = self.density_grid(state)
        elif self.volumes_from_state and state.mass is not None:
            out['rho_volume'] = self.density_grid(state)
        out.update(v=v, grad=grad, rho=rho)
        return out

    def volumes(self, state: VortexState, rho_at_x: torch.Tensor | None) -> torch.Tensor | None:
        if state.volume is not None:
            return state.volume
        if state.mass is None or rho_at_x is None:
            return None
        vol = state.mass / rho_at_x.clamp_min(self.rho_floor)
        return vol if self.volume_max is None else vol.clamp_max(self.volume_max)

    # ---- dynamics ------------------------------------------------------------------------
    def rates(self, state: VortexState, f: dict):
        """Time derivatives at the state: (dx/dt, dGamma/dt) from the fields f of that state."""
        v, grad, rho = f['v'], f['grad'], f['rho']
        x = state.x
        vel = sample_trilinear(v, x, self.grid)
        grad_x = sample_trilinear(grad.reshape(*self.grid.shape, 9), x, self.grid).view(-1, 3, 3)
        dgamma = stretching(grad_x, state.gamma)
        if self.stretch_rate_max is not None:
            dgamma = limit_rate(dgamma, state.gamma, self.stretch_rate_max)
        if rho is not None:
            vol = self.volumes(state, sample_trilinear(f.get('rho_volume', rho), x, self.grid))
            if vol is not None:
                if self.torque_inside_only:
                    vol = vol * self.grid.inside(x).to(vol)
                grad_rho = sample_trilinear(grid_gradient(rho, self.grid), x, self.grid)
                dgamma = dgamma + self.beta * vol[:, None] * baroclinic(grad_rho, self.up_axis)
        return vel, dgamma

    def _advance(self, state: VortexState, dt, vel, dgamma) -> VortexState:
        s2_rho = None if state.s2_rho is None else state.s2_rho + 2 * self.kappa * dt
        return VortexState(state.x + dt * vel, clip_norm(state.gamma + dt * dgamma, self.gamma_clip),
                           state.s2 + 2 * self.nu * dt, state.mass, s2_rho, state.volume)

    def step(self, state: VortexState, dt: float, rho: torch.Tensor | None = None, fields: dict | None = None,
             integrator: str = 'midpoint'):
        """Advance the state by dt. Returns (new_state, info).

        integrator 'midpoint' (RK2, two Poisson solves) or 'euler' (one). The field must be
        recomputed at the midpoint: the motion is self-induced, so freezing the field over
        the step is only first order (a vortex ring's radius then grows in proportion to dt).
        rho, if given, is a conditioning density held fixed over the step. `fields` may be
        passed if the caller already computed them for `state` (to render or supervise v).
        """
        f = self.fields(state, rho) if fields is None else fields
        vel, dgamma = self.rates(state, f)
        if integrator == 'euler':
            new = self._advance(state, dt, vel, dgamma)
        elif integrator == 'midpoint':
            mid = self._advance(state, 0.5 * dt, vel, dgamma)
            vel, dgamma = self.rates(mid, self.fields(mid, rho))
            new = self._advance(state, dt, vel, dgamma)
        else:
            raise ValueError(f'unknown integrator {integrator!r}')

        v, grad = f['v'], f['grad']
        with torch.no_grad():
            info = {'cfl_velocity': float(dt * v.norm(dim=-1).max() / self.grid.h),
                    'cfl_gradient': float(dt * grad.abs().amax()),
                    'max_gamma': float(new.gamma.norm(dim=-1).max()) if new.gamma.numel() else 0.0,
                    'mean_speed': float(v.norm(dim=-1).mean()),
                    'projection_residual': f['projection_residual']}
        if 'correction_penalty' in f:
            info['correction_penalty'] = f['correction_penalty']
        return new, info
