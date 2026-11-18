"""Velocity from vorticity: solve -lap(psi) = omega, v = curl(psi), spectrally (Plan 2, 1.1).

Boundary options (Plan 2, design decision 3):
  'periodic'   the grid is one period. Exact for periodic data (the synthetic plume).
  'free'       zero-pad to 2N on every axis, then solve periodically: approximately free
               space; images sit at least one box length away. Default for the real scenes.
  'free_slip'  walls at the domain faces with v.n = 0 and zero tangential vorticity.
               Implemented as a mirror extension to 2(N-1) with a parity per component:
               along axis a, omega_a and psi_a are even and the other components odd
               (the DCT/DST pair). Solving the extended problem periodically gives exactly
               the wall problem, and v comes out with v_a odd (zero on the wall).

The solve projects omega onto its divergence-free part first (a splat of Gaussians is only
approximately solenoidal); `last_projection_residual` records how much was removed.

Derivatives are spectral (i k, with the Nyquist mode dropped for first derivatives), so
div(v) is zero to round-off on the solve grid; measured on the cropped grid with finite
differences it is only second-order small.

Velocity gradients come from the same spectrum (grad[..., i, j] = d v_i / d x_j).
"""

from __future__ import annotations

import math

import torch

from .splat import Grid

BOUNDARIES = ('periodic', 'free', 'free_slip')


class SpectralPoisson:
    def __init__(self, grid: Grid, boundary: str = 'free', device=None, dtype=torch.float32):
        if boundary not in BOUNDARIES:
            raise ValueError(f'boundary must be one of {BOUNDARIES}, got {boundary!r}')
        self.grid, self.boundary = grid, boundary
        n = grid.shape
        if boundary == 'periodic':
            self.ext = tuple(n)
        elif boundary == 'free':
            self.ext = tuple(2 * m for m in n)
        else:
            self.ext = tuple(2 * (m - 1) for m in n)
        h = grid.h
        kx = 2 * math.pi * torch.fft.fftfreq(self.ext[0], d=h, device=device, dtype=dtype)
        ky = 2 * math.pi * torch.fft.fftfreq(self.ext[1], d=h, device=device, dtype=dtype)
        kz = 2 * math.pi * torch.fft.rfftfreq(self.ext[2], d=h, device=device, dtype=dtype)
        ks = []
        for k, m in zip((kx, ky, kz), self.ext):
            k = k.clone()
            if m % 2 == 0:                       # drop Nyquist for odd derivatives
                k[torch.isclose(k.abs(), torch.tensor(math.pi / h, dtype=dtype, device=device))] = 0
            ks.append(k)
        KX, KY, KZ = torch.meshgrid(*ks, indexing='ij')
        self.K = torch.stack([KX, KY, KZ], dim=-1)                    # [Mx, My, Mz/2+1, 3]
        K2 = (self.K ** 2).sum(-1)
        self.inv_K2 = torch.where(K2 > 0, 1.0 / torch.where(K2 > 0, K2, torch.ones_like(K2)),
                                  torch.zeros_like(K2))
        self.last_projection_residual = None

    # ---- extension to the solve grid and back -------------------------------------------
    def _extend(self, f: torch.Tensor, kind: str) -> torch.Tensor:
        """f [Nx,Ny,Nz,3]. kind 'omega' (axis-a component even, others odd) or 'velocity'
        (axis-a component odd, others even); only used for free-slip."""
        if self.boundary == 'periodic':
            return f
        if self.boundary == 'free':
            pad = [0, 0]
            for m in reversed(self.grid.shape):
                pad += [0, m]
            return torch.nn.functional.pad(f, pad)
        comps = []
        for c in range(3):
            g = f[..., c]
            for a in range(3):
                even = (c == a) if kind == 'omega' else (c != a)
                n = g.shape[a]
                inner = g.narrow(a, 1, n - 2).flip(a)
                if even:
                    g = torch.cat([g, inner], dim=a)
                else:
                    mask = torch.ones(n, device=g.device, dtype=g.dtype)
                    mask[0] = mask[-1] = 0
                    shape = [1, 1, 1]
                    shape[a] = n
                    g = torch.cat([g * mask.view(shape), -inner], dim=a)
            comps.append(g)
        return torch.stack(comps, dim=-1)

    def _crop(self, f: torch.Tensor) -> torch.Tensor:
        nx, ny, nz = self.grid.shape
        return f[:nx, :ny, :nz]

    def _fft(self, f):
        return torch.fft.rfftn(f, dim=(0, 1, 2))

    def _ifft(self, f):
        return torch.fft.irfftn(f, s=self.ext, dim=(0, 1, 2))

    # ---- the solve -----------------------------------------------------------------------
    def velocity(self, omega: torch.Tensor, project: bool = True, with_grad: bool = True):
        """omega [Nx,Ny,Nz,3] -> (v [Nx,Ny,Nz,3], grad [Nx,Ny,Nz,3,3] or None)."""
        w = self._fft(self._extend(omega, 'omega'))
        K = self.K.to(w.real.dtype)
        if project:
            k_dot_w = (K * w).sum(-1, keepdim=True)
            correction = K * k_dot_w * self.inv_K2[..., None]
            with torch.no_grad():
                num = (correction.abs() ** 2).sum()
                den = (w.abs() ** 2).sum().clamp_min(1e-30)
                self.last_projection_residual = float(torch.sqrt(num / den))
            w = w - correction
        psi = w * self.inv_K2[..., None]
        ik = 1j * K
        v_hat = torch.linalg.cross(ik, psi, dim=-1)
        v = self._crop(self._ifft(v_hat))
        grad = None
        if with_grad:
            g_hat = v_hat[..., :, None] * ik[..., None, :]           # d v_i / d x_j
            g_hat = g_hat.reshape(*g_hat.shape[:3], 9)
            grad = self._crop(self._ifft(g_hat)).reshape(*self.grid.shape, 3, 3)
        return v, grad

    # ---- spectral operators on the solve grid (tests and diagnostics) --------------------
    def divergence(self, v: torch.Tensor) -> torch.Tensor:
        """Spectral divergence of a velocity field (extended with velocity parity)."""
        v_hat = self._fft(self._extend(v, 'velocity'))
        return self._crop(self._ifft((1j * self.K * v_hat).sum(-1)))

    def curl(self, v: torch.Tensor) -> torch.Tensor:
        v_hat = self._fft(self._extend(v, 'velocity'))
        return self._crop(self._ifft(torch.linalg.cross(1j * self.K, v_hat, dim=-1)))


def kinetic_energy(v: torch.Tensor, grid: Grid) -> torch.Tensor:
    return 0.5 * (v ** 2).sum() * grid.cell_volume
