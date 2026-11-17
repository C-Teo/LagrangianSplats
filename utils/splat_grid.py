"""Splat Gaussian primitives onto the training grid to get a density field.

Used by the Boussinesq momentum prior, which needs rho on the same grid as the velocity.
Each Gaussian deposits opacity x projected area at its centre by trilinear scatter, then
the field is blurred with a Gaussian of `blur_sigma` cells (Plan 1, section 2.3).
Depositing each Gaussian with its own footprint was tried and matched GT density no better.
"""

import math

import torch
import torch.nn.functional as F


def gaussian_blur3d(field: torch.Tensor, sigma: float) -> torch.Tensor:
	"""Separable Gaussian blur of [Nx, Ny, Nz] with replicate padding."""
	if sigma <= 0:
		return field
	r = max(1, int(math.ceil(3 * sigma)))
	x = torch.arange(-r, r + 1, device=field.device, dtype=field.dtype)
	k = torch.exp(-0.5 * (x / sigma) ** 2)
	k = k / k.sum()
	out = field[None, None]
	for axis in range(3):
		shape = [1, 1, 1, 1, 1]
		shape[2 + axis] = -1
		pad = [0] * 6
		pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = r
		out = F.conv3d(F.pad(out, pad, mode="replicate"), k.view(shape))
	return out[0, 0]


@torch.no_grad()
def splat_density(xyz_sim: torch.Tensor, weights: torch.Tensor, grid_shape, lengths,
				  blur_sigma: float = 1.0) -> torch.Tensor:
	"""Trilinear scatter of per-Gaussian weights onto the grid, divided by cell volume.

	Args:
		xyz_sim: [N, 3] centres in simulation coordinates, domain [0, lengths].
		weights: [N] mass carried by each Gaussian (e.g. opacity x volume).
		grid_shape: (Nx, Ny, Nz) of the training grid; grid nodes at linspace(0, L, n).
		lengths: (Lx, Ly, Lz) domain size in simulation units.
		blur_sigma: Gaussian blur after scattering, in cells (0 disables).

	Returns:
		density [Nx, Ny, Nz] (detached; it is a conditioning input, not a learned target).
		Points outside the domain are dropped.
	"""
	device = xyz_sim.device
	dims = torch.tensor(grid_shape, device=device)
	L = torch.as_tensor(lengths, device=device, dtype=xyz_sim.dtype)
	idx = xyz_sim.detach() / L * (dims - 1).to(xyz_sim.dtype)
	w = weights.detach().reshape(-1).to(xyz_sim.dtype)
	inside = ((idx >= 0) & (idx <= (dims - 1).to(idx.dtype))).all(-1)
	idx, w = idx[inside], w[inside]

	base = torch.floor(idx).long()
	base = torch.minimum(base, dims - 2)          # keep base+1 inside on the upper face
	frac = idx - base.to(idx.dtype)
	nx, ny, nz = grid_shape
	flat = torch.zeros(nx * ny * nz, device=device, dtype=xyz_sim.dtype)
	for dx in (0, 1):
		wx = frac[:, 0] if dx else 1 - frac[:, 0]
		for dy in (0, 1):
			wy = frac[:, 1] if dy else 1 - frac[:, 1]
			for dz in (0, 1):
				wz = frac[:, 2] if dz else 1 - frac[:, 2]
				lin = ((base[:, 0] + dx) * ny + (base[:, 1] + dy)) * nz + (base[:, 2] + dz)
				flat.index_add_(0, lin, w * wx * wy * wz)
	cell_volume = float(torch.prod(L / (dims - 1).to(L.dtype)))
	density = flat.view(nx, ny, nz) / cell_volume
	return gaussian_blur3d(density, blur_sigma)


def gaussian_mass(opacity: torch.Tensor, scaling: torch.Tensor) -> torch.Tensor:
	"""Mass carried by each Gaussian: opacity x projected area (geometric-mean scale squared).

	A Gaussian's opacity is what it absorbs per unit of screen area, so opacity x area tracks
	the amount of smoke it represents. On ScalarSyn this correlated with GT density better
	than opacity alone or opacity x volume (analysis/calibrate_rho_scale.py). Constant unit
	factors are absorbed by the configurable `rho_scale`.
	"""
	return opacity.reshape(-1) * scaling.prod(dim=-1) ** (2.0 / 3.0)
