"""Vorticity-transport (momentum) prior used as a soft loss on the velocity field.

One step from frame t-1 to frame t on the training grid (unit grid spacing, time step dt):

    w_adv  = advect(w_{t-1}, v_{t-1}, dt)                     semi-Lagrangian, trilinear
    w_pred = w_adv + dt * stretch                              modes "orig", "orig_fixed"
    w_pred = w_adv + dt * (stretch + nu * lap(w_adv) + beta * grad(rho_{t-1}) x y_up)
                                                               mode "boussinesq"

    stretch = (grad v)^T w_adv   in "orig"  (as written in the original code; transposed)
    stretch = (w_adv . grad) v   otherwise  (the correct vortex-stretching term)

The loss is L1(w_pred, w_t). "orig" performs exactly the operations of the original
inline code, so it reproduces the paper baseline. See tests/test_momentum.py and
ref/plan1_stage1_corrected_soft_prior.md.

Units: beta carries over unchanged from the GT fit (analysis/stage1_gt_fit.py) when rho
is in GT density units; nu_train = nu_gt / scale.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("orig", "orig_fixed", "boussinesq")
_STRETCH_EINSUM = {
    "orig": "...i,...ij->...j",       # sum_i w_i d_j v_i  (transposed, original code)
    "correct": "...j,...ij->...i",    # sum_j w_j d_j v_i  = (w . grad) v
}


# ----------------------------------------------------------------------------
# Helpers moved verbatim from velocity_training/train.py
# ----------------------------------------------------------------------------

def trilinear_interpolation_torch(field, x, y, z, Nx, Ny, Nz):
	"""
	PyTorchinterpolation
	
	Args:
		field: 3D [Nx, Ny, Nz] (torch.Tensor)
		x, y, z: interpolationcoordinate (torch.Tensor)
		Nx, Ny, Nz: field size
	
	Returns:
		interpolation (torch.Tensor)
	"""
	x = torch.clamp(x, 0, Nx - 1)
	y = torch.clamp(y, 0, Ny - 1)
	z = torch.clamp(z, 0, Nz - 1)
	
	x0 = torch.floor(x).long()
	y0 = torch.floor(y).long()
	z0 = torch.floor(z).long()
	x1 = torch.clamp(x0 + 1, 0, Nx - 1)
	y1 = torch.clamp(y0 + 1, 0, Ny - 1)
	z1 = torch.clamp(z0 + 1, 0, Nz - 1)
	
	dx = x - x0.float()
	dy = y - y0.float()
	dz = z - z0.float()
	
	c000 = field[x0, y0, z0]
	c001 = field[x0, y0, z1]
	c010 = field[x0, y1, z0]
	c011 = field[x0, y1, z1]
	c100 = field[x1, y0, z0]
	c101 = field[x1, y0, z1]
	c110 = field[x1, y1, z0]
	c111 = field[x1, y1, z1]
	
	c00 = c000 * (1 - dx) + c100 * dx
	c01 = c001 * (1 - dx) + c101 * dx
	c10 = c010 * (1 - dx) + c110 * dx
	c11 = c011 * (1 - dx) + c111 * dx
	
	c0 = c00 * (1 - dy) + c10 * dy
	c1 = c01 * (1 - dy) + c11 * dy
	
	c = c0 * (1 - dz) + c1 * dz
	
	return c


def advect_vorticity_field_torch(initial_vorticity, velocity_field, dt, inflow_height_ratio=0.25):
	"""
	usevelocity fieldvorticity（PyTorch，）

	Args:
		initial_vorticity: vorticity [Nx, Ny, Nz, 3] (torch.Tensor)
		velocity_field: velocity field [Nx, Ny, Nz, 3] (torch.Tensor)
		dt: time steps (float)
		inflow_height_ratio: inflow-height ratio（y < inflow_height_ratio * Ny）

	Returns:
		advected_vorticity: vorticity [Nx, Ny, Nz, 3] (torch.Tensor)
	"""
	Nx, Ny, Nz, _ = initial_vorticity.shape
	device = initial_vorticity.device
	dtype = initial_vorticity.dtype

	x = torch.linspace(0, Nx-1, Nx, device=device, dtype=dtype)
	y = torch.linspace(0, Ny-1, Ny, device=device, dtype=dtype)
	z = torch.linspace(0, Nz-1, Nz, device=device, dtype=dtype)
	X, Y, Z = torch.meshgrid(x, y, z, indexing='ij')

	inflow_mask = Y < (inflow_height_ratio * Ny)

	advected_vorticity = initial_vorticity.clone()

	non_inflow_mask = ~inflow_mask

	if torch.any(non_inflow_mask):
		vx = velocity_field[:, :, :, 0]
		vy = velocity_field[:, :, :, 1]
		vz = velocity_field[:, :, :, 2]

		x_back = X - vx * dt
		y_back = Y - vy * dt
		z_back = Z - vz * dt

		x_norm = x_back / (Nx - 1)
		y_norm = y_back / (Ny - 1)
		z_norm = z_back / (Nz - 1)

		valid_mask = (x_norm >= 0) & (x_norm <= 1) & (y_norm >= 0) & (y_norm <= 1) & (z_norm >= 0) & (z_norm <= 1)

		advection_mask = non_inflow_mask & valid_mask

		if torch.any(advection_mask):
			i_back = x_norm * (Nx - 1)
			j_back = y_norm * (Ny - 1)
			k_back = z_norm * (Nz - 1)

			for c in range(3):
				advected_comp = trilinear_interpolation_torch(
					initial_vorticity[:, :, :, c],
					i_back[advection_mask],
					j_back[advection_mask],
					k_back[advection_mask],
					Nx, Ny, Nz
				)
				advected_vorticity[:, :, :, c][advection_mask] = advected_comp

	return advected_vorticity


def compute_velocity_gradient_torch(velocity_field: torch.Tensor) -> torch.Tensor:
	"""
	 ∇u（unit grid spacing），outputshape [Nx, Ny, Nz, 3, 3]
	Args:
		velocity_field: [Nx, Ny, Nz, 3]
	Returns:
		grad_v: [Nx, Ny, Nz, 3, 3]，framevelocity component(u,v,w)，framecoordinate(x,y,z)
	"""
	assert velocity_field.dim() == 4 and velocity_field.shape[-1] == 3, "velocity_field must be [Nx,Ny,Nz,3]"
	vx = velocity_field[:, :, :, 0]
	vy = velocity_field[:, :, :, 1]
	vz = velocity_field[:, :, :, 2]
	dx_vx = torch.gradient(vx, dim=0)[0]
	dx_vy = torch.gradient(vy, dim=0)[0]
	dx_vz = torch.gradient(vz, dim=0)[0]
	dy_vx = torch.gradient(vx, dim=1)[0]
	dy_vy = torch.gradient(vy, dim=1)[0]
	dy_vz = torch.gradient(vz, dim=1)[0]
	dz_vx = torch.gradient(vx, dim=2)[0]
	dz_vy = torch.gradient(vy, dim=2)[0]
	dz_vz = torch.gradient(vz, dim=2)[0]
	grad_v = torch.stack([
		torch.stack([dx_vx, dy_vx, dz_vx], dim=-1),
		torch.stack([dx_vy, dy_vy, dz_vy], dim=-1),
		torch.stack([dx_vz, dy_vz, dz_vz], dim=-1)
	], dim=-2)
	return grad_v


# ----------------------------------------------------------------------------
# New terms
# ----------------------------------------------------------------------------

def laplacian_torch(field: torch.Tensor) -> torch.Tensor:
	"""7-point Laplacian of [Nx, Ny, Nz, C] with unit grid spacing; zero on the outer layer."""
	out = torch.zeros_like(field)
	c = field[1:-1, 1:-1, 1:-1]
	out[1:-1, 1:-1, 1:-1] = (field[2:, 1:-1, 1:-1] + field[:-2, 1:-1, 1:-1]
							 + field[1:-1, 2:, 1:-1] + field[1:-1, :-2, 1:-1]
							 + field[1:-1, 1:-1, 2:] + field[1:-1, 1:-1, :-2] - 6.0 * c)
	return out


def buoyancy_source_torch(rho: torch.Tensor, up_axis: int = 1) -> torch.Tensor:
	"""curl(rho * e_up) = grad(rho) x e_up, central differences, unit spacing. [Nx,Ny,Nz] -> [...,3].

	e_up is the direction smoke rises (+y in the ScalarSyn simulation grid), so a positive
	beta means buoyancy pushes density up.
	"""
	grad_rho = torch.stack([torch.gradient(rho, dim=d)[0] for d in range(3)], dim=-1)
	up = torch.zeros(3, device=rho.device, dtype=rho.dtype)
	up[up_axis] = 1.0
	return torch.linalg.cross(grad_rho, up.expand_as(grad_rho))


class MomentumPrior(nn.Module):
	"""Global (per scene) buoyancy and viscosity coefficients, with their own optimizer.

	beta is a plain parameter because its sign matters; nu = softplus(raw_nu) >= 0.
	beta is stored divided by BETA_SCALE so that one Adam learning rate (steps ~lr in
	parameter space) moves beta in sensible increments: beta itself is ~1e-2.
	"""

	BETA_SCALE = 1e-2
	NU_SCALE = 1e-2

	def __init__(self, mode="orig", beta_init=0.0, nu_init=0.0, fit_beta=True, fit_nu=False, lr=1e-2,
				 up_axis=1, device="cuda"):
		super().__init__()
		if mode not in MODES:
			raise ValueError(f"momentum_mode must be one of {MODES}, got {mode!r}")
		self.mode = mode
		self.up_axis = up_axis
		self.raw_beta = nn.Parameter(torch.tensor(beta_init / self.BETA_SCALE, device=device),
									 requires_grad=fit_beta)
		nu0 = max(float(nu_init), 1e-6) / self.NU_SCALE
		raw_nu0 = nu0 + math.log(-math.expm1(-nu0))       # inverse softplus
		self.raw_nu = nn.Parameter(torch.tensor(raw_nu0, device=device), requires_grad=fit_nu)
		self.use_nu = fit_nu or nu_init > 0
		trainable = [p for p in (self.raw_beta, self.raw_nu) if p.requires_grad]
		self.optimizer = (torch.optim.Adam(trainable, lr=lr)
						  if mode == "boussinesq" and trainable else None)

	@property
	def uses_density(self) -> bool:
		return self.mode == "boussinesq"

	@property
	def beta(self) -> torch.Tensor:
		return self.raw_beta * self.BETA_SCALE

	@property
	def nu(self) -> torch.Tensor:
		if not self.use_nu:
			return torch.zeros((), device=self.raw_nu.device)
		return F.softplus(self.raw_nu) * self.NU_SCALE

	def zero_grad_prior(self):
		if self.optimizer is not None:
			self.optimizer.zero_grad()

	def step_prior(self):
		if self.optimizer is not None:
			self.optimizer.step()

	def summary(self) -> dict:
		if self.mode != "boussinesq":
			return {"mode": self.mode}
		return {"mode": self.mode, "beta": float(self.beta.detach()), "nu": float(self.nu.detach()),
				"fit_beta": self.raw_beta.requires_grad, "fit_nu": self.raw_nu.requires_grad}

	def save(self, path, window=None):
		"""Append the current coefficients to a JSON history file (one entry per window)."""
		import json
		import os
		history = []
		if os.path.exists(path):
			with open(path) as f:
				history = json.load(f)
		entry = self.summary()
		if window is not None:
			entry["window"] = list(window)
		history.append(entry)
		with open(path, "w") as f:
			json.dump(history, f, indent=2)


def vorticity_step(omega_prev: torch.Tensor, v_prev: torch.Tensor, dt: float, prior: MomentumPrior,
				   rho_prev: torch.Tensor = None) -> torch.Tensor:
	"""Predict vorticity at the next frame. All fields are [Nx, Ny, Nz, ...] on the training grid."""
	ns_vorticity = advect_vorticity_field_torch(omega_prev, v_prev, dt, inflow_height_ratio=0.0)
	grad_u = compute_velocity_gradient_torch(v_prev)
	if prior.mode == "orig":
		# Exactly the original inline code (kept for the paper-faithful baseline).
		omega_dot_grad = torch.einsum(_STRETCH_EINSUM["orig"], ns_vorticity, grad_u)
		return ns_vorticity + omega_dot_grad * dt
	stretch = torch.einsum(_STRETCH_EINSUM["correct"], ns_vorticity, grad_u)
	if prior.mode == "orig_fixed":
		return ns_vorticity + stretch * dt
	source = stretch
	if prior.use_nu:
		source = source + prior.nu * laplacian_torch(ns_vorticity)
	if rho_prev is None:
		raise ValueError("boussinesq mode needs the density at the previous frame")
	source = source + prior.beta * buoyancy_source_torch(rho_prev, prior.up_axis)
	return ns_vorticity + source * dt


def momentum_loss(omega_prev, v_prev, omega_next, dt, prior: MomentumPrior, rho_prev=None) -> torch.Tensor:
	"""L1 between the one-step vorticity prediction and the model's vorticity at the next frame."""
	return F.l1_loss(vorticity_step(omega_prev, v_prev, dt, prior, rho_prev), omega_next)
