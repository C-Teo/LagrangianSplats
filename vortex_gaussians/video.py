"""Connect a vortex step to a position-dependent observation loss."""
from copy import copy

import torch
import torch.nn.functional as F

from utils.splat_grid import gaussian_mass
from .dynamics import VortexState


@torch.no_grad()
def state_from_gaussians(gaussians, transform, lengths, *, vortex_sigma, density_sigma,
                         rho_scale, circulation=None, grid_origin=0):
    """Create a fixed initial state in solver units from renderer Gaussians.

    lengths and grid_origin are in solver units. Use the same values when
    converting the updated centers back to world coordinates.
    """
    xyz = gaussians.get_xyz
    lengths = torch.as_tensor(lengths, device=xyz.device, dtype=xyz.dtype)
    origin = torch.as_tensor(grid_origin, device=xyz.device, dtype=xyz.dtype)
    centers = transform.world2smoke(xyz) * lengths - origin
    gamma = torch.zeros_like(centers) if circulation is None else circulation.detach().to(centers)
    if gamma.shape != centers.shape:
        raise ValueError('Circulation must have one 3D vector per Gaussian')
    mass = gaussian_mass(gaussians.get_opacity, gaussians.get_scaling) * rho_scale
    return VortexState(centers, gamma, centers.new_full((len(centers),), vortex_sigma ** 2),
                       mass=mass, s2_rho=centers.new_full((len(centers),), density_sigma ** 2))


def world_positions(centers, transform, lengths, grid_origin=0):
    """Convert solver positions to renderer world coordinates, keeping gradients."""
    lengths = torch.as_tensor(lengths, device=centers.device, dtype=centers.dtype)
    origin = torch.as_tensor(grid_origin, device=centers.device, dtype=centers.dtype)
    return transform.smoke2world((centers + origin) / lengths)


def backward_position_loss(centers, observation_loss):
    """Differentiate the observation separately, then apply its gradient to the rollout."""
    observed_centers = centers.detach().requires_grad_(True)
    loss = observation_loss(observed_centers)
    (center_gradient,) = torch.autograd.grad(loss, observed_centers)
    centers.backward(center_gradient)
    return loss.detach()


def render_camera_positions(centers, gaussians, camera, pipe, background, transform,
                            lengths, grid_origin=0):
    """Render one frame using the supplied solver centers and fixed appearance."""
    if not centers.is_cuda:
        raise RuntimeError('The repository camera renderer requires CUDA')
    from gaussian_renderer import render
    from velocity_training.wrappers import GaussianOverrideWrapper

    if len(centers) != len(gaussians.get_xyz):
        raise ValueError('The vortex state and renderer must use the same Gaussian ordering and count')
    pipe = copy(pipe)
    # The coarse renderer expects raw scale and rotation for its CUDA path.
    pipe.compute_cov3D_python = False
    xyz = world_positions(centers, transform, lengths, grid_origin)
    moved = GaussianOverrideWrapper(gaussians, xyz)
    return render(camera, moved, pipe, background, stage='coarse')['render']


def backward_camera_step(flow, initial, dt, gaussians, camera, pipe, background, transform,
                         lengths, *, target_rgb=None, grid_origin=0):
    """Backpropagate one observed RGB frame through one vortex step.

    The caller supplies CUDA renderer objects, clears previous gradients and
    steps the optimizer. Appearance stays fixed during this update.
    """
    if target_rgb is None:
        target_rgb = camera.original_image[:3]

    def image_loss(centers):
        predicted = render_camera_positions(centers, gaussians, camera, pipe, background,
                                            transform, lengths, grid_origin)
        target = target_rgb.detach().to(predicted)
        if target.shape != predicted.shape:
            raise ValueError(f'Expected target RGB shape {tuple(predicted.shape)}, got {tuple(target.shape)}')
        return F.l1_loss(predicted, target)

    updated, diagnostics = flow.step(initial, dt)
    loss = backward_position_loss(updated.x, image_loss)
    return loss, diagnostics
