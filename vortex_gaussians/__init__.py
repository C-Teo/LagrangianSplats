"""Stage 2 (Plan 2): vortex Gaussians. Each Gaussian carries a circulation vector; velocity
comes from the splatted vorticity through a spectral Poisson solve, so it is divergence-free
with no free velocity parameters.

  splat.py     grid, differentiable Gaussian splatting, trilinear sampling
  poisson.py   -lap(psi) = omega, v = curl(psi): periodic, free (padded) or free-slip walls
  dynamics.py  VortexState and the stretching / baroclinic terms
  model.py     VortexFlow: beta, nu, kappa, optional correction field, the step
"""

from .dynamics import VortexState, baroclinic, stretching
from .model import VortexFlow
from .poisson import BOUNDARIES, SpectralPoisson, kinetic_energy
from .splat import Grid, gaussian_blur, sample_trilinear, scatter_trilinear, splat_gaussians

__all__ = ['VortexState', 'VortexFlow', 'SpectralPoisson', 'Grid', 'BOUNDARIES', 'baroclinic', 'stretching',
           'kinetic_energy', 'gaussian_blur', 'sample_trilinear', 'scatter_trilinear', 'splat_gaussians']
