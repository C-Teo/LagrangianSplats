"""Stage 2 training loop, smallest version (Plan 2, section 2.1): fit beta from video.

One window of `frames` steps starting at frame `start`:
  - the baseline's Gaussians at `start` enter with zero circulation (the plume starts from rest);
  - the baseline's inflow groups enter with zero circulation right after the step that reaches
    their birth frame, so the rendered smoke keeps up with the source;
  - the vortex flow advances one frame per step (optionally in substeps), and after each step
    every training camera of that frame is rendered from the moved centres;
  - the image L1, summed over cameras and frames, is backpropagated through the whole rollout
    into beta only. Appearance (colour, opacity, scale, rotation) stays at the baseline's values.

Gradient path: each frame's image loss is differentiated with respect to the particle centres
on its own, so render graphs are freed at once. The rollout is then backpropagated a single
time with those centre gradients (a vector-Jacobian product). With `checkpoint=True` every
step is recomputed during backward instead of being stored, which bounds memory.

The renderer is injected (`render(camera, gaussians) -> [3, H, W]`), so everything except
`main()` runs on CPU with a stand-in renderer (tests/test_train_vortex.py). `main()` connects
the CUDA rasterizer, ScalarSyn cameras and a baseline run.

    uv run --no-sync python -m vortex_gaussians.train_vortex \\
        --baseline log/stage1/orig_lam0.1/seed0_... --start 0 --frames 10 --epochs 20 --fd-check
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from types import SimpleNamespace
from typing import Callable

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .dynamics import VortexState
from .video import state_from_gaussians, world_positions

STATE_FIELDS = tuple(f.name for f in fields(VortexState))


# ---- appearance -------------------------------------------------------------------------------

@dataclass
class Appearance:
    """Raw (pre-activation) appearance of every particle the window will hold, in state order:
    the initial Gaussians first, then each inflow group in birth order."""
    features_dc: torch.Tensor     # [N, 1, 3]
    features_rest: torch.Tensor   # [N, K, 3]
    opacity: torch.Tensor         # [N, 1]   (logit)
    scaling: torch.Tensor         # [N, 3]   (log)
    rotation: torch.Tensor        # [N, 4]   (unnormalised quaternion)
    sh_degree: int = 0

    @property
    def n(self) -> int:
        return self.opacity.shape[0]

    def cat(self, other: 'Appearance') -> 'Appearance':
        if self.sh_degree != other.sh_degree:
            raise ValueError('Appearance groups must share the SH degree')
        return Appearance(*(torch.cat([getattr(self, k), getattr(other, k)])
                            for k in ('features_dc', 'features_rest', 'opacity', 'scaling', 'rotation')),
                          sh_degree=self.sh_degree)

    def head(self, n: int) -> 'Appearance':
        """The first n particles."""
        return Appearance(*(getattr(self, k)[:n] for k in ('features_dc', 'features_rest', 'opacity',
                                                             'scaling', 'rotation')), sh_degree=self.sh_degree)

    def view(self, xyz: torch.Tensor) -> 'RenderGaussians':
        """The first len(xyz) particles at world positions xyz, in the renderer's interface."""
        if len(xyz) > self.n:
            raise ValueError(f'{len(xyz)} positions for {self.n} particles with appearance')
        return RenderGaussians(xyz, self, len(xyz))


def appearance_at(appearance, frame) -> Appearance:
    """The Appearance to render at `frame`: appearance.at(frame) for a time-varying one
    (vortex_gaussians/appearance_drift.py), else the appearance itself."""
    return appearance.at(frame) if hasattr(appearance, 'at') else appearance


def trainable_appearance(appearance) -> list:
    """The trainable parameters of a time-varying appearance (none for a fixed one)."""
    return list(appearance.trainable()) if hasattr(appearance, 'trainable') else []


class RenderGaussians:
    """What gaussian_renderer.render reads from a GaussianModel on its coarse path."""
    scaling_activation = staticmethod(torch.exp)
    opacity_activation = staticmethod(torch.sigmoid)
    rotation_activation = staticmethod(F.normalize)

    def __init__(self, xyz, appearance: Appearance, n: int):
        self.get_xyz = xyz
        self._features_dc = appearance.features_dc[:n]
        self._features_rest = appearance.features_rest[:n]
        self._opacity = appearance.opacity[:n]
        self._scaling = appearance.scaling[:n]
        self._rotation = appearance.rotation[:n]
        self.active_sh_degree = appearance.sh_degree
        self._deformation_table = torch.empty(0)

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)


def particles_from_raw(xyz_world, raw, transform, lengths, *, vortex_sigma, density_sigma, rho_scale,
                       grid_origin=0):
    """Zero-circulation vortex state for Gaussians given by world positions and raw appearance."""
    gaussians = SimpleNamespace(get_xyz=xyz_world, get_opacity=torch.sigmoid(raw.opacity),
                                get_scaling=torch.exp(raw.scaling))
    return state_from_gaussians(gaussians, transform, lengths, vortex_sigma=vortex_sigma,
                                density_sigma=density_sigma, rho_scale=rho_scale, grid_origin=grid_origin)


# ---- window -----------------------------------------------------------------------------------

@dataclass
class Window:
    start: int                          # anchor frame (state at this frame is `initial`)
    frames: int                         # number of frame steps; observed frames start+1..start+frames
    initial: VortexState
    inflow: dict[int, VortexState]      # birth frame -> zero-circulation group
    appearance: Appearance

    def __post_init__(self):
        if self.frames < 1:
            raise ValueError('A window needs at least one frame step')
        births = sorted(self.inflow)
        if births and not all(self.start < b <= self.start + self.frames for b in births):
            raise ValueError(f'Inflow births {births} must lie in ({self.start}, {self.start + self.frames}]')
        total = self.initial.n + sum(g.n for g in self.inflow.values())
        if total != self.appearance.n:
            raise ValueError(f'Appearance has {self.appearance.n} particles, states have {total}')
        for g in self.inflow.values():
            if g.gamma.abs().max() > 0:
                raise ValueError('Inflow groups must enter with zero circulation')

    @property
    def observed_frames(self):
        return range(self.start + 1, self.start + self.frames + 1)

    def truncate(self, frames: int) -> 'Window':
        """The first `frames` steps of this window: later inflow groups and their appearance dropped."""
        if not 1 <= frames <= self.frames:
            raise ValueError(f'Cannot truncate a {self.frames}-step window to {frames} steps')
        inflow = {b: g for b, g in self.inflow.items() if b <= self.start + frames}
        n = self.initial.n + sum(g.n for g in inflow.values())
        return Window(self.start, frames, self.initial, inflow, self.appearance.head(n))


def advance(flow, state: VortexState, dt: float, *, checkpoint: bool = False, integrator: str = 'midpoint',
            rho: torch.Tensor | None = None):
    """flow.step, optionally recomputed in backward instead of storing its activations.

    rho: optional conditioning density grid held fixed over the step (no gradient)."""
    if not checkpoint:
        return flow.step(state, dt, rho=rho, integrator=integrator)
    present = [k for k in STATE_FIELDS if getattr(state, k) is not None]

    def run(*tensors):
        s = VortexState(**({k: None for k in STATE_FIELDS} | dict(zip(present, tensors))))
        new, info = flow.step(s, dt, rho=rho, integrator=integrator)
        return tuple(getattr(new, k) for k in present), info

    out, info = torch_checkpoint(run, *(getattr(state, k) for k in present), use_reentrant=False)
    return VortexState(**({k: None for k in STATE_FIELDS} | dict(zip(present, out)))), info


Observe = Callable[[int, torch.Tensor, bool], tuple[float, torch.Tensor | None]]


def agreement_mask(per_camera: torch.Tensor, agreement: float) -> torch.Tensor:
    """Which entries the cameras agree on: |sum over cameras of sign(g)| / cameras >= agreement.

    per_camera: [cameras, ...] gradients. A zero gradient (a camera indifferent to the entry)
    counts as not agreeing, so agreement 1 keeps an entry only if every camera pushes it the
    same way; agreement 0 keeps everything."""
    votes = torch.sign(per_camera).sum(0).abs() / per_camera.shape[0]
    return votes >= agreement - 1e-12


def image_observer(cameras: dict[int, list], appearance: Appearance, render, to_world,
                   agreement: float | None = None) -> Observe:
    """observe(frame, centres, need_grad) -> (summed L1 over the frame's cameras, d loss / d centres).

    render(camera, gaussians) returns [3, H, W]; camera.original_image holds the target RGB.
    to_world maps solver centres to renderer world coordinates (differentiably).

    appearance may be time-varying (an AppearanceDrift, rendered with at(frame)); with
    need_grad its trainable parameters get the frame's image-loss gradient added to .grad.

    agreement (in [0, 1]): view-consistent drift. Each frame's drift gradient is then the sum
    over cameras only where at least this fraction of the cameras agree on its sign
    (agreement_mask), and zero elsewhere, so the drift cannot fit what one view wants and the
    others do not. Only the appearance's trainable parameters are masked; the gradient on the
    centres is unchanged. observe.agreement_stats counts the entries with a nonzero summed
    gradient ('total') and those kept ('kept'); fit_window reads and resets it every epoch."""
    if agreement is not None and not (math.isfinite(agreement) and 0 <= agreement <= 1):
        raise ValueError('agreement must be in [0, 1]')

    def observe(frame, centres, need_grad):
        cams = cameras.get(frame) or []
        if not cams:
            raise ValueError(f'No cameras for frame {frame}')
        extra = trainable_appearance(appearance) if need_grad else []
        per_camera = [[] for _ in extra]
        total, grad = 0.0, None
        for cam in cams:
            c = centres.detach().requires_grad_(need_grad)
            with torch.set_grad_enabled(need_grad):
                image = render(cam, appearance_at(appearance, frame).view(to_world(c)))
                target = cam.original_image[:3].to(image)
                if target.shape != image.shape:
                    raise ValueError(f'Target {tuple(target.shape)} vs render {tuple(image.shape)}')
                loss = F.l1_loss(image, target)
            if need_grad:
                g, *rest = torch.autograd.grad(loss, [c, *extra], allow_unused=True)
                grad = g if grad is None else grad + g
                for p, q, store in zip(extra, rest, per_camera):
                    if agreement is not None:
                        store.append(torch.zeros_like(p) if q is None else q.detach())
                    elif q is not None:
                        p.grad = q.detach() if p.grad is None else p.grad + q.detach()
            total += float(loss.detach())
        if agreement is not None:
            for p, store in zip(extra, per_camera):
                stacked = torch.stack(store)
                summed = stacked.sum(0)
                keep = agreement_mask(stacked, agreement)
                active = summed != 0
                observe.agreement_stats['total'] += int(active.sum())
                observe.agreement_stats['kept'] += int((keep & active).sum())
                q = torch.where(keep, summed, torch.zeros_like(summed))
                p.grad = q if p.grad is None else p.grad + q
        return total, grad

    if agreement is not None:
        observe.agreement_stats = {'kept': 0, 'total': 0}
    return observe


def window_loss(flow, window: Window, dt: float, observe: Observe, *, backward: bool = True,
                substeps: int = 1, checkpoint: bool = False, integrator: str = 'midpoint',
                keep_states: bool = False, forcing: dict | None = None, max_cfl: float | None = None,
                max_substeps: int = 64):
    """Roll the window out, observe every frame and (optionally) backpropagate into flow.

    forcing: optional {frame: density grid} for frames start..start+frames. The torque then
    uses this density (linearly interpolated to each substep's midpoint time) instead of the
    particles' own splat, e.g. the GT density as an oracle.

    max_cfl: adaptive substepping. Each frame uses at least `substeps` equal substeps, and more
    when the grid speed at the start of the frame (one extra Poisson solve, no gradient) would
    give a CFL above max_cfl per substep; at most max_substeps (RuntimeError beyond). A flow
    that accelerates within the frame can still exceed max_cfl somewhat. The count is a
    discrete choice, so the loss is piecewise smooth in beta across count changes.

    Returns (total loss, per-frame records[, states per observed frame])."""
    if substeps < 1 or max_substeps < substeps:
        raise ValueError('Need 1 <= substeps <= max_substeps')
    if max_cfl is not None and not max_cfl > 0:
        raise ValueError('max_cfl must be positive')
    if forcing is not None:
        needed = [t for t in range(window.start, window.start + window.frames + 1) if t not in forcing]
        if needed:
            raise ValueError(f'Forcing density missing for frames {needed}')
    records, centres, grads, states = [], [], [], []
    state = window.initial
    count = substeps
    with torch.set_grad_enabled(backward):
        for frame in window.observed_frames:
            if max_cfl is not None:
                with torch.no_grad():
                    speed = float(flow.fields(state.detach())['v'].norm(dim=-1).max())
                need = math.ceil(speed * dt / (flow.grid.h * max_cfl) - 1e-9)
                if not math.isfinite(speed):
                    raise RuntimeError(f'Non-finite velocity before frame {frame}')
                if need > max_substeps:
                    raise RuntimeError(f'Frame {frame} needs {need} substeps (> {max_substeps}) '
                                       f'for CFL {max_cfl}')
                count = max(substeps, need)
            cfl = 0.0
            for k in range(count):
                rho = None
                if forcing is not None:
                    a = (k + 0.5) / count
                    rho = torch.lerp(forcing[frame - 1], forcing[frame], a)
                state, info = advance(flow, state, dt / count, checkpoint=checkpoint and backward,
                                      integrator=integrator, rho=rho)
                cfl = max(cfl, info['cfl_velocity'])
                if not math.isfinite(info['max_gamma']) or not torch.isfinite(state.x).all():
                    raise RuntimeError(f'Non-finite state while stepping to frame {frame}')
            if frame in window.inflow:
                state = state.append(flow.born(window.inflow[frame]))
            loss, g = observe(frame, state.x, backward)
            if not math.isfinite(loss):
                raise RuntimeError(f'Non-finite image loss at frame {frame}')
            records.append({'frame': frame, 'image_l1': loss, 'particles': state.n, 'max_cfl': cfl,
                            'substeps': count, 'max_gamma': info['max_gamma'], 'mean_speed': info['mean_speed']})
            if keep_states:
                states.append(state.detach())
            if backward:
                centres.append(state.x)
                grads.append(g)
        if backward:
            surrogate = sum((x * g).sum() for x, g in zip(centres, grads))
            if surrogate.requires_grad:
                surrogate.backward()
    total = sum(r['image_l1'] for r in records)
    return (total, records, states) if keep_states else (total, records)


def finite_difference_check(flow, window, dt, observe, *, eps=1e-3, **kwargs):
    """Compare the autograd gradient of raw beta with a central difference of the window loss."""
    flow.raw_beta.grad = None
    loss, _ = window_loss(flow, window, dt, observe, backward=True, **kwargs)
    autograd = float(flow.raw_beta.grad)
    flow.raw_beta.grad = None
    kwargs.pop('checkpoint', None)
    original = flow.raw_beta.detach().clone()
    with torch.no_grad():
        flow.raw_beta.copy_(original + eps)
        high, _ = window_loss(flow, window, dt, observe, backward=False, **kwargs)
        flow.raw_beta.copy_(original - eps)
        low, _ = window_loss(flow, window, dt, observe, backward=False, **kwargs)
        flow.raw_beta.copy_(original)
    fd = (high - low) / (2 * eps)
    scale = max(abs(autograd), abs(fd), 1e-30)
    return {'loss': loss, 'eps': eps, 'autograd': autograd, 'finite_difference': fd,
            'relative_error': abs(autograd - fd) / scale}


def scan_beta(flow, window, dt, observe, betas, *, log=None, **kwargs):
    """Window loss at each beta (forward only, no gradient). Restores beta afterwards.

    A beta whose rollout diverges (non-finite state, too many substeps) gets loss None and the
    error message instead of stopping the scan."""
    kwargs.pop('checkpoint', None)
    original = flow.raw_beta.detach().clone()
    rows = []
    try:
        with torch.no_grad():
            for beta in betas:
                flow.raw_beta.copy_(torch.as_tensor(beta / flow.BETA_SCALE))
                try:
                    loss, records = window_loss(flow, window, dt, observe, backward=False, **kwargs)
                except RuntimeError as exc:
                    rows.append({'beta': float(beta), 'loss': None, 'error': str(exc)})
                else:
                    rows.append({'beta': float(beta), 'loss': loss, 'per_frame': [r['image_l1'] for r in records],
                                 'max_cfl': max(r['max_cfl'] for r in records),
                                 'max_substeps': max(r['substeps'] for r in records)})
                if log:
                    r = rows[-1]
                    log(f"scan beta {r['beta']:.5f}: " + (f"loss {r['loss']:.6f}" if r['loss'] is not None
                                                           else f"diverged ({r['error']})"))
    finally:
        with torch.no_grad():
            flow.raw_beta.copy_(original)
    return rows


def fit_beta(flow, window, dt, observe, *, epochs: int, lr: float, log=None, **kwargs):
    """Adam on beta only. Returns (history, final record)."""
    return fit_window(flow, window, dt, observe, epochs=epochs, lr=lr, log=log, **kwargs)


def beta_prior_penalty(beta: torch.Tensor, prior, weight: float) -> torch.Tensor:
    """weight * ((beta - mean) / scale)^2 for prior = (mean, scale): a Gaussian prior on beta."""
    mean, scale = prior
    return weight * ((beta - mean) / scale) ** 2


def check_beta_options(beta_init, beta_prior=None, beta_prior_weight=0.0, beta_range=None, rtol=0.0):
    """Raise ValueError for an invalid prior or range, or an initial beta outside the range.
    rtol widens the range by rtol * |bound|, e.g. for a beta read back from float32 parameters."""
    if beta_prior is not None:
        mean, scale = beta_prior
        if not (math.isfinite(mean) and math.isfinite(scale) and scale > 0):
            raise ValueError('The beta prior needs a finite mean and a positive scale')
        if not (math.isfinite(beta_prior_weight) and beta_prior_weight > 0):
            raise ValueError('The beta prior weight must be positive')
    if beta_range is not None:
        lo, hi = beta_range
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError('The beta range needs finite LO < HI')
        if not lo - rtol * abs(lo) <= beta_init <= hi + rtol * abs(hi):
            raise ValueError(f'Initial beta {beta_init} is outside the range [{lo}, {hi}]')


def trainable_correction(flow):
    """flow.correction if it is a trainable correction field (has penalty() and trainable
    parameters), else None."""
    c = getattr(flow, 'correction', None)
    if c is None or not hasattr(c, 'penalty') or not any(q.requires_grad for q in c.parameters()):
        return None
    return c


def trainable_inflow(flow):
    """flow.inflow_source if its strength is trainable (InflowJet), else None."""
    s = getattr(flow, 'inflow_source', None)
    if s is None or not any(q.requires_grad for q in s.parameters()):
        return None
    return s


def fit_window(flow, window, dt, observe, *, epochs: int, lr: float, initial=None, initial_lr: float = 0.01,
               initial_decay: float = 0.0, train_beta: bool = True, beta_prior=None, beta_prior_weight: float = 0.0,
               beta_range=None, correction_lr: float = 1e-3, correction_weight: float = 0.0,
               inflow_lr: float = 0.01, appearance_drift=None, drift_lr: float = 1e-3, drift_weight: float = 0.0,
               log=None, **kwargs):
    """Adam on beta and/or the initial flow (item D). Returns (history, final record).

    initial: optional InitialFlow; each epoch the window's initial circulation is initial(x_0),
    and its field u is trained with its own learning rate and an L2 penalty
    initial_decay * mean(u^2) added to the image loss.

    Choosing beta without GT (images barely constrain it):
      beta_prior = (mean, scale) adds beta_prior_weight * ((beta - mean) / scale)^2 to the loss;
      beta_range = (lo, hi) projects beta back into [lo, hi] after every step.
    The logged 'raw_beta_gradient' is the image-loss gradient only; the prior's part is logged
    separately.

    A trainable flow.correction with a penalty() (the correction field v_corr, e.g.
    LatticeDFRBF) is trained too, with Adam at correction_lr and correction_weight * penalty()
    (Plan 2's lambda_c * mean |v_corr|^2) added to the image loss.

    A trainable flow.inflow_source (InflowJet) has its strength trained with Adam at inflow_lr,
    in windows that have inflow groups (elsewhere it gets no gradient and is left as it is).

    appearance_drift: an AppearanceDrift that the observer renders with (the same object); its
    trainable segment is trained with Adam at drift_lr and drift_weight * penalty() (mean squared
    rate over the Gaussians alive in the segment) added to the image loss. With an observer built
    with an agreement threshold, each epoch records the fraction of drift entries whose image
    gradient was kept ('drift_agreement_kept')."""
    # flow.beta is raw_beta * BETA_SCALE in the parameter's dtype: a beta clamped to a bound in an
    # earlier window can read back a rounding error outside it (float32: 0.005 -> 0.004999999888).
    check_beta_options(flow.beta.item(), beta_prior, beta_prior_weight, beta_range,
                       rtol=4 * torch.finfo(flow.raw_beta.dtype).eps)
    params = []
    if train_beta:
        if not flow.raw_beta.requires_grad:
            raise ValueError('beta must be trainable')
        params.append({'params': [flow.raw_beta], 'lr': lr})
    elif beta_prior is not None or beta_range is not None:
        raise ValueError('A beta prior or range needs a trainable beta')
    learn_initial = initial is not None and initial.u.requires_grad
    if learn_initial:
        params.append({'params': [initial.u], 'lr': initial_lr})
    train_nu = flow.raw_nu.requires_grad       # viscosity: vortex cores widen as ds2/dt = 2 nu
    if train_nu:
        params.append({'params': [flow.raw_nu], 'lr': lr})
    vcorr = trainable_correction(flow)
    if vcorr is not None:
        if not (math.isfinite(correction_weight) and correction_weight >= 0):
            raise ValueError('The correction weight must be finite and non-negative')
        params.append({'params': [q for q in vcorr.parameters() if q.requires_grad], 'lr': correction_lr})
    jet = trainable_inflow(flow) if window.inflow else None
    if jet is not None:
        if not (math.isfinite(inflow_lr) and inflow_lr > 0):
            raise ValueError('The inflow learning rate must be positive')
        params.append({'params': [q for q in jet.parameters() if q.requires_grad], 'lr': inflow_lr})
    drift = None
    if appearance_drift is not None and appearance_drift.trainable():
        if not (math.isfinite(drift_lr) and drift_lr > 0):
            raise ValueError('The appearance drift learning rate must be positive')
        if not (math.isfinite(drift_weight) and drift_weight >= 0):
            raise ValueError('The appearance drift weight must be finite and non-negative')
        drift = appearance_drift
        params.append({'params': drift.trainable(), 'lr': drift_lr})
    if not params:
        raise ValueError('Nothing to train')
    optimizer = torch.optim.Adam(params)

    def current():
        return window if initial is None else with_initial_circulation(window, initial(window.initial.x))

    stats = getattr(observe, 'agreement_stats', None) if drift is not None else None
    history = []
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        if stats is not None:
            stats.update(kept=0, total=0)
        loss, records = window_loss(flow, current(), dt, observe, backward=True, **kwargs)
        entry = {'epoch': epoch, 'beta': flow.beta.item(), 'nu': flow.nu.item(), 'loss': loss,
                 'max_cfl': max(r['max_cfl'] for r in records), 'per_frame': [r['image_l1'] for r in records]}
        if train_beta:
            grad = flow.raw_beta.grad
            if grad is None or not torch.isfinite(grad).all():
                raise RuntimeError(f'Missing or non-finite beta gradient at epoch {epoch}')
            entry['raw_beta_gradient'] = grad.item()
            if beta_prior is not None:
                penalty = beta_prior_penalty(flow.beta, beta_prior, beta_prior_weight)
                penalty.backward()
                entry['beta_penalty'] = float(penalty.detach())
                entry['prior_beta_gradient'] = flow.raw_beta.grad.item() - entry['raw_beta_gradient']
        if train_nu:
            grad = flow.raw_nu.grad
            if grad is None or not torch.isfinite(grad).all():
                raise RuntimeError(f'Missing or non-finite viscosity gradient at epoch {epoch}')
            entry['raw_nu_gradient'] = grad.item()
        if learn_initial:
            penalty = initial.penalty()
            if initial_decay:
                (initial_decay * penalty).backward()
            grad = initial.u.grad
            if grad is None or not torch.isfinite(grad).all():
                raise RuntimeError(f'Missing or non-finite initial-flow gradient at epoch {epoch}')
            entry.update(initial_penalty=float(penalty.detach()), initial_gradient_norm=float(grad.norm()),
                         u_rms=float(penalty.detach().sqrt()))
        if vcorr is not None:
            penalty = vcorr.penalty()
            if correction_weight:
                (correction_weight * penalty).backward()
            grads = [q.grad for q in vcorr.parameters() if q.requires_grad]
            if any(g is None or not torch.isfinite(g).all() for g in grads):
                raise RuntimeError(f'Missing or non-finite correction-field gradient at epoch {epoch}')
            entry.update(correction_penalty=float(penalty.detach()), correction_rms=float(penalty.detach().sqrt()),
                         correction_gradient_norm=float(torch.cat([g.flatten() for g in grads]).norm()))
        if jet is not None:
            grad = jet.strength.grad
            if grad is None or not torch.isfinite(grad).all():
                raise RuntimeError(f'Missing or non-finite inflow-source gradient at epoch {epoch}')
            entry.update(inflow_strength=float(jet.strength.detach()), inflow_gradient=float(grad))
        if drift is not None:
            penalty = drift.penalty()
            if drift_weight:
                (drift_weight * penalty).backward()
            grads = [q.grad for q in drift.trainable()]
            if any(g is None or not torch.isfinite(g).all() for g in grads):
                raise RuntimeError(f'Missing or non-finite appearance-drift gradient at epoch {epoch}')
            entry.update(drift_penalty=float(penalty.detach()), drift_rms=float(penalty.detach().sqrt()),
                         drift_gradient_norm=float(torch.cat([g.flatten() for g in grads]).norm()))
            if stats is not None:
                entry['drift_agreement_kept'] = stats['kept'] / stats['total'] if stats['total'] else 0.0
        history.append(entry)
        if log:
            log(f"epoch {epoch:3d}  beta {entry['beta']:.6f}  loss {loss:.6f}"
                + (f"  grad {entry['raw_beta_gradient']:+.3e}" if train_beta else '')
                + (f"  prior {entry['beta_penalty']:.3e}" if 'beta_penalty' in entry else '')
                + (f"  nu {entry['nu']:.5f} ({entry['raw_nu_gradient']:+.2e})" if train_nu else '')
                + (f"  |u| rms {entry['u_rms']:.4f}  |du| {entry['initial_gradient_norm']:.3e}" if learn_initial else '')
                + (f"  |v_corr| rms {entry['correction_rms']:.4f}" if vcorr is not None else '')
                + (f"  jet {entry['inflow_strength']:.4f} ({entry['inflow_gradient']:+.2e})" if jet is not None else '')
                + (f"  drift rms {entry['drift_rms']:.4f}" if drift is not None else '')
                + (f" (kept {entry['drift_agreement_kept']:.2f})" if 'drift_agreement_kept' in entry else '')
                + f"  cfl {entry['max_cfl']:.2f}")
        optimizer.step()
        if beta_range is not None:
            with torch.no_grad():
                flow.raw_beta.clamp_(beta_range[0] / flow.BETA_SCALE, beta_range[1] / flow.BETA_SCALE)
    kwargs.pop('checkpoint', None)
    with torch.no_grad():
        loss, records = window_loss(flow, current(), dt, observe, backward=False, **kwargs)
    final = {'beta': flow.beta.item(), 'nu': flow.nu.item(), 'loss': loss, 'per_frame': records}
    if getattr(flow, 'inflow_source', None) is not None:
        final['inflow_strength'] = float(flow.inflow_source.strength.detach())
    return history, final


# ---- prediction past the fitted window --------------------------------------------------------

def frozen_positions(window: Window, fit_frames: int, last_x: torch.Tensor) -> dict[int, torch.Tensor]:
    """No-dynamics extrapolation: the particles stay where they were at the last fitted frame,
    and each later inflow group appears (and stays) at its birth position.

    Returns {frame: centres} for frames start+fit_frames+1 .. start+frames."""
    out, x = {}, last_x.detach()
    for frame in range(window.start + fit_frames + 1, window.start + window.frames + 1):
        if frame in window.inflow:
            x = torch.cat([x, window.inflow[frame].x.to(x)])
        out[frame] = x
    return out


def image_scores(positions: dict[int, torch.Tensor], cameras: dict[int, list], appearance: Appearance,
                 render, to_world) -> dict[int, dict]:
    """Per frame, mean image L1 and PSNR over the frame's cameras (images in [0, 1])."""
    scores = {}
    with torch.no_grad():
        for frame, x in positions.items():
            l1, psnr = [], []
            for cam in cameras.get(frame) or []:
                image = render(cam, appearance_at(appearance, frame).view(to_world(x))).clamp(0, 1)
                target = cam.original_image[:3].to(image).clamp(0, 1)
                l1.append(float((image - target).abs().mean()))
                psnr.append(float(-10 * torch.log10((image - target).square().mean().clamp_min(1e-10))))
            if l1:
                scores[frame] = {'l1': sum(l1) / len(l1), 'psnr': sum(psnr) / len(psnr), 'cameras': len(l1)}
    return scores


# ---- ScalarSyn / baseline loading (CUDA path) -------------------------------------------------

def _raw_appearance(tensors: dict, sh_degree: int) -> Appearance:
    return Appearance(tensors['_features_dc'], tensors['_features_rest'], tensors['_opacity'],
                      tensors['_scaling'], tensors['_rotation'], sh_degree=sh_degree)


def baseline_inflow_groups(run, first_birth, last_birth, device):
    """Saved inflow groups born in [first_birth, last_birth], with full raw appearance.

    Like analysis/stage2_scalarsyn.py: each birth frame is read from the earliest window whose
    interior contains it, from that window's last saved epoch."""
    groups = {}
    windows = sorted(run.glob('window_*_*'), key=lambda p: int(p.name.split('_')[1]))
    for window in windows:
        paths = list(window.glob('inflow_gaussians_epoch_*.pth'))
        if not paths:
            continue
        latest = max(paths, key=lambda p: int(p.stem.rsplit('_', 1)[1]))
        saved, *_ = torch.load(latest, map_location=device, weights_only=True)
        start, end = map(int, window.name.split('_')[1:])
        for i, (ready, birth) in enumerate(zip(saved['initialized_groups'], saved['group_origin_frames'])):
            if ready and birth is not None and start < birth < end and birth not in groups \
                    and first_birth <= birth <= last_birth:
                groups[birth] = {
                    '_xyz': saved['xyz_groups'][i].float(),
                    '_features_dc': saved['features_dc_groups'][i].float(),
                    '_features_rest': saved['features_rest_groups'][i].float(),
                    '_opacity': saved['opacity_groups'][i].float(),
                    '_scaling': saved['scaling_groups'][i].float(),
                    '_rotation': saved['rotation_groups'][i].float(),
                }
    return dict(sorted(groups.items()))


def baseline_has_inflow(settings: dict) -> bool:
    """Whether the Stage 1 run (its args.json) added inflow smoke at all. Biplume's config sets
    inflow_ratio 0, so its baselines save no inflow groups, and none of its births is missing."""
    return float(settings.get('inflow_ratio', 0.1)) > 0


def fill_missing_inflow(groups: dict, births) -> tuple[dict, dict]:
    """Stand-ins for inflow births the Stage 1 baseline never created.

    Stage 1 hands inflow groups from one window to the next. When a window inherits a full set
    (window 1 inherits births 1..9 from window 0), the slot for its new group lies past the last
    advected step, so births 10, 20, ... are never initialised. Each missing birth b gets a copy
    of the nearest existing group (b - 1 preferred, then b + 1, b - 2, ...): every group is drawn
    from the same fixed inflow region, so the copy stands in for the source's output that frame.

    Returns (groups with the stand-ins, {missing birth: source birth})."""
    if not groups:
        return dict(groups), {}
    filled, sources = dict(groups), {}
    for b in births:
        if b in groups:
            continue
        source = min(groups, key=lambda g: (abs(g - b), g > b))
        filled[b] = {k: v.clone() for k, v in groups[source].items()}
        sources[b] = source
    return dict(sorted(filled.items())), sources


def build_window(anchor_tensors, sh_degree, inflow_groups, start, frames, transform, lengths, *,
                 vortex_sigma, density_sigma, rho_scale, grid_origin):
    kw = dict(vortex_sigma=vortex_sigma, density_sigma=density_sigma, rho_scale=rho_scale,
              grid_origin=grid_origin)
    appearance = _raw_appearance(anchor_tensors, sh_degree)
    initial = particles_from_raw(anchor_tensors['_xyz'], appearance, transform, lengths, **kw)
    inflow = {}
    for birth, tensors in sorted(inflow_groups.items()):
        raw = _raw_appearance(tensors, sh_degree)
        inflow[birth] = particles_from_raw(tensors['_xyz'], raw, transform, lengths, **kw)
        appearance = appearance.cat(raw)
    return Window(start, frames, initial, inflow, appearance)


def frame_cameras(data_dir, settings, scene_metadata, frame, split, limit=None):
    """All cameras of `split` at `frame`, loaded with their target images."""
    from analysis.train_stage2_video import load_camera, select_camera
    cams, index = [], 0
    while limit is None or index < limit:
        try:
            selection = select_camera(data_dir, settings, scene_metadata, frame, index, split)
        except ValueError as exc:
            if index and 'camera index' in str(exc):
                break
            raise
        cams.append(load_camera(data_dir, settings, selection)[0])
        index += 1
    return cams


def with_initial_circulation(window: Window, gamma: torch.Tensor) -> Window:
    """The same window with the initial particles carrying circulation gamma [N, 3]."""
    s = window.initial
    if gamma.shape != s.x.shape:
        raise ValueError(f'Circulation {tuple(gamma.shape)} for {s.n} particles')
    initial = VortexState(s.x, gamma.to(s.x), s.s2, s.mass, s.s2_rho, s.volume)
    return Window(window.start, window.frames, initial, window.inflow, window.appearance)


def gt_frames(gt_dir, frames, lengths, grid_scale, device):
    """{frame: (velocity [Nx,Ny,Nz,3], density [Nx,Ny,Nz])} from ScalarSyn GT on the solver grid."""
    from analysis.stage2_scalarsyn import load_frames
    data, _ = load_frames(gt_dir, sorted(frames), tuple(lengths), grid_scale, device)
    return {t: (v.to(device), rho.to(device)) for t, (v, rho) in data.items()}


def stage1_velocity(run, frame, grid, device):
    """The Stage 1 run's velocity model for `frame`, sampled at the solver nodes (fine-cell
    coordinates (i + 1/2) * h, as analysis/stage2_velocity_eval.py). CUDA (Taichi) import."""
    from pathlib import Path
    from velocity_common.dfrbf import TiDFRBF
    path = Path(run) / 'frame_velocities' / f'frame_{frame:03d}_velocity.pth'
    model = TiDFRBF.load(str(path), device=device)          # our own run output
    axes = [(torch.arange(n, dtype=torch.float32, device=device) + 0.5) * grid.h for n in grid.shape]
    pts = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    with torch.no_grad():
        v = torch.cat([model(pts[i:i + 65536]) for i in range(0, len(pts), 65536)])
    return v.view(*grid.shape, 3).float()


def gt_circulation(x, velocity, grid):
    """Per-particle circulation that carries the GT vorticity: each grid cell's vorticity x cell
    volume, shared among the particles in it (as in analysis/stage2_scalarsyn.py)."""
    from analysis.stage1_gt_fit import curl_from_grad, grad_v
    from analysis.stage2_scalarsyn import source_share
    omega = curl_from_grad(grad_v(velocity, grid.h))
    return source_share(x, omega.to(x), grid)


def load_scalarsyn(baseline, data_dir=None, start=0, frames=10, *, grid_scale=2, rho_scale=1.3e7,
                   split='train', max_cameras=None, inflow=True, fill_inflow=False):
    """Window, cameras and CUDA renderer for a ScalarSyn baseline run (CUDA only).

    Returns a namespace with grid, dt, window, cameras, render(camera, gaussians),
    to_world(centres), load_cameras(frames, split, limit=None), transform, lengths, origin,
    settings, missing_inflow and device."""
    import json
    from pathlib import Path

    from analysis.train_stage2_video import read_anchor, transform_parameters
    from gaussian_renderer import render as cuda_render
    from gaussian_renderer.training import get_background_color
    from velocity_common.coordinate_transform import CoordinateTransform
    from .splat import Grid

    baseline = Path(baseline)
    settings = json.loads((baseline / 'args.json').read_text())
    data_dir = Path(data_dir) if data_dir else Path(settings['datadir'])
    scene_metadata = json.loads((data_dir / 'info.json').read_text())
    lengths = tuple(settings.get(k, n) for k, n in zip(('Nx', 'Ny', 'Nz'), (100, 150, 100)))
    shape = tuple(int(n) // grid_scale for n in lengths)
    grid = Grid(shape, h=float(grid_scale))
    origin = grid.h / 2
    dt = float(settings.get('sim_steps', 2))
    device = torch.device('cuda')

    transform = CoordinateTransform(*transform_parameters(scene_metadata, settings), device)
    sh_degree, anchor = read_anchor(baseline / 'frame_gaussians' / f'frame_{start:03d}_gaussian.pth')
    anchor = {k: v.to(device) for k, v in anchor.items()}
    if not baseline_has_inflow(settings):
        inflow = fill_inflow = False    # Biplume: Stage 1 adds no smoke, so no birth is missing
    groups = baseline_inflow_groups(baseline, start + 1, start + frames, device) if inflow else {}
    missing = [b for b in range(start + 1, start + frames + 1) if b not in groups] \
        if baseline_has_inflow(settings) else []
    filled = {}
    if fill_inflow:
        groups, filled = fill_missing_inflow(groups, range(start + 1, start + frames + 1))
    window = build_window(anchor, sh_degree, groups, start, frames, transform, lengths,
                          vortex_sigma=grid.h, density_sigma=grid.h, rho_scale=rho_scale, grid_origin=origin)
    cameras = {t: frame_cameras(data_dir, settings, scene_metadata, t, split, max_cameras)
               for t in window.observed_frames}
    background = get_background_color(SimpleNamespace(**({'white_background': False} | settings)), device)
    pipe = SimpleNamespace(debug=False, convert_SHs_python=False, compute_cov3D_python=False)

    def render(camera, gaussians):
        return cuda_render(camera, gaussians, pipe, background, stage='coarse')['render']

    return SimpleNamespace(
        grid=grid, dt=dt, window=window, cameras=cameras, render=render, transform=transform,
        lengths=lengths, origin=origin, settings=settings, device=device,
        to_world=lambda c: world_positions(c, transform, lengths, origin),
        load_cameras=lambda frames, split_, limit=None: {
            t: frame_cameras(data_dir, settings, scene_metadata, t, split_, limit) for t in frames},
        missing_inflow=[b for b in missing if b not in filled], filled_inflow=filled)


def finish_jet_report(jet_report: dict, jet, full: Window, dt: float):
    """Final jet strength and its slug-model exit speed (first inflow group's height)."""
    jet_report['final_strength'] = float(jet.strength)
    if full.inflow:
        jet_report['final_exit_speed'] = jet.exit_speed(full.inflow[min(full.inflow)].x, dt)


def run_chain_outputs(args, setup, flow, full, observe, initial, kw, report, save_rgb, *, make_vcorr=None,
                      vcorr_kw=None, appearance=None):
    """--chain: fit start..start+frames window by window (vortex_gaussians/chain.py) and write
    the same outputs as a single-window fit (fit.json, velocity_grids.pt with every frame
    fitted, renders), plus image scores on both camera splits for every frame and the learned
    initial flow / per-window corrections, and with make_vcorr each window's correction field
    v_corr (velocity_correction_XXX.pt; velocity_grids.pt then also holds the vortex part alone).
    appearance: what `observe` renders with (default full.appearance); an AppearanceDrift gets
    one segment per window and is saved to appearance_drift.pt."""
    import json

    from .chain import fit_chain, use_correction
    from .initial_flow import InitialFlow
    grid, render, to_world, cameras = setup.grid, setup.render, setup.to_world, setup.cameras
    appearance = full.appearance if appearance is None else appearance
    drift = appearance if hasattr(appearance, 'add_segment') else None
    make = (lambda: InitialFlow(grid, args.initial_factor, device=setup.device)) \
        if args.chain_correction == 'learn' else None
    if make is not None and getattr(setup, 'band', None) is not None:
        from .band import BandCirculation
        plain, make = make, lambda: BandCirculation(plain(), *setup.band)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    out = fit_chain(flow, full, setup.dt, observe, window_frames=args.chain, epochs=args.epochs, lr=args.lr,
                    first_initial=initial, correction=args.chain_correction, make_correction=make,
                    train_beta=not args.fix_beta, initial_lr=args.initial_lr, initial_decay=args.initial_decay,
                    beta_prior=args.beta_prior, beta_prior_weight=args.beta_prior_weight,
                    beta_range=args.beta_range, make_velocity_correction=make_vcorr, appearance_drift=drift, log=print,
                    **(vcorr_kw or {}), **kw)
    windows = []
    for w in out['windows']:
        module = w.get('initial')
        if module is not None:
            name = 'initial_flow.pt' if w['start'] == args.start else f"correction_{w['start']:03d}.pt"
            torch.save({'u': module.u.detach().cpu(), 'factor': module.factor}, args.out / name)
        if w.get('velocity_correction') is not None:
            torch.save(w['velocity_correction'].state(), args.out / f"velocity_correction_{w['start']:03d}.pt")
        windows.append({k: v for k, v in w.items() if k not in ('initial', 'velocity_correction')})
    if drift is not None:
        torch.save(drift.state(), args.out / 'appearance_drift.pt')
        report['appearance_drift']['segments'] = drift.summary()
    frames = sorted(out['states'])
    report.update(chain=args.chain, chain_correction=args.chain_correction, windows=windows,
                  chain_error=out['error'], rollout=out['records'],
                  final={'beta': flow.beta.item(), 'loss': sum(r['image_l1'] for r in out['records'])},
                  peak_gpu_memory_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None)
    if frames:
        with torch.no_grad():
            vcorr_at = out['velocity_corrections']

            def velocities_at(t, state):             # each frame with its own window's v_corr
                with use_correction(flow, vcorr_at.get(t, flow.correction)):
                    f = flow.fields(state)           # only the velocities leave the GPU: the full
                    return f['v'].cpu(), f['v_vortex'].cpu()   # field set per frame does not fit at grid scale 1

            per_frame = {t: velocities_at(t, out['states'][t]) for t in frames}
            first = velocities_at(args.start, out['initial'])
            saved = {'grid_shape': grid.shape, 'h': grid.h, 'origin': setup.origin,
                     'velocity': {t: v for t, (v, _) in per_frame.items()},
                     'fit_frames': len(frames), 'windows': [(w['start'], w['frames']) for w in windows],
                     'initial_velocity': first[0]}
            if make_vcorr is not None:
                saved.update(velocity_vortex={t: vv for t, (_, vv) in per_frame.items()},
                             initial_velocity_vortex=first[1])
            del per_frame, first
            torch.save(saved, args.out / 'velocity_grids.pt')
            other = 'test' if args.split == 'train' else 'train'
            splits = {args.split: cameras, other: setup.load_cameras(frames, other, args.max_cameras)}
            positions = {t: out['states'][t].x for t in frames}
            report['images'] = {split: image_scores(positions, cams, appearance, render, to_world)
                                for split, cams in splits.items()}
            for split, sc in report['images'].items():
                for w in windows:
                    seg = [t for t in range(w['start'] + 1, w['start'] + w['frames'] + 1) if t in sc]
                    if seg:
                        print(f"{split} views, frames {seg[0]}-{seg[-1]}: PSNR "
                              f"{sum(sc[t]['psnr'] for t in seg) / len(seg):.2f} dB (beta {w['beta']:.5f})")
            for t in sorted({frames[0], *[w['start'] + w['frames'] for w in windows]} & set(frames)):
                cam = cameras[t][0]
                save_rgb(render(cam, appearance_at(appearance, t).view(to_world(out['states'][t].x))),
                         args.out / f'rendered_{t:03d}.png')
                save_rgb(cam.original_image[:3], args.out / f'observed_{t:03d}.png')
    if flow.inflow_source is not None:
        finish_jet_report(report['inflow_jet'], flow.inflow_source, full, setup.dt)
    (args.out / 'fit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f"chain: {len(windows)} windows, beta {args.beta:.6f} -> {flow.beta.item():.6f}"
          + (f"; stopped: {out['error']}" if out['error'] else ''))
    print(f'Wrote {args.out}')


def main():
    import argparse
    import json
    from pathlib import Path

    from utils.security import harden_runtime
    harden_runtime()

    from analysis.train_stage2_video import save_rgb
    from .model import VortexFlow
    from .poisson import BOUNDARIES

    p = argparse.ArgumentParser(description='Fit beta from multi-view video through a vortex rollout.')
    p.add_argument('--baseline', type=Path, required=True, help='Run with args.json, frame_gaussians/, window_*/')
    p.add_argument('--data-dir', type=Path, help='Override the run’s datadir')
    p.add_argument('--start', type=int, default=0, help='Anchor frame (Gaussians from the baseline)')
    p.add_argument('--frames', type=int, default=10, help='Frame steps in the window')
    p.add_argument('--split', choices=('train', 'test'), default='train')
    p.add_argument('--max-cameras', type=int, help='Cameras per frame (default: all)')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--lr', type=float, default=0.05, help='Adam step on raw beta (= beta / 0.01)')
    p.add_argument('--beta', type=float, default=0.009, help='Initial beta (Stage 1 GT fit)')
    p.add_argument('--rho-scale', type=float, default=1.3e7)
    p.add_argument('--grid-scale', type=int, default=2)
    p.add_argument('--boundary', choices=BOUNDARIES, default='free')
    p.add_argument('--substeps', type=int, default=1, help='Minimum substeps per frame')
    p.add_argument('--max-cfl', type=float, help='Add substeps so each keeps CFL below this (adaptive)')
    p.add_argument('--max-substeps', type=int, default=64)
    p.add_argument('--volume-max', type=float, help='Cap particle volume mass/rho (cell volume h^3 = 8 at grid scale 2)')
    p.add_argument('--torque-inside-only', action='store_true', help='No baroclinic torque outside the grid')
    p.add_argument('--stretch-rate-max', type=float, help='Cap stretching at this rate x |Gamma| (GT max ~1.0)')
    p.add_argument('--gamma-clip', type=float, help='Cap |Gamma| per particle')
    p.add_argument('--predict', type=int, default=0,
                   help='After fitting, roll out this many further frames and score them (train and test views)')
    p.add_argument('--integrator', choices=('midpoint', 'euler'), default='midpoint')
    p.add_argument('--no-checkpoint', action='store_true')
    p.add_argument('--no-inflow', action='store_true', help='Ablation: skip inflow groups')
    p.add_argument('--fill-missing-inflow', action='store_true',
                   help='Stand in for inflow births Stage 1 never created (10, 20, ...) with a copy of '
                        'the nearest existing group')
    p.add_argument('--init-circulation', choices=('zero', 'gt', 'stage1'), default='zero',
                   help='Initial circulation: zero (from rest), gt (oracle C1) or the baseline run\'s '
                        'Stage 1 velocity at the start frame')
    p.add_argument('--learn-initial', action='store_true',
                   help='Item D: learn the initial flow (a coarse velocity-like field whose curl gives '
                        'Gamma_0), starting from --init-circulation')
    p.add_argument('--initial-factor', type=int, default=2, help='Coarsening of the learned initial field')
    p.add_argument('--initial-lr', type=float, default=0.01)
    p.add_argument('--initial-decay', type=float, default=0.0, help='Weight of mean(u^2) in the loss')
    p.add_argument('--nu', type=float, default=0.0,
                   help='Viscosity: vortex core variance grows as ds2/dt = 2 nu (fine cells^2 per time unit; '
                        'default 0, none). With --fit-nu, the starting value (must then be positive)')
    p.add_argument('--fit-nu', action='store_true', help='Learn the viscosity nu from the images')
    p.add_argument('--fix-beta', action='store_true', help='Keep beta at --beta (with --learn-initial)')
    p.add_argument('--beta-prior', type=float, nargs=2, metavar=('MEAN', 'SCALE'),
                   help='Gaussian prior on beta: adds W * ((beta - MEAN) / SCALE)^2 to the loss')
    p.add_argument('--beta-prior-weight', type=float, default=0.01,
                   help='W for --beta-prior (window image losses are ~0.1)')
    p.add_argument('--beta-range', type=float, nargs=2, metavar=('LO', 'HI'),
                   help='Keep beta in [LO, HI] (projected after each step)')
    p.add_argument('--forcing', choices=('splat', 'gt'), default='splat',
                   help='Oracle C2: buoyancy torque from the GT density instead of the particle splat')
    p.add_argument('--gt-dir', type=Path, default=None,
                   help="GT for --forcing gt / --init-circulation gt (default: from the baseline's args.json)")
    p.add_argument('--fd-check', action='store_true', help='Compare autograd and finite-difference gradients first')
    p.add_argument('--fd-eps', type=float, default=1e-2)
    p.add_argument('--scan', type=float, nargs=3, metavar=('LO', 'HI', 'N'),
                   help='Also evaluate the loss at N evenly spaced beta values in [LO, HI] (forward only)')
    p.add_argument('--chain', type=int, metavar='W',
                   help='Whole-sequence fit: split --frames into windows of W steps, each starting from the '
                        "previous window's final state (beta carried over)")
    p.add_argument('--chain-correction', choices=('learn', 'none'), default='learn',
                   help='Windows after the first: learn a penalised correction to the carried circulation '
                        '(same --initial-* settings), or keep it as carried')
    p.add_argument('--vcorr-kernels', type=int, default=0,
                   help='Correction field v_corr (Plan 2 section 1.3): about this many divergence-free RBF '
                        'kernels on a lattice of the grid (nearest lattice; 0 = pure vortex model). With '
                        '--chain, one field per window')
    p.add_argument('--vcorr-radius', type=float, default=2.0, help='v_corr kernel radius in lattice spacings')
    p.add_argument('--vcorr-lr', type=float, default=1e-3, help='Adam step on the v_corr kernel weights')
    p.add_argument('--vcorr-weight', type=float, default=1.0,
                   help='lambda_c: weight of mean |v_corr|^2 over the grid in the loss')
    p.add_argument('--inflow-jet', type=float, metavar='STRENGTH',
                   help='Inflow source: each inflow group is born with the vorticity of an upward jet '
                        'over its footprint; STRENGTH is the initial velocity jump across the jet edge '
                        '(vortex_gaussians/inflow_source.py). Fitted with beta unless --fix-inflow-jet')
    p.add_argument('--inflow-jet-lr', type=float, default=0.01, help='Adam step on the jet strength')
    p.add_argument('--inflow-jet-width', type=float, help='Jet edge width (default: one grid spacing)')
    p.add_argument('--fix-inflow-jet', action='store_true', help='Keep the jet strength at --inflow-jet')
    p.add_argument('--appearance-drift', type=float, metavar='WEIGHT',
                   help='Time-varying appearance: each Gaussian\'s opacity and scale drift linearly in time, '
                        'one set of rates per window (vortex_gaussians/appearance_drift.py); WEIGHT multiplies '
                        'the mean squared rate in the loss. Rendering only: the dynamics are unchanged')
    p.add_argument('--appearance-drift-lr', type=float, default=1e-3, help='Adam step on the drift rates')
    p.add_argument('--appearance-drift-agreement', type=float, metavar='TAU',
                   help='View-consistent drift: per frame, keep a drift rate\'s image gradient only where at '
                        'least this fraction of the cameras agree on its sign (1: all cameras)')
    p.add_argument('--band-width', type=int, default=0,
                   help='Invisible vortex particles (vortex_gaussians/band.py): carry circulation in a band '
                        'of this many grid nodes around the smoke particles (0 = off; needs --learn-initial)')
    p.add_argument('--band-block', type=int, default=3,
                   help='One band particle per block^3 grid nodes of the band')
    p.add_argument('--out', type=Path, default=Path('results/stage2_train_vortex'))
    args = p.parse_args()
    if min(args.frames, args.epochs + 1, args.substeps, args.grid_scale) < 1 or min(args.start, args.predict) < 0:
        p.error('frames, substeps and grid scale must be positive; start, epochs and predict nonnegative')
    if args.max_cfl is not None and not (math.isfinite(args.max_cfl) and args.max_cfl > 0):
        p.error('--max-cfl must be positive')
    for name in ('volume_max', 'stretch_rate_max', 'gamma_clip'):
        value = getattr(args, name)
        if value is not None and not (math.isfinite(value) and value > 0):
            p.error(f'--{name.replace("_", "-")} must be positive')
    if args.max_substeps < args.substeps:
        p.error('--max-substeps must be at least --substeps')
    if not all(map(math.isfinite, (args.lr, args.beta, args.rho_scale))) or min(args.lr, args.rho_scale) <= 0:
        p.error('Use finite coefficients with positive learning rate and density scale')
    jet_trains = args.inflow_jet is not None and not args.fix_inflow_jet
    if args.fix_beta and not (args.learn_initial or jet_trains or args.appearance_drift is not None):
        p.error('--fix-beta needs --learn-initial, a trainable --inflow-jet or --appearance-drift '
                '(nothing else to train)')
    if args.appearance_drift is not None and not (
            math.isfinite(args.appearance_drift) and args.appearance_drift >= 0
            and math.isfinite(args.appearance_drift_lr) and args.appearance_drift_lr > 0):
        p.error('Need a nonnegative --appearance-drift and a positive --appearance-drift-lr')
    if args.appearance_drift_agreement is not None and not (
            args.appearance_drift is not None and math.isfinite(args.appearance_drift_agreement)
            and 0 <= args.appearance_drift_agreement <= 1):
        p.error('--appearance-drift-agreement needs --appearance-drift and a value in [0, 1]')
    if args.inflow_jet is not None:
        if args.no_inflow:
            p.error('--inflow-jet needs inflow (drop --no-inflow)')
        if not math.isfinite(args.inflow_jet) or not (math.isfinite(args.inflow_jet_lr) and args.inflow_jet_lr > 0) \
                or (args.inflow_jet_width is not None
                    and not (math.isfinite(args.inflow_jet_width) and args.inflow_jet_width > 0)):
            p.error('Need a finite --inflow-jet, a positive --inflow-jet-lr and a positive --inflow-jet-width')
    elif args.fix_inflow_jet or args.inflow_jet_width is not None:
        p.error('--fix-inflow-jet and --inflow-jet-width need --inflow-jet')
    if args.chain is not None:
        if args.chain < 1:
            p.error('--chain must be positive')
        if args.predict or args.scan or args.fd_check:
            p.error('--chain fits the whole of --frames; drop --predict, --scan and --fd-check')
    if args.no_inflow and args.fill_missing_inflow:
        p.error('--fill-missing-inflow needs inflow (drop --no-inflow)')
    if not (math.isfinite(args.nu) and args.nu >= 0) or (args.fit_nu and args.nu <= 0):
        p.error('--nu must be finite and nonnegative, and positive with --fit-nu (softplus cannot start at 0)')
    if (args.nu or args.fit_nu) and args.chain is not None:
        p.error('--nu/--fit-nu is single-window only for now (the chain replay does not restore nu)')
    if args.fix_beta and (args.beta_prior or args.beta_range):
        p.error('--beta-prior and --beta-range need a trainable beta (drop --fix-beta)')
    try:
        check_beta_options(args.beta, args.beta_prior, args.beta_prior_weight, args.beta_range)
    except ValueError as exc:
        p.error(str(exc))
    if args.initial_factor < 1 or not (math.isfinite(args.initial_lr) and args.initial_lr > 0) \
            or not (math.isfinite(args.initial_decay) and args.initial_decay >= 0):
        p.error('Need --initial-factor >= 1, a positive --initial-lr and a nonnegative --initial-decay')
    if args.vcorr_kernels < 0 or not (math.isfinite(args.vcorr_radius) and args.vcorr_radius > 0) \
            or not (math.isfinite(args.vcorr_lr) and args.vcorr_lr > 0) \
            or not (math.isfinite(args.vcorr_weight) and args.vcorr_weight >= 0):
        p.error('Need --vcorr-kernels >= 0, positive --vcorr-radius and --vcorr-lr, nonnegative --vcorr-weight')
    if args.band_width < 0 or args.band_block < 1:
        p.error('Need --band-width >= 0 and --band-block >= 1')
    if args.band_width and not args.learn_initial:
        p.error('--band-width needs --learn-initial (band circulation comes from the learned flow)')
    if not torch.cuda.is_available():
        p.error('The camera renderer requires CUDA')

    total = args.frames + args.predict
    setup = load_scalarsyn(args.baseline, args.data_dir, args.start, total, grid_scale=args.grid_scale,
                           rho_scale=args.rho_scale, split=args.split, max_cameras=args.max_cameras,
                           inflow=not args.no_inflow, fill_inflow=args.fill_missing_inflow)
    grid, dt, full, cameras, render, to_world = (setup.grid, setup.dt, setup.window, setup.cameras,
                                                 setup.render, setup.to_world)
    shape, device, origin = grid.shape, setup.device, setup.origin
    setup.band, band_report, band_saved = None, None, None
    if args.band_width:
        from .band import add_band, band_particles
        smoke_only = full
        positions, band_volume = band_particles(full.initial.x, grid, width=args.band_width, block=args.band_block)
        full, band_span = add_band(full, positions, grid.h ** 2)
        setup.band = (band_span, band_volume)
        with torch.no_grad():                      # band particles must not change any image
            t0 = min(cameras)
            x0 = full.initial.x
            with_band = render(cameras[t0][0], full.appearance.view(to_world(x0)))
            without = render(cameras[t0][0], smoke_only.appearance.view(to_world(x0[:band_span[0]])))
            band_image_difference = float((with_band - without).abs().max())
        if band_image_difference > 1e-4:
            raise SystemExit(f'Band particles change the render (max difference {band_image_difference:.2e})')
        band_report = {'width': args.band_width, 'block': args.band_block, 'particles': len(positions),
                       'span': list(band_span), 'owned_volume': float(band_volume.sum()),
                       'render_difference': band_image_difference}
        band_saved = {'positions': positions.cpu(), 'volume': band_volume.cpu(), 'span': list(band_span),
                      's2': grid.h ** 2, 'width': args.band_width, 'block': args.band_block}
        print(f'band: {len(positions)} invisible vortex particles (width {args.band_width}, blocks '
              f'{args.band_block}^3, {float(band_volume.sum()) / grid.cell_volume:.0f} nodes owned); '
              f'render difference {band_image_difference:.1e}')
    gt = None
    if args.init_circulation == 'gt' or args.forcing == 'gt':
        from analysis.stage2_velocity_eval import gt_velocity_dir
        gt_dir = gt_velocity_dir(setup.settings, args.baseline, args.gt_dir)   # the scene's own GT, or exit
        gt = gt_frames(gt_dir, range(args.start, args.start + total + 1), setup.lengths,
                       args.grid_scale, device)
    initial = None
    if args.learn_initial or args.init_circulation == 'stage1':
        from .initial_flow import InitialFlow
        start_velocity = {'zero': None, 'gt': gt[args.start][0] if gt else None,
                          'stage1': stage1_velocity(args.baseline, args.start, grid, device)
                          if args.init_circulation == 'stage1' else None}[args.init_circulation]
        initial = InitialFlow(grid, args.initial_factor if args.learn_initial else 1, init=start_velocity,
                              trainable=args.learn_initial, device=device)
        if setup.band is not None:
            from .band import BandCirculation
            initial = BandCirculation(initial, *setup.band)
        if not args.learn_initial:
            with torch.no_grad():
                full = with_initial_circulation(full, initial(full.initial.x))
            initial = None
    elif args.init_circulation == 'gt':
        full = with_initial_circulation(full, gt_circulation(full.initial.x, gt[args.start][0], grid))
    window = full.truncate(args.frames)          # the fitted part; full adds the predicted frames
    inflow = window.inflow
    missing = [b for b in setup.missing_inflow if b <= args.start + args.frames]
    appearance, drift_kw, drift_report = full.appearance, {}, None
    if args.appearance_drift is not None:
        from .appearance_drift import AppearanceDrift
        appearance = AppearanceDrift.for_window(full)
        if setup.band is not None:
            from .band import hide_from_drift
            hide_from_drift(appearance, setup.band[0])
        drift_kw = {'drift_lr': args.appearance_drift_lr, 'drift_weight': args.appearance_drift}
        drift_report = {'weight': args.appearance_drift, 'lr': args.appearance_drift_lr,
                        'agreement': args.appearance_drift_agreement}
        print(f'appearance drift: opacity and scale rates per window, lr {args.appearance_drift_lr:g}, '
              f'weight {args.appearance_drift:g}'
              + (f', camera agreement {args.appearance_drift_agreement:g}'
                 if args.appearance_drift_agreement is not None else ''))
    observe = image_observer(cameras, appearance, render, to_world, agreement=args.appearance_drift_agreement)
    flow = VortexFlow(grid, args.boundary, beta_init=args.beta, nu_init=args.nu, fit_nu=args.fit_nu, device=device,
                      volumes_from_state=args.forcing == 'gt', volume_max=args.volume_max,
                      torque_inside_only=args.torque_inside_only, stretch_rate_max=args.stretch_rate_max,
                      gamma_clip=args.gamma_clip)
    kw = dict(substeps=args.substeps, checkpoint=not args.no_checkpoint, integrator=args.integrator,
              forcing={t: rho for t, (_, rho) in gt.items()} if args.forcing == 'gt' else None,
              max_cfl=args.max_cfl, max_substeps=args.max_substeps)
    jet_report, jet_kw = None, {}
    if args.inflow_jet is not None:
        from .inflow_source import InflowJet
        flow.inflow_source = InflowJet(grid, args.inflow_jet, width=args.inflow_jet_width, up_axis=flow.up_axis,
                                       trainable=not args.fix_inflow_jet, device=device)
        jet_report = {**flow.inflow_source.config(), 'lr': args.inflow_jet_lr, 'fixed': args.fix_inflow_jet}
        if inflow:
            centre, radius, height = flow.inflow_source.geometry(inflow[min(inflow)].x)
            jet_report['first_group'] = {'centre': centre.tolist(), 'radius': radius, 'height': height}
        jet_kw = {'inflow_lr': args.inflow_jet_lr}
        print(f"inflow source: jet strength {args.inflow_jet:g} ({'fixed' if args.fix_inflow_jet else 'fitted'}, "
              f"lr {args.inflow_jet_lr:g}), edge width {flow.inflow_source.width:g}"
              + (f"; first group radius {jet_report['first_group']['radius']:.2f}, "
                 f"height {jet_report['first_group']['height']:.2f}" if 'first_group' in jet_report else ''))
    make_vcorr, vcorr_kw, vcorr_report = None, {}, None
    if args.vcorr_kernels:
        from .correction import LatticeDFRBF, stride_for_kernels
        stride = stride_for_kernels(grid.shape, args.vcorr_kernels)
        make_vcorr = lambda: LatticeDFRBF(grid, stride, args.vcorr_radius, device=device)
        vcorr_kw = dict(correction_lr=args.vcorr_lr, correction_weight=args.vcorr_weight)
        vcorr_report = {**make_vcorr().config(), 'requested_kernels': args.vcorr_kernels, 'lr': args.vcorr_lr,
                        'weight': args.vcorr_weight}
        flow.correction = make_vcorr()
        print(f"correction field v_corr: {vcorr_report['n_kernels']} kernels (lattice stride {stride}, "
              f"radius {args.vcorr_radius:g} spacings), lr {args.vcorr_lr:g}, lambda_c {args.vcorr_weight:g}")

    print(f'window frames {args.start}->{args.start + args.frames}: {window.initial.n} initial particles, '
          f'{len(inflow)} inflow groups ({window.appearance.n} total), '
          f'{sum(len(cameras[t]) for t in window.observed_frames)} camera images; '
          f'missing inflow births: {missing or "none"}'
          + (f' (stand-ins from births {setup.filled_inflow})' if setup.filled_inflow else '')
          + (f'; then {args.predict} predicted frames (missing births {setup.missing_inflow[len(missing):] or "none"})'
             if args.predict else ''))
    report = {'baseline': str(args.baseline), 'data_dir': str(args.data_dir) if args.data_dir else None,
              'start': args.start, 'frames': args.frames, 'split': args.split,
              'grid': shape, 'boundary': args.boundary, 'dt': dt, 'substeps': args.substeps,
              'volume_max': args.volume_max, 'torque_inside_only': args.torque_inside_only,
              'stretch_rate_max': args.stretch_rate_max, 'gamma_clip': args.gamma_clip,
              'max_cfl': args.max_cfl, 'max_substeps': args.max_substeps, 'predict': args.predict,
              'rho_scale': args.rho_scale, 'beta_init': args.beta, 'lr': args.lr, 'epochs': args.epochs,
              'initial_particles': window.initial.n, 'inflow_births': sorted(inflow),
              'missing_inflow_births': missing, 'filled_inflow_births': setup.filled_inflow,
              'init_circulation': args.init_circulation,
              'learn_initial': args.learn_initial, 'initial_factor': args.initial_factor,
              'initial_lr': args.initial_lr, 'initial_decay': args.initial_decay, 'fix_beta': args.fix_beta,
              'beta_prior': args.beta_prior, 'beta_prior_weight': args.beta_prior_weight if args.beta_prior else None,
              'beta_range': args.beta_range, 'nu_init': args.nu, 'fit_nu': args.fit_nu,
              'forcing': args.forcing, 'velocity_correction': vcorr_report, 'inflow_jet': jet_report,
              'appearance_drift': drift_report, 'band': band_report,
              'cameras_per_frame': {t: len(c) for t, c in cameras.items()}}
    args.out.mkdir(parents=True, exist_ok=True)
    if band_saved is not None:
        torch.save(band_saved, args.out / 'band.pt')
    if args.fd_check:
        report['fd_check'] = finite_difference_check(flow, window, dt, observe, eps=args.fd_eps, **kw)
        print('fd check:', json.dumps(report['fd_check']))
    if args.scan:
        lo, hi, count = args.scan
        betas = [lo + (hi - lo) * i / max(int(count) - 1, 1) for i in range(int(count))]
        report['scan'] = scan_beta(flow, window, dt, observe, betas, log=print, **kw)
        finite = [r for r in report['scan'] if r['loss'] is not None]
        if finite:
            best = min(finite, key=lambda r: r['loss'])
            edge = ' (at the edge of the scan)' if best['beta'] in (betas[0], betas[-1]) else ''
            print(f"scan minimum at beta {best['beta']:.4f} (loss {best['loss']:.6f}){edge}; "
                  f"{len(report['scan']) - len(finite)} diverged")
        else:
            print('scan: every beta diverged')
    if args.chain is not None:
        return run_chain_outputs(args, setup, flow, full, observe, initial, kw, report, save_rgb,
                                 make_vcorr=make_vcorr, vcorr_kw={**vcorr_kw, **jet_kw, **drift_kw},
                                 appearance=appearance)
    if drift_report is not None:                 # one segment over the fitted frames; held after them
        appearance.add_segment(args.start, args.start + args.frames)
    torch.cuda.reset_peak_memory_stats()
    history, final = fit_window(flow, window, dt, observe, epochs=args.epochs, lr=args.lr, initial=initial,
                                initial_lr=args.initial_lr, initial_decay=args.initial_decay,
                                train_beta=not args.fix_beta, beta_prior=args.beta_prior,
                                beta_prior_weight=args.beta_prior_weight, beta_range=args.beta_range,
                                appearance_drift=appearance if drift_report is not None else None,
                                log=print, **vcorr_kw, **jet_kw, **drift_kw, **kw)
    if flow.inflow_source is not None:
        finish_jet_report(report['inflow_jet'], flow.inflow_source, full, dt)
    if drift_report is not None:
        torch.save(appearance.state(), args.out / 'appearance_drift.pt')
        drift_report['segments'] = appearance.summary()
    if flow.correction is not None:              # the fitted v_corr (also used for predicted frames)
        torch.save(flow.correction.state(), args.out / 'velocity_correction.pt')
    if initial is not None:                      # roll out and report with the learned initial flow
        with torch.no_grad():
            full = with_initial_circulation(full, initial(full.initial.x))
        torch.save({'u': initial.u.detach().cpu(), 'factor': initial.factor}, args.out / 'initial_flow.pt')
    report.update(history=history, final=final, peak_gpu_memory_gb=torch.cuda.max_memory_allocated() / 2 ** 30)

    # Roll out the fitted and predicted frames at the fitted beta: velocity grids for evaluation,
    # image scores (fitted split and, with --predict, the other split) and a few renders.
    rollout_kw = {k: v for k, v in kw.items() if k != 'checkpoint'}
    with torch.no_grad():
        try:
            _, records, states = window_loss(flow, full, dt, observe, backward=False, keep_states=True,
                                             **rollout_kw)
        except RuntimeError as exc:
            if not args.predict:
                raise
            print(f'prediction rollout failed: {exc}; scoring the fitted window only')
            report['prediction_error'] = str(exc)
            _, records, states = window_loss(flow, window, dt, observe, backward=False, keep_states=True,
                                             **rollout_kw)
        frames = list(range(full.start + 1, full.start + 1 + len(states)))
        report['rollout'] = records
        grids = {t: flow.fields(s)['v'].cpu() for t, s in zip(frames, states)}
        torch.save({'grid_shape': shape, 'h': grid.h, 'origin': origin, 'velocity': grids,
                    'fit_frames': args.frames, 'initial_velocity': flow.fields(full.initial)['v'].cpu()},
                   args.out / 'velocity_grids.pt')
        fit_end = args.start + args.frames
        shown = [full.start + 1, fit_end] + ([frames[-1]] if frames[-1] > fit_end else [])
        for t in shown:
            s, cam = states[t - full.start - 1], cameras[t][0]
            save_rgb(render(cam, appearance_at(appearance, t).view(to_world(s.x))), args.out / f'rendered_{t:03d}.png')
            save_rgb(cam.original_image[:3], args.out / f'observed_{t:03d}.png')
        if args.predict:
            other = 'test' if args.split == 'train' else 'train'
            splits = {args.split: cameras, other: setup.load_cameras(frames, other, args.max_cameras)}
            rolled = {t: s.x for t, s in zip(frames, states)}
            frozen = frozen_positions(full, args.frames, states[args.frames - 1].x)
            report['prediction'] = {split: {
                'rollout': image_scores(rolled, cams, appearance, render, to_world),
                'frozen': image_scores(frozen, cams, appearance, render, to_world),
            } for split, cams in splits.items()}
            for split, sc in report['prediction'].items():
                pred = [t for t in frames if t > fit_end]
                mean = lambda d, key: sum(d[t][key] for t in pred if t in d) / max(sum(t in d for t in pred), 1)
                print(f"{split} views, predicted frames {pred[0] if pred else '-'}-{pred[-1] if pred else '-'}: "
                      f"rollout PSNR {mean(sc['rollout'], 'psnr'):.2f} dB vs frozen {mean(sc['frozen'], 'psnr'):.2f} dB")
    (args.out / 'fit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if args.fit_nu:
        print(f"nu {args.nu:.6f} -> {final['nu']:.6f}")
    print(f"beta {args.beta:.6f} -> {final['beta']:.6f}, loss {history[0]['loss']:.6f} -> {final['loss']:.6f}"
          if history else f"loss {final['loss']:.6f}")
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
