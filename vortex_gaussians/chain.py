"""Whole-sequence Stage 2 fits by chaining windows (Plan 2, section 2.1).

A sequence start..start+frames is split into consecutive windows of `window_frames` steps
(the last one may be shorter). Each window is fitted with `fit_window`, then rolled out, and
its final state (positions, circulation, core variances, mass) is carried, detached, into the
next window as its initial state, like Stage 1's prev_frame_velocity_model:

  window 0   initial circulation from `first_initial` (e.g. a learned InitialFlow), or the
             circulation already in the full window's initial state
  window k   the carried circulation, plus (correction='learn') a learned correction
             Gamma_carried + circulation_from_vorticity(x, curl(u)) with u starting at zero and
             the same L2 penalty on u, so the fit stays close to what the dynamics carried

Correction field (Plan 2 section 1.3, make_velocity_correction): each window gets its own v_corr
(e.g. a LatticeDFRBF starting at zero), set as flow.correction and fitted with that window; the
window's rollout then uses it. It is a velocity added to the vortex velocity, unlike the
circulation correction above, which only changes the carried initial state.

beta is global: the flow keeps its value from one window to the next and each window continues
fitting it (unless train_beta is False). So does an inflow source's strength (flow.inflow_source,
an InflowJet); each window entry records the value after its fit.

Time-varying appearance (appearance_drift, an AppearanceDrift the observer renders with): each
window adds a drift segment over its own frames, fitted with that window; earlier segments stay
as fitted, so later windows render the earlier frames unchanged. Inflow groups enter in the window that contains their
birth frame, in birth order, so the carried state lines up with the full window's appearance.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn

from .dynamics import VortexState
from .train_vortex import Window, fit_window, window_loss, with_initial_circulation


def continue_window(full: Window, state: VortexState, start: int, frames: int) -> Window:
    """The window start..start+frames of `full`, beginning from `state` (the particles alive at
    `start`: full's initial particles plus every inflow group born by then, in that order)."""
    if not full.start <= start < full.start + full.frames:
        raise ValueError(f'Window start {start} is outside the sequence {full.start}..{full.start + full.frames}')
    frames = min(frames, full.start + full.frames - start)
    alive = full.initial.n + sum(g.n for b, g in full.inflow.items() if b <= start)
    if state.n != alive:
        raise ValueError(f'The carried state has {state.n} particles; {alive} are alive at frame {start}')
    inflow = {b: g for b, g in full.inflow.items() if start < b <= start + frames}
    n = alive + sum(g.n for g in inflow.values())
    return Window(start, frames, state, inflow, full.appearance.head(n))


class CarriedCirculation(nn.Module):
    """Gamma_0(x) = carried + correction(x): a learnable correction on top of a carried state.

    Exposes the correction's field `u` and `penalty()` so `fit_window` trains it like an
    InitialFlow."""

    def __init__(self, carried: torch.Tensor, correction: nn.Module):
        super().__init__()
        self.register_buffer('carried', carried.detach().clone())
        self.correction = correction

    @property
    def u(self) -> torch.Tensor:
        return self.correction.u

    @property
    def factor(self) -> int:
        return self.correction.factor

    def penalty(self) -> torch.Tensor:
        return self.correction.penalty()

    def velocity(self) -> torch.Tensor:
        return self.correction.velocity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape != self.carried.shape:
            raise ValueError(f'{tuple(x.shape)} positions for {tuple(self.carried.shape)} carried circulations')
        return self.carried + self.correction(x).to(self.carried)


@contextmanager
def use_correction(flow, module):
    """Temporarily set flow.correction (e.g. to evaluate a frame with its window's v_corr)."""
    saved = flow.correction
    flow.correction = module
    try:
        yield flow
    finally:
        flow.correction = saved


def fit_chain(flow, full: Window, dt: float, observe, *, window_frames: int, epochs: int, lr: float,
              first_initial=None, correction: str = 'learn', make_correction=None, train_beta: bool = True,
              make_velocity_correction=None, appearance_drift=None, log=None, **kwargs):
    """Fit start..start+frames of `full` window by window. Returns a dict with

      windows    per window: start, frames, history, final, beta after the fit, and (when an
                 initial or correction flow was trained) 'initial' (the trained module)
      records    the rollout records of every frame, in order
      states     {frame: detached state after the rollout} for every observed frame
      initial    the state the whole rollout started from (window 0's fitted initial state)
      error      None, or the message of the rollout/fit that failed (later windows skipped)
      velocity_corrections  {frame: the v_corr module its rollout used, or None}, including the
                 first frame (window 0's)

    correction: 'learn' trains make_correction() (an InitialFlow-like module, u starting at
    zero) on top of the carried circulation in windows after the first; 'none' keeps the
    carried circulation and fits only beta there.
    make_velocity_correction: optional factory of a fresh v_corr per window (see the module
    doc); each window's module is in windows[k]['velocity_correction']. flow.correction is
    left at the last window's.
    appearance_drift: optional AppearanceDrift (the observer's appearance) with no segments yet;
    each window adds one (see the module doc) and records its summary in windows[k]['appearance_drift'].
    kwargs go to fit_window (initial_lr, initial_decay, beta_prior, beta_range, substeps, ...)."""
    if window_frames < 1:
        raise ValueError('window_frames must be positive')
    if correction not in ('learn', 'none'):
        raise ValueError(f'Unknown correction {correction!r}')
    if correction == 'learn' and make_correction is None:
        raise ValueError("correction='learn' needs make_correction")
    if appearance_drift is not None and appearance_drift.segments:
        raise ValueError('appearance_drift must start without segments')
    rollout_kw = {k: v for k, v in kwargs.items()
                  if k in ('substeps', 'integrator', 'forcing', 'max_cfl', 'max_substeps')}
    out = {'windows': [], 'records': [], 'states': {}, 'initial': None, 'error': None,
           'velocity_corrections': {}}
    state = full.initial
    end = full.start + full.frames
    for k, start in enumerate(range(full.start, end, window_frames)):
        window = continue_window(full, state, start, window_frames)
        initial = first_initial if k == 0 else (
            CarriedCirculation(state.gamma, make_correction()) if correction == 'learn' else None)
        vcorr = make_velocity_correction() if make_velocity_correction is not None else None
        if make_velocity_correction is not None:
            flow.correction = vcorr
        if appearance_drift is not None:
            appearance_drift.add_segment(start, start + window.frames)
        jet = getattr(flow, 'inflow_source', None)
        trains = (train_beta or appearance_drift is not None or (initial is not None and initial.u.requires_grad)
                  or (vcorr is not None and any(q.requires_grad for q in vcorr.parameters()))
                  or (jet is not None and bool(window.inflow) and any(q.requires_grad for q in jet.parameters())))
        entry = {'start': start, 'frames': window.frames, 'beta_before': flow.beta.item()}
        if log:
            log(f'--- window {start}->{start + window.frames} ({window.initial.n} particles carried, '
                f'{len(window.inflow)} inflow groups)')
        try:
            if trains and epochs > 0:
                history, final = fit_window(flow, window, dt, observe, epochs=epochs, lr=lr, initial=initial,
                                            train_beta=train_beta, appearance_drift=appearance_drift, log=log,
                                            **kwargs)
                entry.update(history=history, final=final)
            if initial is not None:
                with torch.no_grad():
                    window = with_initial_circulation(window, initial(window.initial.x).detach())
                entry['initial'] = initial
            with torch.no_grad():
                _, records, states = window_loss(flow, window, dt, observe, backward=False, keep_states=True,
                                                 **rollout_kw)
        except RuntimeError as exc:
            out['error'] = f'window {start}->{start + window.frames}: {exc}'
            if log:
                log(f'chain stopped: {out["error"]}')
            break
        if k == 0:
            out['initial'] = window.initial.detach()
            out['velocity_corrections'][start] = flow.correction
        if vcorr is not None:
            entry['velocity_correction'] = vcorr
        out['velocity_corrections'].update({t: flow.correction for t in window.observed_frames})
        entry['beta'] = flow.beta.item()
        if jet is not None:
            entry['inflow_strength'] = float(jet.strength.detach())
        if appearance_drift is not None:
            entry['appearance_drift'] = appearance_drift.summary()[-1]
        entry['loss'] = sum(r['image_l1'] for r in records)
        out['windows'].append(entry)
        out['records'] += records
        out['states'].update({t: s for t, s in zip(window.observed_frames, states)})
        state = states[-1]
    return out


def replay_chain(flow, full: Window, dt: float, observe, windows, *, first_initial=None, corrections=None,
                 velocity_corrections=None, **kwargs):
    """Re-run a fitted chain without training, from what a --chain fit saves.

    windows: [{'start', 'frames', 'beta'}, ...] as in fit.json; window k is rolled out with its
    fitted beta (and, with flow.inflow_source set, its fitted 'inflow_strength'). Window 0 starts from first_initial (the learned InitialFlow, if any), window k
    from the carried state plus corrections[start] (a module like InitialFlow, if any).
    velocity_corrections: {start: v_corr module} per window; when given, each window is rolled
    out with flow.correction set to its module (None if absent), as fit_chain did.
    Returns {'states': {frame: state}, 'initial': state at the first frame, 'records',
    'velocity_corrections': {frame: module}}; the
    rollout is the one fit_chain ran after each window's fit, so it reproduces fit_chain's states.
    A fitted appearance drift needs no replay: it changes no dynamics, and an observer built with
    the saved drift (AppearanceDrift.from_state) renders every frame as the fit did.
    kwargs: rollout options (substeps, integrator, forcing, max_cfl, max_substeps)."""
    rollout_kw = {k: v for k, v in kwargs.items()
                  if k in ('substeps', 'integrator', 'forcing', 'max_cfl', 'max_substeps')}
    corrections = corrections or {}
    out = {'records': [], 'states': {}, 'initial': None, 'velocity_corrections': {}}
    state, expected = full.initial, full.start
    for k, w in enumerate(windows):
        start, frames = int(w['start']), int(w['frames'])
        if start != expected:
            raise ValueError(f'Window {k} starts at {start}; the previous window ended at {expected}')
        window = continue_window(full, state, start, frames)
        if window.frames != frames:
            raise ValueError(f'Window {start}->{start + frames} runs past the sequence end')
        initial = first_initial if k == 0 else (
            CarriedCirculation(state.gamma, corrections[start]) if start in corrections else None)
        if velocity_corrections is not None:
            flow.correction = velocity_corrections.get(start)
        jet = getattr(flow, 'inflow_source', None)
        if (jet is None) != ('inflow_strength' not in w):
            raise ValueError(f'Window {start}: the fit ' + ('used' if jet is None else 'did not use')
                             + ' an inflow source, but flow.inflow_source is ' + ('unset' if jet is None else 'set'))
        with torch.no_grad():
            flow.raw_beta.fill_(float(w['beta']) / flow.BETA_SCALE)
            if jet is not None:
                jet.strength.fill_(float(w['inflow_strength']))
            if initial is not None:
                window = with_initial_circulation(window, initial(window.initial.x).detach())
            _, records, states = window_loss(flow, window, dt, observe, backward=False, keep_states=True,
                                             **rollout_kw)
        if k == 0:
            out['initial'] = window.initial.detach()
            out['velocity_corrections'][start] = flow.correction
        out['velocity_corrections'].update({t: flow.correction for t in window.observed_frames})
        out['records'] += records
        out['states'].update({t: s for t, s in zip(window.observed_frames, states)})
        state, expected = states[-1], start + frames
    return out
