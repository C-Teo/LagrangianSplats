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

beta is global: the flow keeps its value from one window to the next and each window continues
fitting it (unless train_beta is False). Inflow groups enter in the window that contains their
birth frame, in birth order, so the carried state lines up with the full window's appearance.
"""

from __future__ import annotations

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


def fit_chain(flow, full: Window, dt: float, observe, *, window_frames: int, epochs: int, lr: float,
              first_initial=None, correction: str = 'learn', make_correction=None, train_beta: bool = True,
              log=None, **kwargs):
    """Fit start..start+frames of `full` window by window. Returns a dict with

      windows    per window: start, frames, history, final, beta after the fit, and (when an
                 initial or correction flow was trained) 'initial' (the trained module)
      records    the rollout records of every frame, in order
      states     {frame: detached state after the rollout} for every observed frame
      initial    the state the whole rollout started from (window 0's fitted initial state)
      error      None, or the message of the rollout/fit that failed (later windows skipped)

    correction: 'learn' trains make_correction() (an InitialFlow-like module, u starting at
    zero) on top of the carried circulation in windows after the first; 'none' keeps the
    carried circulation and fits only beta there.
    kwargs go to fit_window (initial_lr, initial_decay, beta_prior, beta_range, substeps, ...)."""
    if window_frames < 1:
        raise ValueError('window_frames must be positive')
    if correction not in ('learn', 'none'):
        raise ValueError(f'Unknown correction {correction!r}')
    if correction == 'learn' and make_correction is None:
        raise ValueError("correction='learn' needs make_correction")
    rollout_kw = {k: v for k, v in kwargs.items()
                  if k in ('substeps', 'integrator', 'forcing', 'max_cfl', 'max_substeps')}
    out = {'windows': [], 'records': [], 'states': {}, 'initial': None, 'error': None}
    state = full.initial
    end = full.start + full.frames
    for k, start in enumerate(range(full.start, end, window_frames)):
        window = continue_window(full, state, start, window_frames)
        initial = first_initial if k == 0 else (
            CarriedCirculation(state.gamma, make_correction()) if correction == 'learn' else None)
        trains = train_beta or (initial is not None and initial.u.requires_grad)
        entry = {'start': start, 'frames': window.frames, 'beta_before': flow.beta.item()}
        if log:
            log(f'--- window {start}->{start + window.frames} ({window.initial.n} particles carried, '
                f'{len(window.inflow)} inflow groups)')
        try:
            if trains and epochs > 0:
                history, final = fit_window(flow, window, dt, observe, epochs=epochs, lr=lr, initial=initial,
                                            train_beta=train_beta, log=log, **kwargs)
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
        entry['beta'] = flow.beta.item()
        entry['loss'] = sum(r['image_l1'] for r in records)
        out['windows'].append(entry)
        out['records'] += records
        out['states'].update({t: s for t, s in zip(window.observed_frames, states)})
        state = states[-1]
    return out


def replay_chain(flow, full: Window, dt: float, observe, windows, *, first_initial=None, corrections=None,
                 **kwargs):
    """Re-run a fitted chain without training, from what a --chain fit saves.

    windows: [{'start', 'frames', 'beta'}, ...] as in fit.json; window k is rolled out with its
    fitted beta. Window 0 starts from first_initial (the learned InitialFlow, if any), window k
    from the carried state plus corrections[start] (a module like InitialFlow, if any).
    Returns {'states': {frame: state}, 'initial': state at the first frame, 'records'}; the
    rollout is the one fit_chain ran after each window's fit, so it reproduces fit_chain's states.
    kwargs: rollout options (substeps, integrator, forcing, max_cfl, max_substeps)."""
    rollout_kw = {k: v for k, v in kwargs.items()
                  if k in ('substeps', 'integrator', 'forcing', 'max_cfl', 'max_substeps')}
    corrections = corrections or {}
    out = {'records': [], 'states': {}, 'initial': None}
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
        with torch.no_grad():
            flow.raw_beta.fill_(float(w['beta']) / flow.BETA_SCALE)
            if initial is not None:
                window = with_initial_circulation(window, initial(window.initial.x).detach())
            _, records, states = window_loss(flow, window, dt, observe, backward=False, keep_states=True,
                                             **rollout_kw)
        if k == 0:
            out['initial'] = window.initial.detach()
        out['records'] += records
        out['states'].update({t: s for t, s in zip(window.observed_frames, states)})
        state, expected = states[-1], start + frames
    return out
