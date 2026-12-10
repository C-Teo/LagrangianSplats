"""Time-varying appearance for Stage 2 (technical report, Section 22, fix 3).

Stage 2 renders every frame with the Gaussians' frame-0 (or birth-frame) appearance from
Stage 1, so the only way it can explain smoke that fades or spreads is to move the Gaussians.
AppearanceDrift lets each Gaussian's opacity and size change slowly over time instead:

  raw opacity_i(t)   = o_i + d_i,0(t)          (logit)
  raw log-scale_i(t) = s_i + d_i,1:4(t)        (one per local axis; rotation and colour stay fixed)

  d_i(t) = sum over segments k = [a_k, e_k] of  rate_k,i * overlap([max(a_k, b_i), min(e_k, t)])

b_i is the Gaussian's birth frame. Each segment is one fitted window with its own rates
([N, 4], raw units per frame, starting at zero), so the drift is piecewise linear in time and
continuous. Only the newest segment is trainable: a chained fit adds one per window and
earlier windows keep what they fitted. After the last segment's end the appearance stays at
its end value. The fit adds weight * mean(rate^2) over the Gaussians alive in the segment
(penalty()), so the drift only absorbs what the motion cannot explain.

Rendering only: the vortex dynamics (particle mass, volume, buoyancy) keep using the Stage 1
appearance, so the drift changes no velocity directly.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .train_vortex import Appearance, Window, appearance_at  # noqa: F401  (re-exported)

COMPONENTS = 4          # opacity logit, then log scale on each of the three local axes


def birth_frames(window: Window) -> torch.Tensor:
    """Birth frame of every particle of `window`, in state order (initial particles at the
    window start, then each inflow group in birth order). [N] float64 on the CPU."""
    parts = [torch.full((window.initial.n,), float(window.start), dtype=torch.float64)]
    parts += [torch.full((window.inflow[b].n,), float(b), dtype=torch.float64) for b in sorted(window.inflow)]
    return torch.cat(parts)


class AppearanceDrift(nn.Module):
    """Piecewise-linear drift of opacity and scale on top of a fixed base Appearance.

    Duck-types the parts of Appearance that the trainer uses through `at(frame)`, which
    returns the Appearance to render at that frame; image_observer, image_scores and the saved
    renders call it when it is present."""

    def __init__(self, base: Appearance, births: torch.Tensor):
        super().__init__()
        births = torch.as_tensor(births)
        if births.shape != (base.n,):
            raise ValueError(f'{tuple(births.shape)} birth frames for {base.n} Gaussians')
        if not torch.isfinite(births).all():
            raise ValueError('Birth frames must be finite')
        self.base = base
        ref = base.opacity
        self.register_buffer('births', births.to(device=ref.device, dtype=ref.dtype), persistent=False)
        self.segments: list[tuple[int, int]] = []
        self.rates = nn.ParameterList()

    @classmethod
    def for_window(cls, window: Window) -> 'AppearanceDrift':
        return cls(window.appearance, birth_frames(window))

    @property
    def n(self) -> int:
        return self.base.n

    @property
    def sh_degree(self) -> int:
        return self.base.sh_degree

    # ---- segments ---------------------------------------------------------------------------

    def add_segment(self, start: int, end: int) -> nn.Parameter:
        """A new trainable segment [start, end] with zero rates; earlier segments are frozen."""
        start, end = int(start), int(end)
        if end <= start:
            raise ValueError(f'Segment {start}->{end} must have end > start')
        if self.segments and start < self.segments[-1][1]:
            raise ValueError(f'Segment {start}->{end} overlaps the previous one ending at {self.segments[-1][1]}')
        for rate in self.rates:
            rate.requires_grad_(False)
        rate = nn.Parameter(torch.zeros((self.n, COMPONENTS), device=self.births.device, dtype=self.births.dtype))
        self.rates.append(rate)
        self.segments.append((start, end))
        return rate

    def trainable(self) -> list[nn.Parameter]:
        return [r for r in self.rates if r.requires_grad]

    def _durations(self, k: int, frame: float) -> torch.Tensor:
        a, e = self.segments[k]
        upto = min(float(frame), float(e))
        return (upto - torch.clamp(self.births, min=float(a))).clamp(min=0)

    def offsets(self, frame) -> torch.Tensor:
        """d(frame): [N, 4] raw offsets (opacity logit, log scale x3)."""
        total = torch.zeros((self.n, COMPONENTS), device=self.births.device, dtype=self.births.dtype)
        for k, rate in enumerate(self.rates):
            total = total + rate * self._durations(k, frame)[:, None]
        return total

    def at(self, frame) -> Appearance:
        """The appearance to render at `frame` (all N Gaussians; view() takes the first len(x))."""
        b, d = self.base, self.offsets(frame)
        return Appearance(b.features_dc, b.features_rest, b.opacity + d[:, :1].to(b.opacity),
                          b.scaling + d[:, 1:].to(b.scaling), b.rotation, sh_degree=b.sh_degree)

    def view(self, xyz):
        raise TypeError('AppearanceDrift depends on the frame: use at(frame).view(xyz)')

    # ---- penalty and reporting --------------------------------------------------------------

    def alive(self, k: int = -1) -> torch.Tensor:
        """Mask of the Gaussians born before segment k ends (the ones it can change)."""
        return self.births < self.segments[k][1]

    def penalty(self) -> torch.Tensor:
        """mean(rate^2) of the newest segment over the Gaussians alive in it (0 without segments)."""
        if not self.rates:
            return self.births.new_zeros(())
        rate = self.rates[-1][self.alive()]
        return rate.square().mean() if rate.numel() else self.births.new_zeros(())

    def summary(self) -> list[dict]:
        """Per segment: its frames and the rms opacity and log-scale rates of its live Gaussians."""
        rows = []
        for k, ((a, e), rate) in enumerate(zip(self.segments, self.rates)):
            r = rate.detach()[self.alive(k)]
            rows.append({'start': a, 'end': e, 'gaussians': int(r.shape[0]),
                         'opacity_rate_rms': float(r[:, 0].square().mean().sqrt()) if r.numel() else 0.0,
                         'scale_rate_rms': float(r[:, 1:].square().mean().sqrt()) if r.numel() else 0.0})
        return rows

    # ---- saving -----------------------------------------------------------------------------

    def state(self) -> dict:
        return {'births': self.births.detach().cpu(), 'segments': list(self.segments),
                'rates': [r.detach().cpu() for r in self.rates]}

    @classmethod
    def from_state(cls, state: dict, base: Appearance) -> 'AppearanceDrift':
        """Rebuild a saved drift (all segments frozen) on top of the same base appearance."""
        drift = cls(base, state['births'])
        if len(state['segments']) != len(state['rates']):
            raise ValueError('Saved drift has mismatched segments and rates')
        for (a, e), rate in zip(state['segments'], state['rates']):
            if tuple(rate.shape) != (base.n, COMPONENTS):
                raise ValueError(f'Saved rates {tuple(rate.shape)} for {base.n} Gaussians')
            p = drift.add_segment(a, e)
            with torch.no_grad():
                p.copy_(rate.to(p))
        for rate in drift.rates:
            rate.requires_grad_(False)
        return drift
