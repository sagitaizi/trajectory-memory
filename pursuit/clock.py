"""The clock memory: spiking clocks that fall into step with the target, and a learned map from
a clock's phase to the target's velocity, scaled by the clock's swing. The swing fades while the
target is hidden; when it comes back, each clock is lifted to its swing before the gap until its
own swing has grown back, so only the gap's fade is undone.

Everything it is shown is one visual delay old, so it pairs late velocity with late phase, and
`velocity(ahead_s)` reads the map that far ahead. Each clock is judged by how well its read-ahead
one delay earlier matches what then arrives; the best is chosen, and it moves the eye only while
it does better than assuming the target kept its speed. Until then the reaction alone moves the
eye. Adapted from the MCSoC memory
(`trajmem.snn_phasemap`).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch

from trajmem.lmu import SpikingLmu, build_dynamics
from trajmem.phasemap import _Axis
from trajmem.snn_phasemap import lif_rates

from .eye import VISUAL_DELAY_S
from .oscillator import PERIODS_S, TWO_PI, OscillatorBank


class ClockMemory:
    """PursuitMemory. `map` (clocks, 2, cells) is learned by PES."""

    def __init__(self, dt_s: float, periods_s=PERIODS_S, damping_cycles: float | None = 1.0, n_clock: int = 3000,
                 n_ring: int = 400, eta: float = 0.02, eta_start: float = 0.3, eta_tau_s: float = 2.0,
                 lag_s: float = 0.0, check_ahead_s: float = VISUAL_DELAY_S, check_tau_s: float = 1.0, seed: int = 1):
        self.dt_s = dt_s
        self.eta, self.eta_start, self.eta_tau_s = eta, eta_start, eta_tau_s
        self.lag_s = lag_s                              # lags in the chain other than the visual delay
        self.check_ahead_s, self.check_steps = check_ahead_s, max(1, int(round(check_ahead_s / dt_s)))
        self.check_alpha = min(1.0, dt_s / check_tau_s)
        self.clocks = OscillatorBank(dt_s, periods_s, damping_cycles, n=n_clock, seed=seed)
        ring = build_dynamics(n_ring, 2, 1.2, lambda s: [0.0, 0.0], in_dims=2, tau_syn=0.01, seed=seed + 1)
        self.ring, self.n_ring = SpikingLmu(ring, dt_s), n_ring
        self.reset()

    def reset(self) -> None:
        B = len(self.clocks.periods_s)
        self.learned_s = 0.0
        self.clocks.reset()
        self.axis, self.ring_state = _Axis(self.dt_s), self.ring.init_state(B)
        self.map = torch.zeros(B, 2, self.n_ring)
        self.best = None
        self.kept, self.lift, self.seen = np.zeros(B), np.zeros(B), False
        self.predicted, self.held = np.full(B, np.nan), np.nan
        self.made = deque()                             # (each clock's read-ahead, velocity seen) per step

    def observe(self, position, velocity) -> None:
        self.clocks.step(self.axis.drive(np.asarray(position, dtype=float)))
        self._lift_after_gap()
        swing = torch.tensor(self._size(self.clocks.swing), dtype=torch.float32)
        phase = torch.tensor(self.clocks.phase, dtype=torch.float32)
        with torch.no_grad():
            act, self.ring_state = self.ring.step(torch.stack([phase.cos(), phase.sin()], 1), self.ring_state)
            cells = act / 100.0
            if np.isfinite(velocity).all():
                self._learn(torch.tensor(velocity, dtype=torch.float32), cells * swing[:, None],
                            power=(cells * cells).sum(1, keepdim=True) + 1e-3)
        self._check(np.asarray(velocity, dtype=float))
        self._choose()

    def _lift_after_gap(self) -> None:
        if self.clocks.driven:
            swing = self.clocks.swing
            if not self.seen:
                self.lift = self.kept.copy()
            self.lift = np.where(swing >= self.lift, 0.0, self.lift)
            self.kept = np.maximum(swing, self.lift)
        self.seen = self.clocks.driven

    def _size(self, swing) -> np.ndarray:
        return np.maximum(swing, self.lift) if self.clocks.driven else swing

    def _check(self, velocity) -> None:
        """How well each clock read one delay ahead, and how well keeping the speed then seen did."""
        if len(self.made) == self.check_steps:
            ahead, seen = self.made.popleft()
            if np.isfinite(velocity).all() and np.isfinite(seen).all():
                a = self.check_alpha
                self.predicted = self._smoothed(self.predicted, torch.tensor(velocity - ahead, dtype=torch.float32), a)
                self.held = float(self._smoothed(np.array([self.held]),
                                                 torch.tensor(velocity - seen, dtype=torch.float32)[None], a)[0])
        self.made.append((self._ahead(self.check_ahead_s), velocity))

    def _learn(self, target, cells, power) -> None:
        err = target - torch.einsum("bcn,bn->bc", self.map, cells)
        eta = max(self.eta, self.eta_start * np.exp(-self.learned_s / self.eta_tau_s))
        self.map += eta * (err / power)[:, :, None] * cells[:, None, :]
        self.learned_s += self.dt_s

    @staticmethod
    def _smoothed(level, err, alpha) -> np.ndarray:
        e = err.norm(dim=1).numpy()
        return np.where(np.isnan(level), e, level + alpha * (e - level))

    def _choose(self) -> None:
        """The clock that reads ahead best."""
        if np.isfinite(self.predicted).any():
            self.best = int(np.nanargmin(self.predicted))

    def velocity(self, ahead_s: float) -> np.ndarray:
        if not self._predicts():
            return np.full(2, np.nan)
        return self._ahead(ahead_s)[self.best]

    def _predicts(self) -> bool:
        """The chosen clock reads ahead better than keeping the speed would."""
        return self.best is not None and bool(self.predicted[self.best] < self.held)

    def _ahead(self, ahead_s: float) -> np.ndarray:
        """(clocks, 2): each clock's map read where the clock will be `ahead_s` from now."""
        w = self.ring.w
        xy = self.clocks.ahead(ahead_s + self.lag_s)
        swing = np.hypot(*xy.T)
        unit = torch.tensor(xy / np.maximum(swing, 1e-6)[:, None], dtype=torch.float32)
        with torch.no_grad():
            tuning = lif_rates(unit @ w.scaled_encoders.T + w.bias)
            return self._size(swing)[:, None] * torch.einsum("bcn,bn->bc", self.map, tuning / 100.0).numpy()

    def period(self) -> float:
        return np.nan if self.best is None else float(TWO_PI / self.clocks.omega[self.best])
