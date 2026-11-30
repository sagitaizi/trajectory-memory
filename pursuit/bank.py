"""The motion bank (D7): gated pair detectors read the target's speed from the events in a window
on the localiser's position, one group per direction and speed, read out as the slowest velocity
the firing groups agree on.

A detector's partner pixel lies `PAIR_PX` back along its direction; the partner's event, delayed
by distance / speed, opens a gate `GATE_MS` wide, and only an event at the detector's own pixel
inside it fires the detector. Spikes are counted event by event, as a 2 ms gate is finer than
the loop's step.
"""
from __future__ import annotations

import numpy as np
import torch

N_DIRECTIONS, N_SPEEDS, SPEED_RANGE = 16, 15, (50.0, 1600.0)
PAIR_PX, SITE_PX, RADIUS_PX = 4, 4, 60
NOW_MS, GATE_MS, MIN_EVENTS = 10.0, 2.0, 50
FAN = 0.3


def _vertex(lo, mid, hi) -> float:
    curve = lo - 2 * mid + hi
    return 0.0 if curve >= 0 else float(np.clip(0.5 * (lo - hi) / curve, -0.5, 0.5))


def _peak_speed(row, speeds) -> float:
    """A parabola in log speed through a direction's strongest group and its two neighbours."""
    j = int(np.argmax(row))
    shift = _vertex(row[j - 1], row[j], row[j + 1]) if 0 < j < len(row) - 1 else 0.0
    return float(speeds[j] * np.exp(shift * np.log(speeds[1] / speeds[0])))


def read_normal(a, directions, speeds, fan: float = FAN) -> np.ndarray:
    """Group activity (directions x speeds) -> the slowest velocity the firing groups agree on.

    A straight edge fires every direction within 90 degrees of its normal, each at normal speed /
    cos(angle to the normal), so 1 / speed is linear in the direction's unit vector: fitted over
    the directions reaching `fan` of the strongest (weighted by their counts), it gives the normal
    velocity, capped at the slowest of their speeds. NaN unless two directions fire."""
    a = np.asarray(a, dtype=float)
    if not np.isfinite(a).all() or a.max() <= 0:
        return np.full(2, np.nan)
    w = a.max(1)
    ks = np.flatnonzero(w >= fan * w.max())
    if len(ks) < 2:
        return np.full(2, np.nan)
    s = np.array([_peak_speed(a[k], speeds) for k in ks])
    unit = np.stack([np.cos(directions[ks]), np.sin(directions[ks])], 1)
    m, *_ = np.linalg.lstsq(unit * w[ks, None], w[ks] / s, rcond=None)
    if not m @ m > 0:
        return np.full(2, np.nan)
    v = m / (m @ m)
    return v * min(1.0, s.min() / np.hypot(*v))


class MotionBank:
    """One gated neuron per site (every `site_px` in the window), polarity, direction and speed."""

    def __init__(self, n_directions: int = N_DIRECTIONS, n_speeds: int = N_SPEEDS, speed_range=SPEED_RANGE,
                 radius_px: int = RADIUS_PX, site_px: int = SITE_PX, pair_px: int = PAIR_PX,
                 now_ms: float = NOW_MS, gate_ms: float = GATE_MS, min_events: int = MIN_EVENTS):
        self.directions = np.arange(n_directions) * 2 * np.pi / n_directions
        lo, hi = speed_range
        self.speeds = lo * (hi / lo) ** (np.arange(n_speeds) / (n_speeds - 1))
        unit = np.stack([np.cos(self.directions), np.sin(self.directions)], 1)
        self.offsets = np.round(pair_px * unit).astype(int)
        self.delays_us = np.round(np.hypot(*self.offsets.T)[:, None] / self.speeds[None, :] * 1e6).astype(np.int64)
        self.radius_px, self.site_px, self.min_events = radius_px, site_px, min_events
        self.now_us, self.gate_us = int(round(now_ms * 1e3)), int(round(gate_ms * 1e3))
        self.history_us = self.now_us + int(self.delays_us.max()) + self.gate_us
        self.size = 2 * radius_px + 1

    @property
    def n_neurons(self) -> int:
        k = np.arange(-(self.radius_px // self.site_px), self.radius_px // self.site_px + 1) * self.site_px
        sites = int(np.sum(k[:, None] ** 2 + k[None, :] ** 2 <= self.radius_px ** 2))
        return sites * 2 * self.delays_us.size

    def counts(self, x, y, t_us, p) -> np.ndarray:
        """Opponent spike counts (directions x speeds) of the events (window pixels, time in us
        before the step's end, polarity 0/1): each group's spikes in the last `now_ms`, minus the
        opposite direction's."""
        x, y, p = (torch.as_tensor(np.asarray(c, dtype=np.int64)) for c in (x, y, p))
        t = torch.as_tensor(np.asarray(t_us, dtype=np.int64)) + self.history_us
        span = self.history_us + 1
        keys, _ = torch.sort(((p * self.size + y) * self.size + x) * span + t)
        r = self.radius_px
        own = (t >= self.history_us - self.now_us) & ((x - r) % self.site_px == 0) & ((y - r) % self.site_px == 0)
        ox, oy, po, to = x[own], y[own], p[own], t[own]
        offsets, delays = torch.as_tensor(self.offsets), torch.as_tensor(self.delays_us)
        half = self.gate_us // 2
        out = torch.zeros(delays.shape, dtype=torch.int64)
        for sign in (1, -1):
            qx = ox[:, None] - sign * offsets[None, :, 0]                    # (own events, directions)
            qy = oy[:, None] - sign * offsets[None, :, 1]
            inside = (qx >= 0) & (qx < self.size) & (qy >= 0) & (qy < self.size)
            pixel = ((po[:, None] * self.size + qy) * self.size + qx) * span
            start = to[:, None, None] - delays[None] - half                 # (own events, directions, speeds)
            lo = pixel[:, :, None] + start.clamp(min=0)
            hi = pixel[:, :, None] + (start + self.gate_us).clamp(min=0)
            fired = (torch.searchsorted(keys, hi) > torch.searchsorted(keys, lo)) & inside[:, :, None]
            out += sign * fired.sum(0)
        return out.numpy()

    def speed(self, events, centre, end_us: int) -> np.ndarray:
        """The target's velocity, px/s, from the events (structured, timestamps in us) before
        `end_us` within the window on `centre` (px). NaN when unread."""
        ts = events["timestamp"]
        lo, hi = np.searchsorted(ts, end_us - self.history_us), np.searchsorted(ts, end_us)
        return self._read(events[lo:hi], centre, end_us)

    def _read(self, e, centre, end_us) -> np.ndarray:
        if not np.isfinite(centre).all():
            return np.full(2, np.nan)
        r = self.radius_px
        x0, y0 = np.round(centre).astype(int) - r
        ex, ey = e["x"].astype(np.int64) - x0, e["y"].astype(np.int64) - y0
        near = (ex - r) ** 2 + (ey - r) ** 2 <= r ** 2
        if near.sum() < self.min_events:
            return np.full(2, np.nan)
        t = e["timestamp"][near].astype(np.int64) - end_us
        return read_normal(self.counts(ex[near], ey[near], t, e["polarity"][near]), self.directions, self.speeds)

    def per_step(self, events, txy, dt_s: float, offset_s: float = 0.0) -> np.ndarray:
        """(N, 2) one reading per localiser step (rows of t, x, y; t the step's centre), from the
        events up to the step's end. `offset_s` is added to the steps' times to reach the events'."""
        ts = events["timestamp"]
        ends = np.round((np.asarray(txy)[:, 0] + offset_s + dt_s / 2) * 1e6).astype(np.int64)
        lo, hi = np.searchsorted(ts, ends - self.history_us), np.searchsorted(ts, ends)
        return np.array([self._read(events[a:b], c, end) for a, b, c, end in zip(lo, hi, np.asarray(txy)[:, 1:], ends)])
