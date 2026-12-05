"""The simulated eye: the visual delay, the reaction to slip, and the gaze it moves.

Works in any one image unit; the loop uses pixels.
"""
from __future__ import annotations

from collections import deque

import numpy as np

VISUAL_DELAY_S = 0.1
# The strongest reaction that does not overshoot at a 100 ms delay (gain x delay = 1/e),
# until the eye's measured first response gives the number.
REACTION_GAIN = 1.0 / (np.e * VISUAL_DELAY_S)
# Catch-up saccades, de Brouwer et al. 2002: none while the eye would cross the target within
# 40-180 ms; otherwise a jump ~125 ms later.
CATCH_UP_LATENCY_S = 0.125
CROSSING_WINDOW_S = (0.04, 0.18)
# Set on the development runs: jumps only for errors above smooth following's own 90th percentile;
# a pull that clears what a jump leaves without moving the eye's speed.
CATCH_UP_MIN_ERROR = 60.0  # px
PULL = 0.5  # eye acceleration per px of position error, 1/s^2


class Delay:
    """What went in `delay_s` ago; NaN until then."""

    def __init__(self, delay_s: float, dt_s: float):
        self.steps = round(delay_s / dt_s)
        if abs(self.steps * dt_s - delay_s) > 1e-9:
            raise ValueError(f"a delay of {delay_s} s is not a whole number of {dt_s} s steps")
        self.held = deque()

    def step(self, x) -> np.ndarray:
        self.held.append(np.array(x, dtype=float))
        if len(self.held) <= self.steps:
            return np.full_like(self.held[-1], np.nan)
        return self.held.popleft()


class Reaction:
    """Eye acceleration in proportion to the (late) retinal slip, plus a weak pull in proportion
    to the position error. With nothing seen it lets go of its speed at the rate it takes hold."""

    def __init__(self, dt_s: float, gain: float = REACTION_GAIN, pull: float = 0.0):
        self.dt_s, self.gain, self.pull = dt_s, gain, pull
        self.speed = np.zeros(2)

    def step(self, slip, error=None) -> np.ndarray:
        if np.isfinite(slip).all():
            self.speed = self.speed + self.gain * np.asarray(slip) * self.dt_s
        else:
            self.speed = self.speed * np.exp(-self.gain * self.dt_s)
        if self.pull and error is not None and np.isfinite(error).all():
            self.speed = self.speed + self.pull * np.asarray(error) * self.dt_s
        return self.speed


class Eye:
    """A gaze point that moves at the commanded speed at once, and jumps."""

    def __init__(self, dt_s: float, gaze):
        self.dt_s, self.gaze = dt_s, np.array(gaze, dtype=float)
        self.jumped = np.zeros(2)

    def step(self, velocity) -> None:
        self.gaze = self.gaze + np.asarray(velocity) * self.dt_s

    def jump(self, by) -> None:
        self.gaze = self.gaze + by
        self.jumped = self.jumped + by


def crossing_time(error, slip) -> float:
    """When the eye reaches the target along the error at the present slip; inf if never."""
    closing = -float(np.dot(error, slip))
    return float(np.dot(error, error)) / closing if closing > 0 else np.inf


class CatchUp:
    """Says when a catch-up saccade is due: one latency after the error stops closing within
    the crossing window. Errors under `min_error` and unseen targets trigger nothing."""

    def __init__(self, dt_s: float, min_error: float, latency_s: float = CATCH_UP_LATENCY_S,
                 window_s=CROSSING_WINDOW_S):
        self.min_error, self.window_s = min_error, window_s
        self.latency, self.waiting = round(latency_s / dt_s), None

    def step(self, error, slip) -> bool:
        if self.waiting is not None:
            self.waiting -= 1
            if self.waiting > 0:
                return False
            self.waiting = None
            return True
        if not (np.isfinite(error).all() and np.isfinite(slip).all()) or np.linalg.norm(error) < self.min_error:
            return False
        if self.window_s[0] <= crossing_time(error, slip) <= self.window_s[1]:
            return False
        self.waiting = self.latency
        return False
