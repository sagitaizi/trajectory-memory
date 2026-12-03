"""What the eye did, in the units pursuit studies use."""
from __future__ import annotations

import numpy as np


def _fundamental(t, v, period_s: float) -> complex:
    """The complex amplitude of `v` at the period, with an offset taken out."""
    w = 2.0 * np.pi * t / period_s
    c, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(t), np.cos(w), np.sin(w)]), v, rcond=None)
    return complex(c[1], c[2])


def gain_lag(t, eye_velocity, target_velocity, period_s: float) -> tuple[float, float]:
    """Gain and lag (s, positive = the eye is behind) of eye velocity against target
    velocity along the target's main direction, at the motion's period."""
    ok = np.isfinite(eye_velocity).all(axis=1) & np.isfinite(target_velocity).all(axis=1)
    t, eye, target = np.asarray(t)[ok], eye_velocity[ok], target_velocity[ok]
    _, vecs = np.linalg.eigh(np.cov(target.T))
    ratio = _fundamental(t, eye @ vecs[:, -1], period_s) / _fundamental(t, target @ vecs[:, -1], period_s)
    return abs(ratio), float(np.angle(ratio)) * period_s / (2.0 * np.pi)
