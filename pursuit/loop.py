"""The closed eye loop: target positions in, gaze out, with the memory and the reaction between."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .eye import CATCH_UP_MIN_ERROR, PULL, REACTION_GAIN, VISUAL_DELAY_S, CatchUp, Delay, Eye, Reaction
from .velocity import SMOOTHING_S, Rate, Smooth


@runtime_checkable
class PursuitMemory(Protocol):
    def reset(self) -> None: ...
    def observe(self, position, velocity) -> None: ...   # the rebuilt target, one delay old; NaN = unseen
    def velocity(self, ahead_s: float): ...              # eye velocity for `ahead_s` after what was last seen; NaN = none yet
    def period(self) -> float: ...                       # the remembered period, s; NaN = none yet


@dataclass
class PursuitTrace:
    """One run, step by step, in the units of the positions (pixels, seconds)."""
    t: np.ndarray                  # step centres, s
    target: np.ndarray             # (N, 2) where the target was, hidden or not; NaN = localiser saw nothing
    target_velocity: np.ndarray    # (N, 2) its raw rate of change
    gaze: np.ndarray               # (N, 2)
    eye_velocity: np.ndarray       # (N, 2) = memory + reaction; the jumps are not in it
    memory_velocity: np.ndarray    # (N, 2)
    reaction_velocity: np.ndarray  # (N, 2)
    period: np.ndarray             # (N,) the memory's, s; NaN = none
    jumps: np.ndarray              # (N, 2) catch-up saccades, made before the step's smooth move
    delay_s: float
    blank: tuple | None = None     # (t0, t1) where the target was hidden


def follow(memory, txy, dt_s: float, delay_s: float = VISUAL_DELAY_S, reaction_gain: float = REACTION_GAIN,
           smoothing_s: float = SMOOTHING_S, blank=None, speed=None,
           jump_min_error: float | None = CATCH_UP_MIN_ERROR, pull: float = PULL) -> PursuitTrace:
    """Follow the target positions `txy` (N rows of t, x, y, one per `dt_s`) with the eye.
    `memory` None is the reaction alone. `blank` = (t0, t1) hides the target then. `speed` (N, 2),
    the target's velocity read from the events (the motion bank), is the memory's input in place
    of slip + eye speed: one delay late, unsmoothed. The reaction keeps the slip.
    Catch-up saccades land where the seen target will be, carried forward by `speed` if given;
    the eye knows its own jumps, so they move nothing else. `jump_min_error` None turns them off. `pull` draws the eye's speed towards
    the position error, as the reaction does towards the slip."""
    txy = np.asarray(txy, dtype=float)
    seen = txy[:, 1:].copy()
    if speed is not None:
        speed = np.array(speed, dtype=float)
        if speed.shape != seen.shape:
            raise ValueError(f"speed has shape {speed.shape}; one reading per step needs {seen.shape}")
    if blank is not None:
        hidden = (txy[:, 0] >= blank[0]) & (txy[:, 0] < blank[1])
        seen[hidden] = np.nan
        if speed is not None:
            speed[hidden] = np.nan
    if memory is not None:
        memory.reset()
    visible = seen[np.isfinite(seen).all(axis=1)]
    eye = Eye(dt_s, visible[0] if len(visible) else np.zeros(2))
    late_retina, late_gaze, late_speed = Delay(delay_s, dt_s), Delay(delay_s, dt_s), Delay(delay_s, dt_s)
    late_jumped = Delay(delay_s, dt_s)
    slip_rate, gaze_rate = Rate(dt_s), Rate(dt_s)
    smooth, reaction = Smooth(dt_s, smoothing_s), Reaction(dt_s, reaction_gain, pull)
    catch_up = None if jump_min_error is None else CatchUp(dt_s, jump_min_error)
    smooth_slip, smooth_target = Smooth(dt_s, smoothing_s), Smooth(dt_s, smoothing_s)
    gaze, drives, reactions, period, jumps = [], [], [], [], []
    for i, p in enumerate(seen):
        gaze.append(eye.gaze)
        retina, gaze_copy = late_retina.step(p - eye.gaze), late_gaze.step(eye.gaze)
        jumped_copy = late_jumped.step(eye.jumped)
        slip, eye_copy = slip_rate.step(retina + jumped_copy), gaze_rate.step(gaze_copy - jumped_copy)
        bank = None if speed is None else late_speed.step(speed[i])
        drive = np.zeros(2)
        if memory is not None:
            target_speed = smooth.step(slip + eye_copy) if bank is None else bank
            memory.observe(retina + gaze_copy, target_speed)
            v = np.asarray(memory.velocity(delay_s), dtype=float)
            if np.isfinite(v).all():
                drive = v
        period.append(np.nan if memory is None else memory.period())
        react = reaction.step(slip, retina + jumped_copy - eye.jumped)
        jump = np.zeros(2)
        if catch_up is not None:
            slip_now, target_velocity = smooth_slip.step(slip), smooth_target.step(slip + eye_copy)
            if bank is not None:
                target_velocity = bank
            if catch_up.step(retina + jumped_copy - eye.jumped, slip_now):
                landing = retina + gaze_copy + target_velocity * delay_s
                if np.isfinite(landing).all():
                    jump = landing - eye.gaze
                    eye.jump(jump)
        jumps.append(jump)
        eye.step(drive + react)
        drives.append(drive)
        reactions.append(react)
    drives, reactions = np.array(drives), np.array(reactions)
    velocity = drives + reactions
    return PursuitTrace(t=txy[:, 0], target=txy[:, 1:], target_velocity=np.gradient(txy[:, 1:], dt_s, axis=0),
                        gaze=np.array(gaze), eye_velocity=velocity, memory_velocity=drives,
                        reaction_velocity=reactions, period=np.array(period, dtype=float), jumps=np.array(jumps),
                        delay_s=delay_s, blank=blank)
