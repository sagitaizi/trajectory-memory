import numpy as np
import pytest

from pursuit.eye import CATCH_UP_MIN_ERROR, VISUAL_DELAY_S
from pursuit.loop import PursuitMemory, follow

DT, D = 0.005, round(VISUAL_DELAY_S / 0.005)
CENTRE, SWING, PERIOD = np.array([320.0, 240.0]), np.array([200.0, 30.0]), 1.5
W = 2 * np.pi / PERIOD


def truth(t):
    return CENTRE + SWING * np.sin(W * np.asarray(t)[..., None])


def true_velocity(t):
    return SWING * W * np.cos(W * np.asarray(t)[..., None])


def a_swing(duration_s=9.0):
    t = np.arange(0, duration_s, DT) + DT / 2
    return np.column_stack([t, truth(t)])


class TrueVelocity:
    """A perfect memory: knows the motion, and that what it sees is one delay old."""

    def __init__(self, reads_ahead=True):
        self.reads_ahead = reads_ahead
        self.reset()

    def reset(self):
        self.n, self.seen = 0, []

    def observe(self, position, velocity):
        self.n += 1
        self.seen.append((position, velocity))

    def velocity(self, ahead_s):
        # the eye moves from this step's centre to the next: the speed midway
        t_seen = self.n * DT - VISUAL_DELAY_S
        return true_velocity(t_seen + (ahead_s if self.reads_ahead else 0.0))

    def period(self):
        return PERIOD


class Silent(TrueVelocity):
    def velocity(self, ahead_s):
        return np.array([np.nan, np.nan])


def test_a_perfect_memory_is_a_pursuit_memory():
    assert isinstance(TrueVelocity(), PursuitMemory)


def test_with_a_perfect_memory_the_eye_stays_on_the_target():
    tr = follow(TrueVelocity(), a_swing(), DT)
    assert np.abs(tr.gaze - tr.target).max() < 1.0
    assert np.abs(tr.reaction_velocity).max() < 0.01 * np.abs(tr.eye_velocity).max()


def test_without_reading_ahead_the_eye_is_one_delay_late():
    tr = follow(TrueVelocity(reads_ahead=False), a_swing(), DT, reaction_gain=0.0, pull=0.0)
    late = true_velocity(tr.t + DT / 2 - VISUAL_DELAY_S)
    assert np.allclose(tr.eye_velocity, late)


def test_the_reaction_alone_follows_late_and_short():
    tr = follow(None, a_swing(), DT)
    assert np.all(tr.eye_velocity[:D] == 0.0) and np.all(tr.memory_velocity == 0.0)
    settled = tr.t > 4.5
    v, e = tr.target_velocity[settled, 0], tr.eye_velocity[settled, 0]
    lag = np.argmax([np.dot(v[: len(v) - k], e[k:]) / (len(v) - k) for k in range(150)]) * DT
    assert 0.15 < lag < 0.35 and 0.6 < e.std() / v.std() < 1.0


def test_the_memory_sees_the_true_motion_one_delay_late_whatever_the_eye_does():
    still, moving = Silent(), TrueVelocity()
    assert np.ptp(follow(still, a_swing(), DT, reaction_gain=0.0, jump_min_error=None, pull=0.0).gaze, axis=0).max() == 0.0
    follow(moving, a_swing(), DT, reaction_gain=2.0)
    p_still, v_still = (np.array(x) for x in zip(*still.seen))
    p_moving, v_moving = (np.array(x) for x in zip(*moving.seen))
    assert np.isnan(p_still[:D]).all() and np.isfinite(p_still[D:]).all()
    assert np.allclose(p_still[D:], p_moving[D:]) and np.allclose(v_still[D + 1:], v_moving[D + 1:])
    assert np.allclose(p_still[D:], truth(a_swing()[:-D, 0]))


def test_a_hidden_target_is_unseen_by_the_memory_one_delay_later():
    m = TrueVelocity()
    tr = follow(m, a_swing(), DT, blank=(3.0, 4.0))
    hidden = np.array([np.isnan(p).all() for p, _ in m.seen])
    t_hidden = tr.t[hidden & (tr.t > 1.0)]
    assert t_hidden[0] == pytest.approx(3.1, abs=DT) and t_hidden[-1] == pytest.approx(4.1, abs=DT)
    assert np.isfinite(tr.target).all() and np.isfinite(tr.gaze).all()


def test_positions_the_localiser_missed_do_not_break_the_eye():
    txy = a_swing()
    txy[::50, 1:] = np.nan
    tr = follow(None, txy, DT)
    assert np.isfinite(tr.gaze).all()
    clean = follow(None, a_swing(), DT)
    assert np.abs(tr.eye_velocity - clean.eye_velocity).max() < 0.15 * np.abs(clean.eye_velocity).max()


def test_a_memory_with_nothing_to_say_leaves_the_eye_to_the_reaction():
    assert np.allclose(follow(Silent(), a_swing(), DT).gaze, follow(None, a_swing(), DT).gaze)


def test_the_trace_keeps_the_memory_period():
    assert (follow(TrueVelocity(), a_swing(), DT).period == PERIOD).all()
    assert np.isnan(follow(None, a_swing(), DT).period).all()


def test_the_memory_is_reset_before_each_run():
    m = TrueVelocity()
    first = follow(m, a_swing(), DT)
    assert np.array_equal(first.gaze, follow(m, a_swing(), DT).gaze)


def bank_reading(t):
    """A stand-in for the motion bank: the true velocity plus a mark that tells steps apart."""
    return true_velocity(t) + np.column_stack([np.zeros_like(t), np.arange(len(t), dtype=float)])


def test_with_a_speed_read_from_events_the_memory_sees_it_one_delay_late_and_unsmoothed():
    m, swing = Silent(), a_swing()
    speed = bank_reading(swing[:, 0])
    follow(m, swing, DT, reaction_gain=2.0, speed=speed)
    seen = np.array([v for _, v in m.seen])
    assert np.isnan(seen[:D]).all()
    assert np.array_equal(seen[D:], speed[:-D])


def test_the_speed_read_from_events_leaves_the_reaction_and_positions_as_they_were():
    swing = a_swing()
    with_bank, without = TrueVelocity(), TrueVelocity()
    a = follow(with_bank, swing, DT, speed=bank_reading(swing[:, 0]))
    b = follow(without, swing, DT)
    assert np.array_equal(a.gaze, b.gaze) and np.array_equal(a.reaction_velocity, b.reaction_velocity)
    assert np.array_equal(np.array([p for p, _ in with_bank.seen]), np.array([p for p, _ in without.seen]),
                          equal_nan=True)


def test_a_hidden_target_hides_the_speed_read_from_events_too():
    m, swing = Silent(), a_swing()
    tr = follow(m, swing, DT, blank=(3.0, 4.0), speed=bank_reading(swing[:, 0]))
    seen = np.array([v for _, v in m.seen])
    late = (tr.t >= 3.1) & (tr.t < 4.1)
    assert np.isnan(seen[late]).all() and np.isfinite(seen[(tr.t > 1.0) & ~late]).all()


def test_the_speed_must_have_one_reading_per_step():
    with pytest.raises(ValueError):
        follow(Silent(), a_swing(), DT, speed=np.zeros((5, 2)))


def test_with_a_perfect_memory_the_eye_never_jumps():
    assert not follow(TrueVelocity(), a_swing(), DT).jumps.any()


class Blind(TrueVelocity):
    """A perfect memory that says nothing while the target is unseen, so the eye falls behind."""

    def velocity(self, ahead_s):
        return super().velocity(ahead_s) if np.isfinite(self.seen[-1][0]).all() else np.array([np.nan, np.nan])


def test_after_a_hidden_stretch_a_jump_brings_the_eye_back_onto_the_target():
    tr = follow(Blind(), a_swing(), DT, blank=(3.0, 4.5))
    off = np.linalg.norm(tr.gaze - tr.target, axis=1)
    assert off[(tr.t > 4.0) & (tr.t < 4.5)].max() > 50.0
    assert tr.jumps[tr.t > 4.5].any() and off[tr.t > 5.5].max() < CATCH_UP_MIN_ERROR


def test_jumps_leave_the_eye_speed_and_what_the_memory_sees_as_they_were():
    swing = a_swing()
    with_jumps, without = Blind(), Blind()
    a = follow(with_jumps, swing, DT, blank=(3.0, 4.5), pull=0.0)
    b = follow(without, swing, DT, blank=(3.0, 4.5), jump_min_error=None, pull=0.0)
    assert a.jumps.any() and not b.jumps.any()
    assert np.allclose(a.eye_velocity, b.eye_velocity)
    pa, va = (np.array(x) for x in zip(*with_jumps.seen))
    pb, vb = (np.array(x) for x in zip(*without.seen))
    assert np.allclose(pa, pb, equal_nan=True) and np.allclose(va, vb, equal_nan=True)


def test_the_reaction_alone_jumps_to_catch_up_but_keeps_its_speed():
    a, b = follow(None, a_swing(), DT, pull=0.0), follow(None, a_swing(), DT, jump_min_error=None, pull=0.0)
    assert a.jumps.any()
    assert np.allclose(a.eye_velocity, b.eye_velocity)
    off = lambda tr: np.median(np.linalg.norm(tr.gaze - tr.target, axis=1)[tr.t > 4.5])  # noqa: E731
    assert off(a) < off(b)



def test_jumps_are_aimed_with_the_speed_read_from_events_when_given():
    swing = a_swing()
    fast = np.tile([5000.0, 0.0], (len(swing), 1))
    a, b = follow(None, swing, DT, speed=fast), follow(None, swing, DT)
    k = np.flatnonzero(b.jumps.any(1))[0]
    assert np.array_equal(a.gaze[:k + 1], b.gaze[:k + 1]) and a.jumps[k].any()
    assert a.jumps[k, 0] - b.jumps[k, 0] > 300.0


def test_without_jumps_the_pull_slowly_brings_the_eye_back_after_a_hidden_stretch():
    for pull, shrinks in ((0.0, False), (0.5, True)):
        tr = follow(Blind(), a_swing(15.0), DT, blank=(3.0, 4.5), jump_min_error=None, pull=pull)
        off = np.linalg.norm(tr.gaze - tr.target, axis=1)
        early, late = off[(tr.t > 4.6) & (tr.t < 6.1)].max(), off[(tr.t > 12.0) & (tr.t < 13.5)].max()
        assert early > 50.0 and (late < 0.5 * early) == shrinks


def test_the_reaction_alone_stops_the_eye_while_the_target_is_hidden():
    tr = follow(None, a_swing(), DT, blank=(3.0, 4.5))
    peak = np.abs(tr.eye_velocity[(tr.t > 1.0) & (tr.t < 3.0)]).max()
    assert np.abs(tr.eye_velocity[(tr.t > 4.2) & (tr.t < 4.5)]).max() < 0.05 * peak
