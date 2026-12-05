import numpy as np
import pytest

from pursuit.eye import CATCH_UP_LATENCY_S, REACTION_GAIN, VISUAL_DELAY_S, CatchUp, Delay, Eye, Reaction, crossing_time

DT = 0.005


def step_response(gain, duration_s=3.0):
    """Eye speed when a target starts at speed 1, seen one visual delay late."""
    delay, reaction, speed, out = Delay(VISUAL_DELAY_S, DT), Reaction(DT, gain), np.zeros(2), []
    for _ in range(round(duration_s / DT)):
        speed = reaction.step(delay.step(np.array([1.0, 0.0]) - speed))
        out.append(speed[0])
    return np.array(out)


def test_delay_returns_what_went_in_one_delay_ago():
    d = Delay(0.1, DT)
    out = [d.step(np.array([i, -i], dtype=float)) for i in range(50)]
    assert np.isnan(out[:20]).all()
    assert np.array_equal(out[20], [0.0, 0.0]) and np.array_equal(out[49], [29.0, -29.0])


def test_delay_keeps_its_own_copy_of_the_input():
    d, x = Delay(DT, DT), np.zeros(2)
    d.step(x)
    x += 5.0
    assert np.array_equal(d.step(x), [0.0, 0.0])


def test_a_zero_delay_passes_the_input_through():
    assert np.array_equal(Delay(0.0, DT).step(np.array([1.0, 2.0])), [1.0, 2.0])


def test_delay_refuses_a_delay_that_is_not_a_whole_number_of_steps():
    with pytest.raises(ValueError):
        Delay(0.0125, DT)


def test_reaction_changes_the_speed_in_proportion_to_the_slip():
    r = Reaction(DT, gain=2.0)
    r.step(np.array([10.0, -4.0]))
    assert np.allclose(r.step(np.array([10.0, -4.0])), [2 * 2.0 * 10 * DT, -2 * 2.0 * 4 * DT])


def test_reaction_brings_the_eye_to_the_targets_speed_without_overshoot():
    v = step_response(REACTION_GAIN)
    assert np.all(v[:20] == 0.0) and v[25] > 0.0
    assert v.max() < 1.001 and v[-1] == pytest.approx(1.0, abs=0.01)


def test_a_stronger_reaction_would_overshoot():
    assert step_response(1.5 * REACTION_GAIN).max() > 1.01


def test_reaction_lets_go_of_its_speed_at_its_own_rate_while_the_target_is_unseen():
    r = Reaction(DT, gain=2.0)
    before = r.step(np.array([10.0, 0.0])).copy()
    for _ in range(int(round(0.5 / DT))):
        after = r.step(np.array([np.nan, np.nan]))
    assert after == pytest.approx(before / np.e)


def test_eye_moves_at_the_commanded_speed_at_once():
    eye = Eye(DT, gaze=np.array([320.0, 240.0]))
    eye.step(np.array([100.0, -50.0]))
    assert np.allclose(eye.gaze, [320.5, 239.75])


def test_eye_jumps_and_keeps_count_of_its_jumps():
    eye = Eye(DT, gaze=np.array([320.0, 240.0]))
    eye.jump(np.array([30.0, -10.0]))
    eye.jump(np.array([-5.0, 0.0]))
    assert np.allclose(eye.gaze, [345.0, 230.0]) and np.allclose(eye.jumped, [25.0, -10.0])


def test_crossing_time_is_when_the_eye_reaches_the_target_along_the_error():
    assert crossing_time(np.array([10.0, 0.0]), np.array([-100.0, 0.0])) == pytest.approx(0.1)
    assert crossing_time(np.array([6.0, 8.0]), np.array([-60.0, -80.0])) == pytest.approx(0.1)
    assert crossing_time(np.array([10.0, 0.0]), np.array([100.0, 0.0])) == np.inf
    assert crossing_time(np.array([10.0, 0.0]), np.array([0.0, 50.0])) == np.inf


def run_catch_up(error, slip, steps, min_error=5.0):
    c = CatchUp(DT, min_error)
    return [c.step(np.array(error, float), np.array(slip, float)) for _ in range(steps)]


LATENCY = round(CATCH_UP_LATENCY_S / DT)


def test_no_jump_while_smooth_following_closes_the_error_in_time():
    assert not any(run_catch_up([10.0, 0.0], [-100.0, 0.0], 100))


def test_a_jump_is_due_one_latency_after_the_error_stops_closing_in_time():
    out = run_catch_up([50.0, 0.0], [0.0, 0.0], 3 * LATENCY)
    assert out.index(True) == LATENCY


def test_an_error_closing_too_fast_also_triggers_a_jump():
    assert any(run_catch_up([10.0, 0.0], [-1000.0, 0.0], 2 * LATENCY))


def test_no_jump_for_an_error_under_the_minimum():
    assert not any(run_catch_up([4.0, 0.0], [0.0, 0.0], 100))


def test_no_jump_while_the_target_is_unseen():
    assert not any(run_catch_up([np.nan, np.nan], [np.nan, np.nan], 100))


def test_no_second_jump_is_triggered_while_one_is_waiting():
    out = run_catch_up([50.0, 0.0], [0.0, 0.0], LATENCY + 1)
    assert sum(out) == 1


def test_the_pull_changes_the_speed_in_proportion_to_the_position_error():
    r = Reaction(DT, gain=2.0, pull=3.0)
    assert np.allclose(r.step(np.zeros(2), np.array([10.0, -4.0])), [3.0 * 10 * DT, -3.0 * 4 * DT])


def test_without_a_pull_the_position_error_moves_nothing():
    assert np.array_equal(Reaction(DT, gain=2.0).step(np.zeros(2), np.array([10.0, 0.0])), [0.0, 0.0])


def test_the_pull_rests_while_the_target_is_unseen():
    r = Reaction(DT, gain=0.0, pull=3.0)
    before = r.step(np.array([1.0, 0.0]), np.array([10.0, 0.0])).copy()
    assert np.array_equal(r.step(np.array([np.nan, np.nan]), np.array([np.nan, np.nan])), before)

