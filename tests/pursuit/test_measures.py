import numpy as np
import pytest

from pursuit.measures import gain_lag

T = np.arange(0, 12, 0.005)
PERIOD = 1.5
AXIS = np.array([0.8, 0.6])


def swing(lag_s=0.0, gain=1.0):
    return np.outer(gain * np.cos(2 * np.pi * (T - lag_s) / PERIOD), AXIS)


@pytest.mark.parametrize("gain, lag_s", [(1.0, 0.0), (0.8, 0.1), (1.1, -0.05)])
def test_gain_and_lag_of_a_shifted_scaled_copy(gain, lag_s):
    g, lag = gain_lag(T, swing(lag_s, gain), swing(), PERIOD)
    assert g == pytest.approx(gain, rel=1e-3) and lag == pytest.approx(lag_s, abs=1e-3)


def test_lag_does_not_depend_on_where_in_the_cycle_the_run_starts():
    k = 77
    g, lag = gain_lag(T[k:], swing(0.1)[k:], swing()[k:], PERIOD)
    assert lag == pytest.approx(0.1, abs=1e-3)


def test_unseen_steps_and_noise_are_left_out_of_it():
    rng = np.random.default_rng(0)
    target = swing() + rng.normal(0, 1.0, (len(T), 2))
    target[100:140] = np.nan
    g, lag = gain_lag(T, swing(0.1), target, PERIOD)
    assert g == pytest.approx(1.0, abs=0.06) and lag == pytest.approx(0.1, abs=0.02)


def test_eye_movement_across_the_motion_does_not_count():
    across = np.outer(np.sin(2 * np.pi * T / PERIOD), [-0.6, 0.8])
    g, lag = gain_lag(T, swing() + across, swing(), PERIOD)
    assert g == pytest.approx(1.0, abs=1e-3) and lag == pytest.approx(0.0, abs=1e-3)

