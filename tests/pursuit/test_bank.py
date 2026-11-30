import numpy as np
import pytest

from pursuit.bank import MotionBank, read_normal

EVENT_DTYPE = [("x", "<i4"), ("y", "<i4"), ("timestamp", "<i8"), ("polarity", "<i1")]


def disk_events(velocity, start=(320.0, 240.0), radii=(7, 12, 18, 25), duration_s=0.3, jitter_us=1000.0, seed=0):
    """A target of light and dark rings: one event where each ring's edge crosses a pixel, its
    polarity set by the edge and the side it comes from, its time jittered as a sensor's are;
    the centre is at `start` at time zero."""
    v, c0 = np.asarray(velocity, float), np.asarray(start, float)
    ends = c0 + v * duration_s
    lo = np.floor(np.minimum(c0, ends) - max(radii) - 1).astype(int)
    hi = np.ceil(np.maximum(c0, ends) + max(radii) + 1).astype(int)
    gy, gx = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
    d = np.stack([gx.ravel(), gy.ravel()], 1) - c0
    rows = []
    for i, radius in enumerate(radii):
        a, b, c = v @ v, -2 * d @ v, np.sum(d * d, 1) - radius ** 2
        disc = b * b - 4 * a * c
        ok = disc > 0
        root = np.sqrt(disc[ok])
        for t, pol in (((-b[ok] - root) / (2 * a), i % 2), ((-b[ok] + root) / (2 * a), 1 - i % 2)):
            keep = (t >= 0) & (t < duration_s)
            rows.append(np.column_stack([gx.ravel()[ok][keep], gy.ravel()[ok][keep], np.round(t[keep] * 1e6),
                                         np.full(keep.sum(), pol)]))
    rows = np.vstack(rows).astype(np.int64)
    ev = np.zeros(len(rows), dtype=EVENT_DTYPE)
    ev["x"], ev["y"], ev["timestamp"], ev["polarity"] = rows.T
    ev["timestamp"] += np.round(np.random.default_rng(seed).normal(0.0, jitter_us, len(ev))).astype(np.int64)
    return ev[np.argsort(ev["timestamp"], kind="stable")]


def bar_events(velocity, along_deg, start=(320.0, 240.0), width=29.0, duration_s=0.3, jitter_us=1000.0, seed=0):
    """A bright bar far longer than the window, lying along `along_deg`, like the pendulum's: one
    event where each of its two edges crosses a pixel, times jittered as a sensor's are."""
    v, c0 = np.asarray(velocity, float), np.asarray(start, float)
    n = np.array([-np.sin(np.radians(along_deg)), np.cos(np.radians(along_deg))])
    gy, gx = np.mgrid[100:380, 100:540]
    d = np.stack([gx.ravel(), gy.ravel()], 1) - c0
    rows = []
    for side, pol in ((-1, 1), (1, 0)) if v @ n > 0 else ((1, 1), (-1, 0)):
        t = (d @ n - side * width / 2) / (v @ n)
        keep = (t >= 0) & (t < duration_s)
        rows.append(np.column_stack([gx.ravel()[keep], gy.ravel()[keep], np.round(t[keep] * 1e6), np.full(keep.sum(), pol)]))
    rows = np.vstack(rows).astype(np.int64)
    ev = np.zeros(len(rows), dtype=EVENT_DTYPE)
    ev["x"], ev["y"], ev["timestamp"], ev["polarity"] = rows.T
    ev["timestamp"] += np.round(np.random.default_rng(seed).normal(0.0, jitter_us, len(ev))).astype(np.int64)
    return ev[np.argsort(ev["timestamp"], kind="stable")]


def centre_at(velocity, t_s, start=(320.0, 240.0)):
    return np.asarray(start) + np.asarray(velocity) * np.asarray(t_s)[..., None]


def miss(v, true):
    return np.hypot(*(np.asarray(v) - true)) / np.hypot(*true)


@pytest.mark.parametrize("velocity, along", [((-240.0, 0.0), 90.0), ((150.0, 45.0), 106.7), ((600.0, 0.0), 90.0),
                                             ((0.0, -400.0), 0.0), ((-700.0, -300.0), 113.2)])
def test_the_bank_reads_a_long_bar_moving_across_itself(velocity, along):
    ev = bar_events(velocity, along)
    for t in (0.12, 0.2, 0.25):
        assert miss(MotionBank().speed(ev, centre_at(velocity, t), int(t * 1e6)), velocity) < 0.1


def test_a_bar_moving_along_itself_too_reads_only_the_motion_across_it():
    velocity, along = np.array([300.0, 300.0]), 90.0               # a vertical bar moving right and down
    ev, t = bar_events(velocity, along), 0.2
    v = MotionBank().speed(ev, centre_at(velocity, t), int(t * 1e6))
    assert miss(v, np.array([300.0, 0.0])) < 0.1


@pytest.mark.parametrize("velocity", [(400.0, 0.0), (-600.0, 300.0), (1000.0, 200.0)])
def test_a_compact_target_reads_about_right(velocity):
    ev = disk_events(velocity)
    errors = [miss(MotionBank().speed(ev, centre_at(velocity, t), int(t * 1e6)), velocity) for t in (0.12, 0.15, 0.2, 0.25)]
    assert np.median(errors) < 0.25


def test_opposite_motion_reads_the_opposite_way():
    t = 0.2
    v_right = MotionBank().speed(disk_events((400.0, 0.0)), centre_at((400.0, 0.0), t), int(t * 1e6))
    v_left = MotionBank().speed(disk_events((-400.0, 0.0)), centre_at((-400.0, 0.0), t), int(t * 1e6))
    assert v_right[0] > 0 > v_left[0]


def test_too_few_events_read_nothing():
    ev = disk_events((400.0, 0.0))[:20]
    assert np.isnan(MotionBank().speed(ev, (320.0, 240.0), int(ev["timestamp"][-1]) + 1)).all()


def test_only_events_before_the_step_s_end_count():
    ev, t = disk_events((400.0, 0.0)), 0.2
    bank = MotionBank()
    before = ev[ev["timestamp"] < int(t * 1e6)]
    assert np.array_equal(bank.speed(ev, centre_at((400.0, 0.0), t), int(t * 1e6)),
                          bank.speed(before, centre_at((400.0, 0.0), t), int(t * 1e6)))


def test_a_detector_fires_when_its_partner_event_comes_distance_over_speed_earlier():
    bank = MotionBank()
    k, j = 0, 7                                     # rightwards, the middle speed
    (ox, oy), delay = bank.offsets[k], int(bank.delays_us[k, j])
    r, end = bank.radius_px, 1_000_000
    own = (r, r, end - 3000, 1)
    partner = (r - ox, r - oy, end - 3000 - delay, 1)
    x, y, t, p = (np.array(c) for c in zip(own, partner))
    counts = bank.counts(x, y, t - end, p)
    assert counts[k, j] == 1 and counts[k].sum() == 1
    assert counts[(k + 8) % 16, j] == -1             # the opposite direction's is taken off


def test_a_partner_event_off_its_time_or_polarity_fires_nothing():
    bank = MotionBank()
    (ox, oy), delay = bank.offsets[0], int(bank.delays_us[0, 7])
    r, end = bank.radius_px, 1_000_000
    for shift, pol in ((bank.gate_us, 1), (-bank.gate_us, 1), (0, 0)):
        x, y = np.array([r, r - ox]), np.array([r, r - oy])
        t = np.array([end - 3000, end - 3000 - delay + shift]) - end
        assert not bank.counts(x, y, t, np.array([1, pol]))[0, 7]


def test_a_burst_at_one_pixel_fires_nothing():
    bank = MotionBank()
    r, n = bank.radius_px, 200
    counts = bank.counts(np.full(n, r), np.full(n, r), -np.linspace(0, 90_000, n).astype(np.int64), np.ones(n, int))
    assert not counts.any()


def test_own_events_off_the_sites_do_not_fire():
    bank = MotionBank()
    (ox, oy), delay = bank.offsets[0], int(bank.delays_us[0, 7])
    r = bank.radius_px
    x, y = np.array([r + 1, r + 1 - ox]), np.array([r, r - oy])
    assert not bank.counts(x, y, np.array([-3000, -3000 - delay]), np.array([1, 1])).any()


def ridge(bank, normal_deg, normal_speed, spread=4):
    """Activity of a straight edge: each direction near the normal fires at normal speed / cos."""
    a = np.zeros(bank.delays_us.shape)
    k0 = int(round(normal_deg / 22.5))
    for dk in range(-spread, spread + 1):
        s = normal_speed / np.cos(np.radians(dk * 22.5))
        a[(k0 + dk) % 16, np.argmin(np.abs(np.log(bank.speeds / s)))] = 10.0
    return a


def test_the_read_out_gives_a_ridge_s_normal_velocity():
    bank = MotionBank()
    v = read_normal(ridge(bank, 90.0, 200.0), bank.directions, bank.speeds)
    assert np.hypot(*v) == pytest.approx(200.0, rel=0.1) and abs(np.degrees(np.arctan2(v[1], v[0])) - 90) < 3


def test_the_read_out_is_never_faster_than_the_slowest_firing_group():
    bank = MotionBank()
    a = ridge(bank, 0.0, 200.0)
    a[0] = 0.0
    a[0, 0] = 4.0                                               # a stray, much slower group in the fan
    v = read_normal(a, bank.directions, bank.speeds)
    assert np.hypot(*v) <= bank.speeds[0] + 1e-9


def test_one_firing_direction_or_none_reads_nothing():
    bank = MotionBank()
    a = np.zeros(bank.delays_us.shape)
    assert np.isnan(read_normal(a, bank.directions, bank.speeds)).all()
    a[3, 14] = 20.0
    assert np.isnan(read_normal(a, bank.directions, bank.speeds)).all()


def test_speeds_give_one_reading_per_step_and_none_where_the_localiser_saw_nothing():
    velocity = (400.0, 0.0)
    ev = disk_events(velocity)
    t = np.array([0.1525, 0.2025, 0.2525])
    txy = np.column_stack([t, centre_at(velocity, t)])
    txy[1, 1:] = np.nan
    v = MotionBank().per_step(ev, txy, dt_s=0.005)
    assert v.shape == (3, 2)
    assert np.isfinite(v[[0, 2]]).all() and np.isnan(v[1]).all()
    assert np.allclose(v[0], MotionBank().speed(ev, txy[0, 1:], int(round(0.155 * 1e6))))
