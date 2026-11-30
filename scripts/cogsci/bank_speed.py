"""D7 in plain maths: a bank of speed-tuned groups (directions x log-spaced speeds, 50-1600
px/s), read as an activity-weighted average or a peak fit around the strongest group, with
two kinds of detector, on the development pendulum runs.

    python scripts/cogsci/bank_speed.py [radius_px] [directions] [speeds] [windows_ms, e.g. 10,20,30]

With windows given, only the pairs (peak fit) run, once per time span.

  pairs  correlators: a same-polarity event now at a pixel, and one `PAIR_PX` back along the
         detector's direction, distance / speed earlier (within 1 ms); opponent (the opposite
         direction's count is taken off)
  sheet  the sharpest image: events of the last 20 ms moved along at the detector's speed;
         the group's activity is how much they pile up (sum of squared counts per cell)
The fine coarse-to-fine search of event_speed.py runs beside them for reference.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_speed import DT, RUNS, in_window, load_run, report, sharp_speed  # noqa: E402

WINDOW_MS, PAIR_PX, EVERY = 20, 4, 2


def history_ms(window_ms):
    return window_ms + int(np.ceil(PAIR_PX * 1.2 / SPEEDS[0] * 1e3)) + 2


def set_bank(n_directions: int = 16, n_speeds: int = 10) -> None:
    global DIRECTIONS, SPEEDS, HISTORY_MS, BANK, OFFSET, DELAY_MS
    DIRECTIONS = np.arange(n_directions) * 2 * np.pi / n_directions
    SPEEDS = 50.0 * 32.0 ** (np.arange(n_speeds) / (n_speeds - 1))
    HISTORY_MS = history_ms(WINDOW_MS)
    unit = np.stack([np.cos(DIRECTIONS), np.sin(DIRECTIONS)], 1)
    BANK = (SPEEDS[None, :, None] * unit[:, None, :]).reshape(-1, 2)
    OFFSET = np.round(PAIR_PX * unit).astype(int)
    DELAY_MS = np.round(np.hypot(*OFFSET.T)[:, None] / SPEEDS[None, :] * 1e3).astype(int)


set_bank()


def read_out(a):
    """Activity (directions x speeds) -> velocity: weighted mean of direction and log speed over
    the strongest group and its neighbours, weights above the bank's median."""
    k, j = np.unravel_index(np.argmax(a), a.shape)
    dk, js = np.arange(k - 1, k + 2) % len(DIRECTIONS), np.arange(max(j - 1, 0), min(j + 2, len(SPEEDS)))
    w = np.clip(a[np.ix_(dk, js)] - np.median(a), 0, None)
    if w.sum() <= 0:
        return np.full(2, np.nan)
    th = np.arctan2(w.sum(1) @ np.sin(DIRECTIONS[dk]), w.sum(1) @ np.cos(DIRECTIONS[dk]))
    s = np.exp(w.sum(0) @ np.log(SPEEDS[js]) / w.sum())
    return s * np.array([np.cos(th), np.sin(th)])


def _vertex(lo, mid, hi):
    curve = lo - 2 * mid + hi
    return 0.0 if curve >= 0 else float(np.clip(0.5 * (lo - hi) / curve, -0.5, 0.5))


def read_peak(a):
    """Activity -> velocity: a parabola through the strongest group and its two neighbours, along
    direction and along log speed."""
    if not np.isfinite(a).all() or a.max() <= np.median(a):
        return np.full(2, np.nan)
    k, j = np.unravel_index(np.argmax(a), a.shape)
    nd, ns = a.shape
    th = DIRECTIONS[k] + _vertex(a[(k - 1) % nd, j], a[k, j], a[(k + 1) % nd, j]) * (2 * np.pi / nd)
    step = np.log(SPEEDS[1] / SPEEDS[0])
    shift = _vertex(a[k, j - 1], a[k, j], a[k, j + 1]) if 0 < j < ns - 1 else 0.0
    return SPEEDS[j] * np.exp(shift * step) * np.array([np.cos(th), np.sin(th)])


def sheet_activity(x, y, t_ms, p, size, cell_px):
    margin = int(np.ceil(SPEEDS[-1] * WINDOW_MS / 1e3)) + 1
    n = (size + 2 * margin) // cell_px + 1
    xs = (np.round(x[:, None] - BANK[:, 0] * t_ms[:, None] / 1e3).astype(int) + margin) // cell_px
    ys = (np.round(y[:, None] - BANK[:, 1] * t_ms[:, None] / 1e3).astype(int) + margin) // cell_px
    idx = ((np.arange(len(BANK)) * 2 + p[:, None]) * n + ys) * n + xs
    h = np.bincount(idx.ravel(), minlength=len(BANK) * 2 * n * n).reshape(len(BANK), -1)
    return np.sum(h.astype(float) ** 2, 1).reshape(len(DIRECTIONS), len(SPEEDS))


def pair_activity(x, y, t_ms, p, size, windows_ms=None, spacing=1):
    """Opponent pair counts (directions x speeds) for the events of the last `window_ms`; one
    array per window if `windows_ms` is a sequence. Detectors sit only on a grid `spacing` px
    apart, centred on the window."""
    many = windows_ms is not None
    windows_ms = tuple(windows_ms) if many else (WINDOW_MS,)
    hist = history_ms(max(windows_ms))
    tb = np.clip(np.floor(-t_ms).astype(int), 0, hist - 1)
    counts = np.bincount(((p * hist + tb) * size + y) * size + x,
                         minlength=2 * hist * size * size).reshape(2, hist, size, size)
    near = counts.copy()
    near[:, 1:] += counts[:, :-1]
    near[:, :-1] += counts[:, 1:]

    def look(sign, now):
        out = np.empty(DELAY_MS.shape)
        for k, (ox, oy) in enumerate(OFFSET):
            px, py = x[now] - sign * ox, y[now] - sign * oy
            ok = (px >= 0) & (px < size) & (py >= 0) & (py < size)
            pk, tk, pyk, pxk = p[now][ok], tb[now][ok], py[ok], px[ok]
            for j, d in enumerate(DELAY_MS[k]):
                out[k, j] = near[pk, np.minimum(tk + d, hist - 1), pyk, pxk].sum()
        return out

    site = ((x - size // 2) % spacing == 0) & ((y - size // 2) % spacing == 0)
    acts = [look(1, (tb < w) & site) - look(-1, (tb < w) & site) for w in windows_ms]
    return acts if many else acts[0]


def sweep(clip, positions, start_s, radius, windows_ms):
    """The pairs alone (peak fit), one estimate per time span."""
    ev, ts, ref, t, pos, inside = load_run(clip, positions, start_s)
    inside &= np.arange(len(t)) % EVERY == 0
    size, end_us = 2 * radius + 1, ((t + DT / 2) * 1e6).astype(np.int64)
    lo, hi = np.searchsorted(ts, end_us - history_ms(max(windows_ms)) * 1000), np.searchsorted(ts, end_us)
    est = {w: np.full_like(pos, np.nan) for w in windows_ms}
    for i in np.flatnonzero(inside):
        events = in_window(ev, ts, lo[i], hi[i], pos[i], radius, end_us[i])
        if len(events[0]) < 50:
            continue
        for w, a in zip(windows_ms, pair_activity(*events, size, windows_ms)):
            est[w][i] = read_peak(a)
    report(f"{clip}: {inside.sum()} steps (every {EVERY}th), radius {radius} px, bank {len(DIRECTIONS)} x {len(SPEEDS)}",
           {f"pairs, peak fit, {w} ms": (v, ref(t + DT / 2 - w / 2e3), w / 2e3 - DT / 2) for w, v in est.items()},
           ref, t, inside)


def run(clip, positions, start_s, radius):
    ev, ts, ref, t, pos, inside = load_run(clip, positions, start_s)
    inside &= np.arange(len(t)) % EVERY == 0
    size = 2 * radius + 1
    end_us = ((t + DT / 2) * 1e6).astype(np.int64)
    lo_now, lo_hist, hi = (np.searchsorted(ts, end_us - WINDOW_MS * 1000), np.searchsorted(ts, end_us - HISTORY_MS * 1000),
                           np.searchsorted(ts, end_us))
    detectors = ("pairs", "sheet, 1 px cells", "sheet, 4 px cells")
    readers = {"average": read_out, "peak fit": read_peak}
    est = {f"{d}, {r}": np.full_like(pos, np.nan) for d in detectors for r in readers}
    est["fine search"] = np.full_like(pos, np.nan)
    last = np.zeros(2)
    for i in np.flatnonzero(inside):
        x, y, t_ms, p = in_window(ev, ts, lo_now[i], hi[i], pos[i], radius, end_us[i])
        if len(x) < 50:
            continue
        acts = {"sheet, 1 px cells": sheet_activity(x, y, t_ms, p, size, 1),
                "sheet, 4 px cells": sheet_activity(x, y, t_ms, p, size, 4),
                "pairs": pair_activity(*in_window(ev, ts, lo_hist[i], hi[i], pos[i], radius, end_us[i]), size)}
        for d, a in acts.items():
            for r, read in readers.items():
                est[f"{d}, {r}"][i] = read(a)
        est["fine search"][i] = sharp_speed(x, y, t_ms, p, size, last)
        if np.isfinite(est["fine search"][i]).all():
            last = est["fine search"][i]
    centre = t + DT / 2 - WINDOW_MS / 2e3
    report(f"{clip}: {inside.sum()} steps (every {EVERY}th), radius {radius} px, {WINDOW_MS} ms, "
           f"bank {len(DIRECTIONS)} x {len(SPEEDS)}",
           {name: (v, ref(centre), WINDOW_MS / 2e3 - DT / 2) for name, v in est.items()}, ref, t, inside)


if __name__ == "__main__":
    radius = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    set_bank(*(int(a) for a in sys.argv[2:4]))
    windows = [int(w) for w in sys.argv[4].split(",")] if len(sys.argv) > 4 else None
    for clip, positions, start in RUNS:
        if windows:
            sweep(clip, positions, start, radius, windows)
        else:
            run(clip, positions, start, radius)
