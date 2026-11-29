"""D7's first check: is the target's speed read from the events cleaner than speed from
differenced localiser positions? Plain arithmetic, development pendulum runs, against a spline
through the labels.

    python scripts/cogsci/event_speed.py [radius_px]

Event estimates use the events of the last W ms within `radius_px` of the localiser's position:
  cloud  the slope of event position against event time (all events, both polarities)
  edges  local plane fits to each polarity's latest-event times give the time gradient g (s/px)
         of a passing edge; the speed v solves g . v = 1 over all edge pixels
  sharp  contrast maximisation (Gallego et al. 2018): the speed whose warp stacks the events
         into the sharpest image, searched coarse to fine from the step before
"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import correlate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import _thesis_path  # noqa: E402,F401
from trajmem.data import load_recording, read_deviation_times, read_labels  # noqa: E402

RES, DT = np.array([640.0, 480.0]), 0.005
RUNS = [("small_01", "small_01", 0.0), ("wide_02", "wide_02__steady", 6.0), ("wide_break", "wide_break", 0.0)]
WINDOWS_MS = (5, 10, 20)
PATCH, MIN_PIXELS, MAX_RESIDUAL_MS = 2, 6, 1.0

_off = np.arange(-PATCH, PATCH + 1, dtype=float)
_DY, _DX = np.meshgrid(_off, _off, indexing="ij")
KERNELS = {"1": np.ones_like(_DX), "x": _DX, "y": _DY, "xx": _DX ** 2, "yy": _DY ** 2, "xy": _DX * _DY}


def cloud_speed(x, y, t_ms):
    if len(t_ms) < 20 or np.ptp(t_ms) <= 0:
        return np.full(2, np.nan)
    A = np.column_stack([t_ms - t_ms.mean(), np.ones_like(t_ms)])
    (vx, _), (vy, _) = (np.linalg.lstsq(A, c, rcond=None)[0] for c in (x, y))
    return np.array([vx, vy]) * 1e3


def edge_gradients(x, y, t_ms, size):
    """(N, 2) time gradients, ms/px, at the edge pixels of one polarity's latest-event surface."""
    T = np.full((size, size), -np.inf)
    np.maximum.at(T, (y, x), t_ms)
    M = np.isfinite(T).astype(float)
    if M.sum() < MIN_PIXELS:
        return np.empty((0, 2))
    T0 = np.where(M > 0, T, 0.0)
    S = {k: correlate(M, K, mode="constant") for k, K in KERNELS.items()}
    St, Stx, Sty = (correlate(T0, KERNELS[k], mode="constant") for k in ("1", "x", "y"))
    Stt = correlate(T0 ** 2, KERNELS["1"], mode="constant")
    ok = (M > 0) & (S["1"] >= MIN_PIXELS)
    A = np.stack([np.stack([S["xx"], S["xy"], S["x"]], -1), np.stack([S["xy"], S["yy"], S["y"]], -1),
                  np.stack([S["x"], S["y"], S["1"]], -1)], -2)[ok]
    b = np.stack([Stx, Sty, St], -1)[ok]
    good = np.abs(np.linalg.det(A)) > 1e-6
    A, b, n, tt = A[good], b[good], S["1"][ok][good], Stt[ok][good]
    if not len(A):
        return np.empty((0, 2))
    abc = np.linalg.solve(A, b[..., None])[..., 0]
    rms = np.sqrt(np.maximum(tt - np.sum(abc * b, 1), 0.0) / n)
    return abc[rms < MAX_RESIDUAL_MS, :2]


def edge_speed(x, y, t_ms, p, size):
    G = np.vstack([edge_gradients(x[p == q], y[p == q], t_ms[p == q], size) for q in (0, 1)])
    G = G[np.hypot(*G.T) > 1e-3]
    if len(G) < 2 * MIN_PIXELS:
        return np.full(2, np.nan)
    keep = np.ones(len(G), bool)
    for _ in range(3):
        v = np.linalg.lstsq(G[keep], np.ones(keep.sum()), rcond=None)[0]
        keep = np.abs(G @ v - 1.0) < 0.5
        if keep.sum() < 2 * MIN_PIXELS:
            return np.full(2, np.nan)
    return v * 1e3


def _sharpness(x, y, t_s, p, v, size):
    xs, ys = np.round(x - v[0] * t_s).astype(int), np.round(y - v[1] * t_s).astype(int)
    ok = (xs >= 0) & (xs < size) & (ys >= 0) & (ys < size)
    h = np.bincount((p[ok] * size + ys[ok]) * size + xs[ok], minlength=2 * size * size).astype(float)
    return np.sum(h * h)


def sharp_speed(x, y, t_ms, p, size, start):
    if len(x) < 50:
        return np.full(2, np.nan)
    x, y, t_s, v = x.astype(float), y.astype(float), t_ms / 1e3, np.array(start, float)
    for step in (300.0, 100.0, 30.0, 10.0):
        grid = np.arange(-3, 4) * step
        _, a, b = max((_sharpness(x, y, t_s, p, v + (a, b), size), a, b) for a in grid for b in grid)
        v = v + (a, b)
    return v


def ema(v, tau_s):
    a, s, out = DT / tau_s, np.full(2, np.nan), np.empty_like(v)
    for i, x in enumerate(v):
        if np.isfinite(x).all():
            s = x if not np.isfinite(s).all() else s + a * (x - s)
        out[i] = s
    return out


def load_run(clip, positions, start_s):
    """Events, their times (us), the labels' velocity, the localiser's steps (t, px) and the
    steps that are scored (inside the labels, before any break)."""
    ev = load_recording(ROOT / "corpus/real/pendulum" / clip).events
    marks = np.array([m for m in read_labels(ROOT / "corpus/real/pendulum" / clip) if np.isfinite(m).all()])
    ref = CubicSpline(marks[:, 0], marks[:, 1:] * RES, axis=0).derivative()
    txy = np.load(ROOT / f"runs/paper/development/positions/{positions}__snn.npz")["txy"].copy()
    t, pos = txy[:, 0] + start_s, txy[:, 1:] * RES
    breaks = read_deviation_times(ROOT / "corpus/real/pendulum" / clip)
    until = min(breaks) - 0.5 if breaks else np.inf
    inside = (t > max(marks[0, 0], start_s) + 0.2) & (t < min(marks[-1, 0], until) - 0.2)
    return ev, ev["timestamp"].astype(np.int64), ref, t, pos, inside & np.isfinite(pos).all(1)


def in_window(ev, ts, lo, hi, centre, radius, end_us):
    """Events in [lo, hi) within `radius` of `centre`: pixel x, y in the window's frame, time in
    ms before `end_us` (negative), polarity."""
    e, size = ev[lo:hi], 2 * radius + 1
    x0, y0 = np.round(centre).astype(int) - radius
    ex, ey = e["x"].astype(int) - x0, e["y"].astype(int) - y0
    near = (ex >= 0) & (ex < size) & (ey >= 0) & (ey < size)
    near &= (ex - radius) ** 2 + (ey - radius) ** 2 <= radius ** 2
    return ex[near], ey[near], (ts[lo:hi][near] - end_us) / 1e3, e["polarity"][near].astype(int)


def report(title, est, ref, t, inside):
    speed = np.sqrt(np.mean(np.sum(ref(t[inside]) ** 2, 1)))
    print(f"\n{title}, speed {speed:.0f} px/s (rms)")
    print(f"  {'estimate':34s} {'covered':>7s} {'noise/speed':>11s} {'median':>6s} {'gain':>5s} {'err/speed':>9s} {'lag ms':>6s}")
    now = ref(t)
    for name, (v, own_ref, lag) in est.items():
        ok = inside & np.isfinite(v).all(1) & np.isfinite(own_ref).all(1)
        miss = np.sqrt(np.sum((v[ok] - own_ref[ok]) ** 2, 1))
        a, b = v[ok].ravel(), own_ref[ok].ravel()
        err = np.sqrt(np.mean(np.sum((v[ok] - now[ok]) ** 2, 1))) / speed
        print(f"  {name:34s} {ok.sum() / inside.sum():7.0%} {np.sqrt(np.mean(miss ** 2)) / speed:11.2f} "
              f"{np.median(miss) / speed:6.2f} {a @ b / (b @ b):5.2f} {err:9.2f} {lag * 1e3:6.1f}", flush=True)


def run(clip, positions, start_s, radius):
    ev, ts, ref, t, pos, inside = load_run(clip, positions, start_s)
    size = 2 * radius + 1

    est = {}
    v5 = np.vstack([[np.nan, np.nan], np.diff(pos, axis=0) / DT])
    est["localiser 5 ms"] = (v5, ref(t - DT / 2), DT / 2)
    est["localiser 5 ms, 20 ms smoothing"] = (ema(v5, 0.02), ema(np.where(np.isfinite(v5), ref(t - DT / 2), np.nan), 0.02), np.nan)
    for w in WINDOWS_MS[1:]:
        k = round(w * 1e-3 / DT)
        vk = np.full_like(pos, np.nan)
        vk[k:] = (pos[k:] - pos[:-k]) / (k * DT)
        est[f"localiser over {w} ms"] = (vk, ref(t - k * DT / 2), k * DT / 2)

    end_us = ((t + DT / 2) * 1e6).astype(np.int64)
    for w in WINDOWS_MS:
        lo, hi = np.searchsorted(ts, end_us - w * 1000), np.searchsorted(ts, end_us)
        cloud, edges, sharp = (np.full_like(pos, np.nan) for _ in range(3))
        last = np.zeros(2)
        for i in np.flatnonzero(inside):
            ex, ey, et, pol = in_window(ev, ts, lo[i], hi[i], pos[i], radius, end_us[i])
            cloud[i] = cloud_speed(ex.astype(float), ey.astype(float), et)
            edges[i] = edge_speed(ex, ey, et, pol, size)
            sharp[i] = sharp_speed(ex, ey, et, pol, size, last)
            if np.isfinite(sharp[i]).all():
                last = sharp[i]
        centre = t + DT / 2 - w * 1e-3 / 2
        est[f"events cloud {w} ms"] = (cloud, ref(centre), t[0] - centre[0])
        est[f"events edges {w} ms"] = (edges, ref(centre), t[0] - centre[0])
        est[f"events sharp {w} ms"] = (sharp, ref(centre), t[0] - centre[0])

    report(f"{clip}: {inside.sum()} steps, radius {radius} px", est, ref, t, inside)


if __name__ == "__main__":
    radius = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    for clip, positions, start in RUNS:
        run(clip, positions, start, radius)
