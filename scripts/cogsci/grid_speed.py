"""D7: how sparse can the pair detectors' sites be? Plain pair counts (32 x 15 bank, peak fit)
with detectors only on a grid of sites, on the development pendulum runs.

    python scripts/cogsci/grid_speed.py [radius_px] [window_ms] [spacings, e.g. 1,4,8,12,16]

Each site carries every group's detector for both polarities (960 neurons).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bank_speed as bank  # noqa: E402
from event_speed import DT, RUNS, in_window, load_run, report  # noqa: E402

EVERY = 2


def n_sites(radius, spacing):
    k = np.arange(-(radius // spacing), radius // spacing + 1) * spacing
    return int(np.sum(k[:, None] ** 2 + k[None, :] ** 2 <= radius ** 2))


def run(clip, positions, start_s, radius, window, spacings):
    ev, ts, ref, t, pos, inside = load_run(clip, positions, start_s)
    inside &= np.arange(len(t)) % EVERY == 0
    size, end_us = 2 * radius + 1, ((t + DT / 2) * 1e6).astype(np.int64)
    lo, hi = np.searchsorted(ts, end_us - bank.history_ms(window) * 1000), np.searchsorted(ts, end_us)
    est = {s: np.full_like(pos, np.nan) for s in spacings}
    for i in np.flatnonzero(inside):
        events = in_window(ev, ts, lo[i], hi[i], pos[i], radius, end_us[i])
        if len(events[0]) < 50:
            continue
        for s in spacings:
            est[s][i] = bank.read_peak(bank.pair_activity(*events, size, (window,), s)[0])
    per_site = 2 * len(bank.DIRECTIONS) * len(bank.SPEEDS)
    centre, lag = ref(t + DT / 2 - window / 2e3), window / 2e3 - DT / 2
    report(f"{clip}: {inside.sum()} steps (every {EVERY}th), radius {radius} px, {window} ms",
           {f"every {s} px, {n_sites(radius, s)} sites, {n_sites(radius, s) * per_site / 1e3:.0f}k neurons":
            (v, centre, lag) for s, v in est.items()}, ref, t, inside)


if __name__ == "__main__":
    args = sys.argv[1:]
    radius, window = (int(args[0]) if args else 60), (int(args[1]) if len(args) > 1 else 10)
    spacings = [int(s) for s in args[2].split(",")] if len(args) > 2 else [1, 4, 8, 12, 16]
    bank.set_bank(32, 15)
    for clip, positions, start in RUNS:
        run(clip, positions, start, radius, window, spacings)
