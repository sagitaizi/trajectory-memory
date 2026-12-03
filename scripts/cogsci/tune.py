"""The adjusted settings (D6): the map's learning-rate schedule.

    python scripts/cogsci/tune.py      # -> runs/cogsci/tune_map.csv

The eye's gain and lag on the simulated 4 s swings against the human values, relative to the
target as the localiser reports it (its own lag is measured and taken out). The memory's input
is the motion bank's speed (make_sims.py).
"""
import csv
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_eye import DT, ROOT  # noqa: E402
from pursuit.clock import ClockMemory  # noqa: E402
from pursuit.loop import follow  # noqa: E402
from pursuit.measures import gain_lag  # noqa: E402

OUT = ROOT / "runs/cogsci"
SIMS = ("steady_4s_a", "steady_4s_b", "steady_4s_c")
HUMAN_GAIN, HUMAN_GAIN_SD, LAG_UNIT_S = 1.03, 0.09, 0.02     # Brostek et al. 2017; lag zero, counted in 20 ms
SETTLED_S = 20.0
GRID = {"eta_start": (0.1, 0.3, 0.6), "eta": (0.01, 0.02, 0.05), "eta_tau_s": (1.0, 2.0, 4.0)}
PUBLISHED = {"eta_start": 0.3, "eta": 0.02, "eta_tau_s": 2.0}


def sim(name):
    z = np.load(OUT / "sims" / f"{name}.npz")
    return z["txy"], np.gradient(z["true"], DT, axis=0), float(z["period_s"]), z["speed"]


def map_job(job):
    settings, name = job
    txy, true, period_s, speed = sim(name)
    tr = follow(ClockMemory(DT, **settings), txy, DT, speed=speed)
    ok = tr.t > SETTLED_S
    (gain, lag), (m_gain, m_lag), (l_gain, l_lag) = (
        gain_lag(tr.t[ok], v[ok], true[ok], period_s) for v in (tr.eye_velocity, tr.memory_velocity, tr.target_velocity))
    gain, lag, m_gain, m_lag = gain / l_gain, lag - l_lag, m_gain / l_gain, m_lag - l_lag
    return {**settings, "clip": name, "gain": gain, "lag_ms": lag * 1e3, "memory_gain": m_gain, "memory_lag_ms": m_lag * 1e3,
            "localiser_gain": l_gain, "localiser_lag_ms": l_lag * 1e3,
            "distance": abs(gain - HUMAN_GAIN) / HUMAN_GAIN_SD + abs(lag) / LAG_UNIT_S}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def mean_distance(rows):
    """[(distance, settings)] over the clips, closest to people first."""
    key = lambda r: tuple(float(r[k]) for k in GRID)  # noqa: E731
    by = {}
    for r in rows:
        by.setdefault(key(r), []).append(float(r["distance"]))
    return sorted(((float(np.mean(d)), dict(zip(GRID, k))) for k, d in by.items()), key=lambda x: x[0])


if __name__ == "__main__":
    grid = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    rows = []
    with ProcessPoolExecutor(7) as pool:
        for r in pool.map(map_job, [(g, n) for g in grid for n in SIMS]):
            rows.append(r)
            print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)
    write(OUT / "tune_map.csv", rows)
    for d, settings in mean_distance(rows):
        print(f"{d:.3f} {settings}", "<- published" if settings == PUBLISHED else "", flush=True)
