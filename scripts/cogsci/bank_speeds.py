"""The motion bank's readings on the development pendulum runs, one per localiser step; the eye
does not change them, so they are read once.

    python scripts/cogsci/bank_speeds.py      # -> runs/cogsci/speeds/<clip>.npz: t (the positions' times), speed (px/s)
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import _thesis_path  # noqa: E402,F401
from pursuit.bank import MotionBank  # noqa: E402
from trajmem.data import load_recording  # noqa: E402

OUT, RES, DT = ROOT / "runs/cogsci/speeds", np.array([640.0, 480.0]), 0.005
RUNS = [("small_01", "small_01", 0.0), ("wide_02", "wide_02__steady", 6.0), ("wide_break", "wide_break", 0.0)]


def bank_speed(clip, t) -> np.ndarray:
    """(N, 2) the saved readings at the positions' times `t`."""
    z = np.load(OUT / f"{clip}.npz")
    i = np.clip(np.searchsorted(z["t"], t), 0, len(z["t"]) - 1)
    if not np.allclose(z["t"][i], t, atol=1e-9):
        raise ValueError(f"{clip}: the saved readings are not at these steps")
    return z["speed"][i]


def write(clip, positions, start_s) -> None:
    started = time.time()
    txy = np.load(ROOT / f"runs/paper/development/positions/{positions}__snn.npz")["txy"].copy()
    txy[:, 1:] *= RES
    speed = MotionBank().per_step(load_recording(ROOT / "corpus/real/pendulum" / clip).events, txy, DT, start_s)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{clip}.npz", t=txy[:, 0], speed=speed)
    print(f"{clip}: {len(txy)} steps, read {np.isfinite(speed).all(1).mean():.1%}, {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    for run in RUNS:
        write(*run)
