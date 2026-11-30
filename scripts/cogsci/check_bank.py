"""D7 check: the built motion bank (pursuit/bank.py) on the development pendulum runs, scored as
in lif_pairs.py; it should match the gated neuron's line there (16 x 15, sites every 4 px).

    python scripts/cogsci/check_bank.py [every_nth_step]
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_speed import DT, RUNS, load_run, report  # noqa: E402
from pursuit.bank import MotionBank  # noqa: E402

if __name__ == "__main__":
    every = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    bank = MotionBank()
    for clip, positions, start in RUNS:
        ev, ts, ref, t, pos, inside = load_run(clip, positions, start)
        inside &= np.arange(len(t)) % every == 0
        started = time.time()
        est = np.full_like(pos, np.nan)
        est[inside] = bank.per_step(ev, np.column_stack([t, pos])[inside], DT)
        lag = bank.now_us / 2e6 - DT / 2
        report(f"{clip}: {inside.sum()} steps (every {every}th), bank {bank.delays_us.shape}, {bank.n_neurons / 1e3:.0f}k neurons, "
               f"{(time.time() - started) / inside.sum() * 1e3:.1f} ms per step",
               {"motion bank": (est, ref(t + DT / 2 - bank.now_us / 2e6), lag)}, ref, t, inside)
