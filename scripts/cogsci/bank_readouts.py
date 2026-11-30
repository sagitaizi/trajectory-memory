"""D7 read-out: the built one (the slowest velocity the firing groups agree on) against the peak
fit it replaced, on the development pendulum runs (every second step) and the first 8 s of the
simulated 4 s swings, regenerated through v2e.

    python scripts/cogsci/bank_readouts.py [real|sims]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from event_speed import DT, RUNS, load_run  # noqa: E402
from pursuit.bank import MotionBank, _vertex, read_normal  # noqa: E402

SIM_S = 8.0


def read_peak(a, directions, speeds):
    """A parabola through the strongest group and its neighbours, in direction and log speed."""
    if not np.isfinite(a).all() or a.max() <= np.median(a):
        return np.full(2, np.nan)
    k, j = np.unravel_index(np.argmax(a), a.shape)
    nd, ns = a.shape
    th = directions[k] + _vertex(a[(k - 1) % nd, j], a[k, j], a[(k + 1) % nd, j]) * (2 * np.pi / nd)
    shift = _vertex(a[k, j - 1], a[k, j], a[k, j + 1]) if 0 < j < ns - 1 else 0.0
    return speeds[j] * np.exp(shift * np.log(speeds[1] / speeds[0])) * np.array([np.cos(th), np.sin(th)])


def activity(bank, events, centre, end_us):
    ts = events["timestamp"]
    e = events[np.searchsorted(ts, end_us - bank.history_us):np.searchsorted(ts, end_us)]
    r = bank.radius_px
    x0, y0 = np.round(centre).astype(int) - r
    ex, ey = e["x"].astype(np.int64) - x0, e["y"].astype(np.int64) - y0
    near = (ex - r) ** 2 + (ey - r) ** 2 <= r ** 2
    if not np.isfinite(centre).all() or near.sum() < bank.min_events:
        return None
    return bank.counts(ex[near], ey[near], e["timestamp"][near].astype(np.int64) - end_us, e["polarity"][near])


def score(name, bank, events, txy, true, offset_s=0.0):
    est = {"peak fit": [], "slowest agreed": []}
    for (t, x, y) in txy:
        a = activity(bank, events, np.array([x, y]), int(round((t + offset_s + DT / 2) * 1e6)))
        for key, read in (("peak fit", read_peak), ("slowest agreed", read_normal)):
            est[key].append(np.full(2, np.nan) if a is None else read(a, bank.directions, bank.speeds))
    speed = np.sqrt(np.mean(np.sum(true ** 2, 1)))
    for key, v in est.items():
        v = np.array(v)
        ok = np.isfinite(v).all(1)
        miss = np.hypot(*(v[ok] - true[ok]).T) / speed
        gain = (v[ok].ravel() @ true[ok].ravel()) / (true[ok].ravel() @ true[ok].ravel())
        print(f"{name:12s} {key:15s} read {ok.mean():4.0%}  median {np.median(miss):.2f}  rms {np.sqrt(np.mean(miss ** 2)):.2f}  "
              f"gain {gain:.2f}", flush=True)


def real(bank):
    for clip, positions, start in RUNS:
        ev, ts, ref, t, pos, inside = load_run(clip, positions, start)
        inside &= np.arange(len(t)) % 2 == 0
        score(clip, bank, ev, np.column_stack([t, pos])[inside], ref(t[inside] + DT / 2 - bank.now_us / 2e6))


def sims(bank):
    import make_sims
    from make_sim_dataset import random_sim_cfg
    from trajmem.data import load_sim, sim_params
    from trajmem.trajectories import TrajectorySpec

    for name, (period_s, swing, _, seed) in make_sims.SIMS.items():
        base = sim_params()
        base["duration_s"], base["fps"], base["kind"] = SIM_S, make_sims.FPS, "pendulum"
        cfg = random_sim_cfg(np.random.default_rng([2027, seed]), base)
        w, h = base["resolution"]
        spec = TrajectorySpec(shape="pendulum", size=(swing, swing), period_s=period_s, center=(0.5, -0.3),
                              arm=(make_sims.ARM_PX / w, make_sims.ARM_PX / h), phase0=0.0)
        clip = load_sim(spec, cfg, seed=seed)
        txy = np.load(make_sims.OUT / f"{name}.npz")["txy"]
        txy = txy[(txy[:, 0] > 0.5) & (txy[:, 0] < SIM_S - 0.05)]
        t_fine = np.arange(0.0, SIM_S, 0.001)
        true_v = np.gradient(np.atleast_2d(clip.gt(t_fine)) * (w, h), 0.001, axis=0)
        when = txy[:, 0] + DT / 2 - bank.now_us / 2e6
        score(name, bank, clip.events, txy, np.column_stack([np.interp(when, t_fine, true_v[:, k]) for k in (0, 1)]))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "real"
    (real if which == "real" else sims)(MotionBank())
