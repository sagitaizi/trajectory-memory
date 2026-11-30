"""D7 check: the pair detectors as summing LIF neurons, against the plain pair counts, on the
development pendulum runs (32 x 15 bank, peak fit).

    python scripts/cogsci/lif_pairs.py [radius_px] [window_ms] [w_own[/w_partner]] [tau_ms | gateG] [every_nth_step] [layouts]

A layout is directions x speeds @ site spacing [/ block]: '32x15@4' puts every group's
detectors on sites 4 px apart; '32x15@1/2' pools 2 x 2 pixel blocks into one neuron.

One neuron per site (or block), polarity and pair: the block's own events add `w_own` and its
partner pixels' events (delayed by distance / speed) add `w_partner` to a potential leaking
with `tau_ms`; it fires and resets at 1. A group's activity is its spikes in the last
`window_ms`, minus the opposite direction's. Spikes are also sorted by what caused them: own +
own, partner + partner (both bursts), or one of each (a real pair).

`gateG` makes it a gated neuron instead: the partner's event opens a G ms window centred on
distance / speed later, and only an own event inside it fires the neuron.
"""
import sys
from pathlib import Path

import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bank_speed as bank  # noqa: E402
from event_speed import DT, RUNS, in_window, load_run, report  # noqa: E402
from grid_speed import n_sites  # noqa: E402

EVERY = 2


@numba.njit(cache=True)
def lif_spikes(own_k, own_t, part_k, part_t, delay, window, w_own, w_part, tau, gate, kinds):
    """Spikes in [-window, 0] of the neurons fed by own (key, time) and partner (key, time +
    delay) inputs, both sorted by key then time; `kinds` counts own+own, partner+partner, mixed."""
    i, j, n, m = 0, 0, len(own_k), len(part_k)
    key, v, last, prev, count, open_until = -1, 0.0, 0.0, -1, 0, -np.inf
    while i < n or j < m:
        if j >= m or (i < n and (own_k[i] < part_k[j] or (own_k[i] == part_k[j] and own_t[i] <= part_t[j] + delay))):
            k, t, s = own_k[i], own_t[i], 0
            i += 1
        else:
            k, t, s = part_k[j], part_t[j] + delay, 1
            j += 1
            if t > 0.0:
                continue
        if k != key:
            key, v, prev, open_until = k, 0.0, -1, -np.inf
        if gate > 0.0:
            if s == 1:
                open_until = max(open_until, t + gate)
            elif t <= open_until and t >= -window:
                count += 1
                kinds[2] += 1
            continue
        v *= np.exp(-(t - last) / tau)
        last = t
        v += w_own if s == 0 else w_part
        if v >= 1.0:
            if t >= -window:
                count += 1
                kinds[2 if prev != s else s] += 1
            v, prev = 0.0, -1
        else:
            prev = s
    return count


@numba.njit(cache=True, parallel=True)
def lif_speeds(own_k, own_t, part_k, part_t, delays, window, w_own, w_part, tau, gate, kinds):
    counts = np.zeros(len(delays))
    for j in numba.prange(len(delays)):
        counts[j] = lif_spikes(own_k, own_t, part_k, part_t, delays[j] - gate / 2, window, w_own, w_part, tau, gate, kinds[j])
    return counts


def lif_activity(x, y, t_ms, p, size, window, w, tau, kinds, block=1, spacing=1, gate=0.0):
    r, nb = size // 2, size // block + 1
    site = lambda u, v: ((u - r) % spacing == 0) & ((v - r) % spacing == 0)  # noqa: E731
    on = site(x, y)
    own_k = ((y[on] // block) * nb + x[on] // block) * 2 + p[on]
    o = np.lexsort((t_ms[on], own_k))
    own_k, own_t = own_k[o], t_ms[on][o]
    delays = np.hypot(*bank.OFFSET.T)[:, None] / bank.SPEEDS[None, :] * 1e3
    a = np.zeros(delays.shape)
    for k, (ox, oy) in enumerate(bank.OFFSET):
        for sign in (1, -1):
            qx, qy = x + sign * ox, y + sign * oy
            ok = ((qx - r) ** 2 + (qy - r) ** 2 <= r ** 2) & site(qx, qy)
            pk, pt = (((qy[ok] // block) * nb + qx[ok] // block) * 2 + p[ok]), t_ms[ok]
            o = np.lexsort((pt, pk))
            a[k] += sign * lif_speeds(own_k, own_t, pk[o], pt[o], delays[k], window, w[0], w[1], tau, gate, kinds)
    return a


def parse_layout(text):
    """'32x15@4' = 32 directions x 15 speeds, sites every 4 px; '32x15@1/2' = 2 x 2 blocks."""
    bank_size, place = text.split("@")
    spacing, _, block = place.partition("/")
    nd, ns = (int(n) for n in bank_size.split("x"))
    return nd, ns, int(spacing), int(block or 1)


def run(clip, positions, start_s, radius, window, w, tau, gate, layouts):
    ev, ts, ref, t, pos, inside = load_run(clip, positions, start_s)
    inside &= np.arange(len(t)) % EVERY == 0
    size, end_us = 2 * radius + 1, ((t + DT / 2) * 1e6).astype(np.int64)
    hist = bank.history_ms(window)          # the slowest speed (50 px/s) is the same in every bank
    lo, hi = np.searchsorted(ts, end_us - hist * 1000), np.searchsorted(ts, end_us)
    plain = {lay: np.full_like(pos, np.nan) for lay in layouts}
    lif = {lay: np.full_like(pos, np.nan) for lay in layouts}
    kinds = {lay: np.zeros((parse_layout(lay)[1], 3), np.int64) for lay in layouts}
    for i in np.flatnonzero(inside):
        x, y, t_ms, p = in_window(ev, ts, lo[i], hi[i], pos[i], radius, end_us[i])
        if len(x) < 50:
            continue
        for lay in layouts:
            nd, ns, spacing, block = parse_layout(lay)
            bank.set_bank(nd, ns)
            if block == 1:
                plain[lay][i] = bank.read_peak(bank.pair_activity(x, y, t_ms, p, size, (window,), spacing)[0])
            lif[lay][i] = bank.read_peak(lif_activity(x, y, t_ms, p, size, window, w, tau, kinds[lay], block, spacing, gate))
    centre, lag = ref(t + DT / 2 - window / 2e3), window / 2e3 - DT / 2
    est = {}
    for lay in layouts:
        nd, ns, spacing, block = parse_layout(lay)
        neurons = n_sites(radius, spacing) * 2 * nd * ns / block ** 2
        est[f"plain, {lay}, {neurons / 1e3:.0f}k"] = (plain[lay], centre, lag)
        est[f"LIF, {lay}, {neurons / 1e3:.0f}k"] = (lif[lay], centre, lag)
    neuron = f"gated, {gate} ms" if gate else f"LIF w own {w[0]} partner {w[1]}, tau {tau} ms"
    report(f"{clip}: {inside.sum()} steps (every {EVERY}th), radius {radius} px, {window} ms, {neuron}",
           est, ref, t, inside)
    for lay in layouts:
        share = kinds[lay].sum(0) / max(kinds[lay].sum(), 1)
        print(f"  LIF {lay} spikes: own+own {share[0]:.0%}, partner+partner {share[1]:.0%}, "
              f"real pairs {share[2]:.0%}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    radius, window = (int(args[0]) if args else 60), (int(args[1]) if len(args) > 1 else 10)
    w = [float(a) for a in args[2].split("/")] if len(args) > 2 else [0.6]
    neuron = args[3] if len(args) > 3 else "2.5"
    gate = float(neuron[4:]) if neuron.startswith("gate") else 0.0
    w, tau = (w[0], w[-1]), (0.0 if gate else float(neuron))
    EVERY = int(args[4]) if len(args) > 4 else EVERY
    layouts = args[5].split(",") if len(args) > 5 else ["32x15@1"]
    for clip, positions, start in RUNS:
        run(clip, positions, start, radius, window, w, tau, gate, layouts)
