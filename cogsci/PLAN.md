# CogSci 2027 plan

The CogSci 2027 paper: a spiking model of how people follow a repeating motion with their
eyes, an **inner clock** with a learned map, driving a simulated eye, and compared with what
people's eyes do in published experiments.
Submission rules and dates are in `ROADMAP.md` track 2. Deadline **2027-02-01** (UTC-11);
we aim to submit by **2027-01-22**. The one-page question is
`cogsci/materials/question.md`.

## The claim

People's eyes fall into step with a repeating motion within a few cycles, with almost no lag.
The account modelled: an inner rhythm falls into step with the motion, and what to do at each
point of the rhythm is learned.

The question is how close a spiking model of this account gets to the way people's eyes
predict motion. It is built from what is known of the eye and brain, adjusted on some human
data and tested on the rest (D6). It goes through the situations people were tested in
(start of the motion, target hidden, target stops, rhythm changes, one odd cycle, motion that
cannot be predicted). The result is a table: situation × (people, model, reaction alone),
where reaction alone is the same eye without the memory.

What makes it new against the MCSoC paper: the memory works in eye velocity inside a closed
eye loop, the damped clock, the situations, and the comparison with people. The MCSoC memory
is cited (in the third person) as where the clock design came from. Other accounts of
prediction (Barnes's stored velocity released on time, Kalman-style models) are discussed,
not built.

Goals: a 6-page paper a cognitive scientist reads as a test of a model of the mind; units a
pursuit researcher uses (gain, lag in ms, cycles).

Non-goals: new recordings; training on real recordings; human experiments of our own;
a model of saccades (the eye has a simple catch-up rule, D1); real motors (the eye is simulated; the camera stays fixed); energy, Loihi
and real-time claims.

Anti-goals: claiming the model *is* how the brain does it; picking the human findings that
suit it; counting a situation it was adjusted on as evidence for it.

## The system

```
camera → localiser (unchanged) → target position p
                                      │
           gaze g ←── simulated eye ←─┤  retinal position r = p − g
             │        (delay, plant)  │  retinal slip      ṙ, both seen 100 ms late
             └─ eye velocity copy ────┤
                                      ▼
                     memory: clock and map
                     clock input = target position (retina + gaze)
                     stores      = target velocity rebuilt as slip + eye velocity
                     output      = eye velocity, read ahead to make up the delay
                     reaction    = retinal slip, added to the output
```

- **Localiser:** unchanged, frozen. The paper calls its output a population code over image
  position and makes no claim about it.
- **Simulated eye** (`pursuit/eye.py`): a gaze point over the image, a visual delay and
  an eye plant, with values taken from the pursuit literature.
- **Clock memory** (`pursuit/oscillator.py`, `pursuit/clock.py`, from
  `trajmem/snn_phasemap.py`): the clocks and a ring of phase cells; the map now holds target
  velocity at each phase, learned by PES from the rebuilt target velocity, paired with the
  clock's present phase (D3). The oscillator is
  damped, and the output is scaled by its swing (D3, gaps).
- **Loop:** `pursuit/loop.py`, modelled on `trajmem.experiment.evaluate_clip` (which stays
  the MCSoC loop). It already has what the hidden-target test needs: `blank=(t0, t1)` hides the
  position for a stretch of time.

## Design questions

D1-D5 decided together, one at a time; D6 is Claude's call at Sagi's request,
checked by him. Nothing in the SNN is built before its question is settled.

| # | Question |
|---|---|
| D1 | The eye: delay and plant values; does the eye also have a plain reactive path (follow the slip) beside the memory, as pursuit models do? |
| D2 | Rebuilding target velocity from noisy positions: how much smoothing, and where. |
| D3 | Clock memory: what the clock locks on to (target velocity or position), what the map learns from (slip or rebuilt velocity), which MCSoC position-only parts stay. |
| D4 | What is spiking and what is computed directly. |
| D5 | The surprise signal in velocity, and its threshold. |
| D6 | Settings: which are adjusted, on what, and which runs set them. |
| D7 | An event-based motion pathway beside the frozen localiser: the target's speed read from the events in a window at the localiser's position, fed to the map in place of differenced positions. How speed is read from events, the window, what is spiking. Decided below; built (Build). |

D7's first step, before any design: a plain (non-spiking) speed-from-events estimate in the
localiser's window on the development pendulum runs, scored against the labels as in
`scripts/cogsci/velocity_noise.py`. If it is no cleaner than differenced positions, D7's case
rests on likeness to the brain's motion pathway alone. D7 moves the runs past Dec 7.

Result (`scripts/cogsci/event_speed.py 50`, three development pendulum runs, 50 px window):
speed error as a fraction of the pendulum's speed (rms, median), gain (1 = right on average),
and the estimate's lag.

| Estimate | Error rms | Median | Gain | Lag |
|---|---|---|---|---|
| localiser, differenced over 5 ms | 0.84-0.85 | 0.59-0.68 | 1.0 | 2.5 ms |
| localiser, 5 ms + 20 ms smoothing (the model's input now) | 0.44-0.48 | 0.35-0.40 | 1.0 | ~20 ms |
| events, slope of event position against time, 20 ms | 0.29-0.44 | 0.18-0.34 | 0.69-0.87 | 7.5 ms |
| events, local edge timing, 20 ms | 0.55-1.14, 11-13% of steps none | 0.36-0.86 | 1.22-1.45 | 7.5 ms |
| events, sharpest image (contrast maximisation), 10 ms | 0.34-0.87 | 0.14-0.31 | 1.0 | 2.5 ms |
| events, sharpest image, 20 ms | 0.17-0.36 | 0.08-0.17 | 1.0 | 7.5 ms |

- The sharpest-image search (Gallego et al. 2018) is the only one both unbiased and clean: at
  20 ms, 2.5-4x lower median error than the model's input now, at a third of its lag. At 10
  ms it is as clean in the median but has occasional wrong picks. small_01 (the smaller,
  slower swing) is the worst run for every event estimate.
- The slope reads 13-31% too slow (slower parts in the window, likely the string); edge timing
  reads 22-45% too fast and drops steps.
- Not the cause: flicker (no 100 Hz line; far background ~0.4 events/px/s), the window's
  jitter (a non-causal steadied centre changes nothing), the labels (100 ms apart, ~2.5 px
  scatter: a speed floor of ~0.05-0.1). A 30 px window is worse for all: it clips the target.
- Read as a cell population: one detector per candidate speed, each summing events along
  its own path in space and time; the one where events pile up wins. That is close to
  speed-tuned motion cells with delay lines (Paredes-Vallés et al. 2019) and to the
  direction-selective detectors of D'Angelo et al. 2020 and Ezra Tsur & Rivlin-Etzion 2020.
  How a spiking version reads out the winner is the next D7 question.
- Ezra Tsur & Rivlin-Etzion 2020, read: Gabor-driven damped NEF oscillators give the motion's
  *direction* (8 per cell) over 10-2000 px/s, not its speed; its tests are emulated gratings
  and bars, and its 100 ms synapses are slow beside a 5 ms step. It shares the clock's
  building block (a damped oscillator kept going by its drive), so a bank tuned to different
  speeds is a possible speed reader; untested.
- Prior work to place the paper against: a spiking (NEF) smooth-pursuit controller on a
  pan-tilt camera, fed by frame-based optical flow (Rezai, Waterloo 2014, and its CDSR 2014
  paper). A short search found no pursuit model fed by event-camera motion; a fuller search
  is part of the reading.

Decided:

- **D1, what moves the eye:** a reaction to the retinal slip (always on, one visual delay
  late) plus the memory's predicted eye velocity, summed. The reaction without
  the memory is the baseline.
- **D1, visual delay:** 100 ms, fixed (human pursuit onset 100-130 ms in reviews, models
  80-100 ms). The free human onset number is 141 ± 15 ms (Brostek et al. 2017), which may
  include more than the delay. The main comparison is re-run at 80, 120 and 140 ms as a
  robustness check.
- **D1, eye response:** the eye moves at the commanded speed at once. The eyeball itself is
  slow (time constants ~170 and 13 ms, Robinson 1976), but the cerebellar drive cancels it
  (Krauzlis & Lisberger 1994), so all the slowness sits in the delay. Sources to verify.
- **D1, the reaction:** the delayed slip changes the eye's speed gradually (eye acceleration
  ∝ slip), as in pursuit models; a direct "speed ∝ slip" loop is stable only below half the
  target's speed. Its strength comes from published measurements of the eye's first ~100 ms
  after a target starts moving, before feedback or prediction act, so no situation's data
  sets it. Until that number is sourced: the strongest value that does not make the eye
  overshoot and ring at the 100 ms delay.
- **D1, position:** the speed loop alone never brings the eye back onto the target after a gap
  (the eye stays off by however far it fell behind in the gap, to the end). Catch-up
  saccades are added, as people's eyes fix position error mostly with them (decided with
  Sagi). A simple rule, not a model of saccades; speed measures cut the jumps out, as pursuit
  studies do. The rule (decided with Sagi): a jump when the eye would not cross the target within
  40-180 ms at the present slip, ~125 ms later (de Brouwer, Yüksel et al. 2002), landing where
  the seen target will be, carried forward by the motion bank's speed (de Brouwer, Missal et al.
  2002); no jump for errors under 60 px. The eye knows its own jumps, so they move nothing else.
  Jumps alone made steady following worse: they land 12-30 px off (the localiser's jitter and the
  speed), and a velocity-only eye keeps any error under the minimum for good. So the reaction also
  gets a weak pull, eye acceleration 0.5/s² per px of position error (a ~7 s time constant), which
  clears what jumps leave. Development runs, eye with the memory, median px from the target: after
  the 2.4 s gap 299 -> 23; steady 18-27 without correction, 20-35 with. The reaction alone gets the
  bank's speed for aiming only, so it stays the same eye without the memory.
- Delay, response and reaction strength are measured human values, not adjusted (D6).
- **D2, velocity:** the localiser's raw 5 ms velocity is noisy, 0.85-2.1x the pendulum's own
  speed (`scripts/cogsci/velocity_noise.py`; 50 ms of smoothing brings it to 0.3-0.6x at ~50
  ms of extra delay). Velocity is smoothed lightly (~20 ms) and fed to the memory, whose
  slow learning over many cycles averages the rest. The reaction takes raw slip, since it
  changes the eye's speed gradually. Checked early in the build; if the learned velocity is
  too noisy, the memory takes positions instead and reads eye speed from the learned path.
- **D3, what the clock locks on to:** the target's position along its main direction, rebuilt
  as retinal position + gaze, as in the MCSoC clock. Not slip, which vanishes once the eye
  keeps up. Its peaks are the turnarounds, where tapping studies suggest people take a
  visual rhythm from (Iversen et al.; Gan et al. 2015; Hove et al. 2013; to verify), which
  the paper can point to. Turnaround pulses (closest to that evidence) stay a possible
  follow-up.
- **D3, what the map learns from:** the rebuilt target velocity (slip + the eye's own
  speed), paired with the clock's phase at that moment. The map holds the whole motion and
  the reaction fixes what is left. Learning from slip (the cerebellar picture) was set
  aside: the work between map and reaction could split arbitrarily.
- **D3, the delay is made up once, by reading ahead:** slip and retinal position arrive 100 ms
  late, so the eye-velocity copy and the gaze they are added to are delayed by the same
  100 ms. The clock locks to that late position and the map pairs late velocity with late
  phase, so the two agree; the output reads the map at phase + rate × delay, as the MCSoC
  memory predicts. The model is taken to know its own delay (the paper says so); the 80, 120 and
  140 ms re-runs change both together. Pairing with an earlier phase was set aside: the
  shift it learns belongs to the old rhythm (about 20 ms late for two cycles after a 2 s to
  1.4 s change, in a noise-free check with an ideal clock). An undelayed eye copy breaks
  tracking in the same check.
- **D3, which MCSoC parts stay:** kept: six clocks started 0.8-7 s apart (a small bank of
  oscillators, as in neural resonance models; interval-tuned cells in SMA/putamen, Merchant
  et al.; to verify), fast learning at the start (values under D6).
  Dropped: the outlier gate (it would fake overshoot when the target stops
  or breaks), the map stretching (back only if the pendulum's shrinking swing needs it),
  the short-term correction term (the reaction does it), the slow copy (D5), and the start
  kick (decided with Sagi): it started every clock off the beat, and the rate's wobble while
  it fell into step made the eye dip in cycles 4-6 of fast swings. The damped clock is
  started by the target alone; the undamped MCSoC clock keeps its kick.
- **D3, picking a clock:** the clock whose map predicts best (`elect` other than
  `zero_crossings` in `SpikingPhaseMap`), like the most resonant oscillator in a bank. The
  MCSoC rule, timing the period from crossings, is interval timing, a
  different account. Its lock-on is checked in the build (clock memory, start-up).
- **D3, the damped clock in spiking cells:** the target's drive pushes the oscillator along one
  axis and the swing decays by itself (a forced damped oscillator, as in Large's models), so
  the push (its strength is set by the damping) also sets how strongly the phase follows. At
  the published 1500 cells and 20 ms synapse the firing noise hides the damping; 3000 cells and
  a 50 ms synapse fade to 0.29-0.42 after one damping time (0.37 wanted). The undamped setting
  is the MCSoC clock itself.
- **D3, reading ahead follows the clock's own dynamics** over the delay (pushed as expected, or
  fading if the target is unseen). Turning the phase alone made the velocity 10-20% too fast,
  since the push makes the swing ripple within a cycle.
- **D4, what is spiking:** the clock's oscillator and phase cells, and the map. Computed
  directly: the main direction of motion, the clock's rate update, choosing a clock, reading
  the cells ahead by the delay, and the motion bank's read-out (D7). The paper lists these and notes each could be built from
  neurons. The eye, the delay and the rebuilt velocity stand for body and early vision and are
  not neurons.
- **D3, gaps and stops:** the clock is a damped oscillator that keeps its swing only while
  the target drives it, and the map's output is scaled by the swing, so with no target the
  drive fades with the clock's damping time (as in Large's resonance models). People slow to
  a reduced speed in a gap (Becker & Fuchs 1985). No free human number exists for a hidden
  repeating target, so the damping is not adjusted: S3 and S4 are run with the swing falling
  to about a third in half a cycle, one cycle, two cycles and never (the MCSoC clock), and
  all four are reported. One cycle is the value everywhere else, fixed before any run. S3
  tests a trend: the eye goes on through a turnaround, slower as the gap lasts. Gaps start
  at eight evenly spaced points of the cycle; the average and each start are reported. Eye
  velocity in a gap is one ratio over the window against the eye's own velocity at the same
  points of the cycle before, not point by point (velocity passes zero at turnarounds). The
  damping departs from the MCSoC clock; its lock-on is rechecked in the build. In a gap
  there is nothing to react to, so the reaction lets go of its speed at the rate it takes
  hold (0.27 s, D1) and only the memory carries the eye (decided with Sagi). Kept speed
  had made the eye drift up to 450 px up or down in a 2-cycle gap (median 150): the reaction
  carries much of the arc's rise and fall, which the memory only partly learns. Letting go:
  median 27 px, at most 75; eye speed in and after the gap unchanged. The reaction alone
  slows to a stop: 32% of its speed before over a one-cycle gap (at most 47%), 6% in its
  second half, which is the baseline's own behaviour in S3.
  When the target comes back, each clock is lifted to its swing before the gap until its own
  swing has grown back (decided with Sagi): only the gap's fade is undone, so start-up and
  rhythm changes, where a small swing marks a clock not yet in step, are unchanged. Without
  it the clock kept the beat (±50 ms) but played at 0.2-0.45 of the target's speed for 1-2
  cycles, the map grew to make up for it, and a drifting clock could win for a moment. Eye
  speed error in the first second after a 1/2/3-cycle gap on the development runs: 0.56/0.75/
  0.80 before, 0.33/0.43/0.53 with it; inside the gap unchanged.
- **D5, no surprise signal** (decided with Sagi): the model has no surprise score, no slow
  copy of the map and no alarm, and the paper no surprise situation (S8 dropped). They would
  move nothing in the eye, no eye-movement number for noticing a broken pattern was found
  (mismatch responses are brain-wave measures), and the eye's response to a broken pattern is
  tested in S4 and S5.
- **D6, settings** (Claude's call, checked by Sagi):
  - Fixed: the eye's delay, response and reaction strength (D1); its jump minimum (60 px, about
    smooth following's own 90th-percentile error) and pull (0.5/s²), set on the development runs,
    where they move the eye's speed by under 0.1% with the memory (D1); the 20 ms velocity smoothing
    (D2), the clock's damping (one cycle; D3, gaps) and cells (D3),
    its rate constant and period range as published in MCSoC.
  - Adjusted: the map's learning-rate schedule (start rate, end rate, how fast it falls).
  - Human data in two parts, split before any run. *Adjust on:* steady following (S2, gain
    and lag at one period, 4 s, in simulation; Brostek et al. 2017). *Test on:* S1, S2's other
    periods, S3-S7.
  - The score: closeness to the adjust-on human values.
  - Result (`scripts/cogsci/tune.py`, with the motion bank's speed in (D7)): 15 of
    the 27 learning-rate schedules tried give an eye gain within the human spread at 4 s and a
    lag within 15 ms on all three simulated swings, once the localiser's own lag (21-29
    ms) is taken out; most of the rest have the lowest end rate (0.01) and lag 20-85 ms on
    some swings. The data cannot tell the 15 apart, so the published schedule stays (eye gain
    0.97-1.00, lag 0 to -7 ms).
  - Set on the MCSoC development pendulum runs and a few simulated clips; frozen before any
    test-on run. Grids and chosen values go in the paper or its supplement, and the results
    table marks which situations were adjusted on.
- **D7, how speed is read:** a hand-built bank of speed-tuned cells, one group per candidate
  speed and direction, wired with delays so that events from a target moving at that speed
  arrive together (the sharpest-image search as cells). Weights designed, not trained.
- **D7, the bank's layout:** direction × speed, speeds log-spaced, 16 directions × 15 speeds,
  50-1600 px/s (240 groups), as speed is coded in MT (Nover et al. 2005). 16 × 10 lost the
  slow swing; 32 × 15 is no better than 16 × 15 (both measured with a peak fit read-out).
- **D7, the detector:** pairs with a delay (correlators, as in Hassenstein & Reichardt 1956 and
  Barlow & Levick 1965): a cell fires when a same-polarity event at a pixel coincides with one
  4 px back along its direction, distance / speed earlier; opponent (the opposite direction's
  count is taken off). Chosen over the moving sheet, which ties only on 1 px cells.
- **D7, the window:** centred on the frozen localiser's position each 5 ms step (attention on
  the target), radius 60 px, the events of the last 10 ms as the pairs' "now" side (the
  partner side reaches back by each pair's delay, up to ~90 ms). A gaze-centred window (the
  fovea) was set aside: the reaction alone lags ~150 px behind at pendulum speeds.
- **D7, what is spiking:** the pair detectors. Each pair is one LIF neuron with two hand-set
  inputs (the event at its pixel, and the partner pixel's event after the pair's delay) that
  fires only when both arrive together; a group is the count of its neurons' spikes. Stepped
  in plain PyTorch like the clock, with a neuron fast enough for a ~1 ms coincidence (Nengo's
  20 ms LIF is too slow); Nengo builds nothing here. Checked against the plain-maths table.
- **D7, the detector neuron:** gated. The partner pixel's event, delayed, opens a 2 ms window
  centred on distance / speed; only the neuron's own pixel's event inside it fires the neuron,
  so a burst at one pixel cannot fire it alone. Chosen after the summing LIF (each input ~60%
  of the threshold, 2.5 ms leak) matched the plain counts with one detector per pixel but fell
  behind them on a sparse grid, even with uneven inputs (measurements below).
- **D7, where the speed goes:** the memory only. The map learns from the bank's speed, one visual delay
  late and without the 20 ms smoothing.
  The bank reads the target's speed in the world (the recorded camera is still while the
  simulated eye moves), i.e. slip + the eye's own speed. The reaction keeps the slip from
  localiser positions: summed, it gives back the position error, so the gaze cannot drift.
- **D7, the read-out:** the slowest velocity the firing groups agree on (Claude's call,
  accepted by Sagi). In the 60 px window the pendulum target is
  mostly two long straight edges, and a straight edge fixes only the motion across it (the
  aperture problem): every direction within 90° of the edge's normal fires, each at normal
  speed / cos(angle). So 1 / speed is linear in the direction's unit vector; fitted over the
  directions that reach 30% of the strongest, weighted by their counts, it gives the normal
  velocity, capped at the slowest of their speeds; nothing unless two directions fire. This is
  the slow-speed prior of Weiss, Simoncelli & Adelson (2002), and like early human pursuit of a
  tilted line (Masson & Stone 2002; MT: Pack & Born 2001) it follows the motion across an
  edge; it lacks the later correction from line ends. A pendulum moves across its own length,
  so there the normal velocity is the true one. Computed directly, listed with D4's parts.

  It replaces a peak fit (a parabola through the strongest group and its neighbours), which
  picks an arbitrary point along a straight edge's ridge: on the simulated swings the bar has
  no texture events and no ends in the window, and the peak fit read mostly vertical speeds
  for a sideways swing. Median and rms speed error over the speed (`scripts/cogsci/
  bank_readouts.py`; simulated: first 8 s of the three 4 s swings; real: development runs,
  every second step), and synthetic compact targets (the test suite's disks and ringed disks,
  one event per pixel per edge, 50-1300 px/s; measured in a scratch harness):

  | Read-out | sim a | sim b | sim c | small_01 | wide_02 | wide_break | compact |
  |---|---|---|---|---|---|---|---|
  | peak fit | 1.87, 3.33 | 1.92, 3.11 | 2.41, 3.21 | 0.22, 0.48 | 0.15, 0.36 | 0.11, 0.29 | 0.12, 0.66 |
  | slowest agreed | 0.05, 0.07 | 0.04, 0.08 | 0.06, 0.14 | 0.19, 0.21 | 0.12, 0.13 | 0.08, 0.10 | 0.16, 0.34 |

  It reads 90-93% of the simulated steps (none at turnarounds slower than the bank's 50 px/s,
  where the peak fit read stray fast groups) and all real ones. Gain 0.98-1.02 on the pendulum
  (peak fit 1.02-1.09); 0.81 on compact targets, the cost of preferring the slowest reading,
  left as it is: no situation uses a compact target. Where a target moves along its own edge
  (S7) the bank reads only the motion across it; that is kept as part of the model and tested
  (S7).
  Also tried and dropped: weighting the counts by a fixed slow prior (rms 0.5-0.7 on the
  simulated swings at best, and poor on real runs once strong), the centre of the fan of directions, switching between the two read-outs by
  support (the switch misfires), keeping only an unbroken fan (fewer simulated steps read).
  The fan cut (0.3-0.5) and the weighting hardly matter.

  The detector's gate, measured with this read-out (median, rms): 1 ms is worse on compact
  targets (0.24, 0.44); 3 ms is a little better there (0.13, 0.23) and the same elsewhere; 4 ms
  has larger misses on the simulated swings (rms 0.12-0.23). The pendulum numbers do not move
  (0.18-0.19, 0.21-0.22 / 0.11-0.12, 0.13-0.15 / 0.08-0.09, 0.10), so the gate stays at 2 ms.
- **D7, the layout:** 16 directions × 15 speeds (50-1600 px/s), gated detectors on sites every
  4 px in the 60 px window: 709 sites × 480 neurons ≈ 340k, against ~40k in the whole MCSoC
  pipeline (one Loihi chip). The paper says it can be smaller at a cost in accuracy (sites
  every 8 px: 85k, with worse large errors on the slow swing). Fewer sites drop events;
  pooling pixels into one neuron, or a summing LIF, lose the timing (measurements below).

  Sites on a grid (`scripts/cogsci/grid_speed.py 60 10`, plain pair counts, 32 × 15, peak
  fit), median and rms of the speed error:

  | Sites every | Neurons | small_01 | wide_02 | wide_break |
  |---|---|---|---|---|
  | 1 px | 10.8M | 0.23, 0.51 | 0.14, 0.26 | 0.11, 0.23 |
  | 4 px | 681k | 0.25, 0.56 | 0.16, 0.36 | 0.13, 0.27 |
  | 8 px | 170k | 0.30, 0.70 | 0.19, 0.50 | 0.16, 0.39 |
  | 12 px | 78k | 0.43, 0.89 | 0.42, 0.79 | 0.28, 0.63 |
  | 16 px | 43k | 0.57, 1.07 | 0.37, 0.77 | 0.28, 0.74 |
  | model's input now | – | 0.40, 0.48 | 0.37, 0.47 | 0.35, 0.44 |

  At MCSoC scale the bank is no better than the input now: a sparse grid drops the events
  that miss its sites. 4 px keeps most of the gain at 1/16 of the neurons.

  The summing LIF against the plain counts (`scripts/cogsci/lif_pairs.py 60 10 0.6 2.5`, every
  pixel): small_01 median 0.18 against 0.23, rms 0.34 against 0.51; wide_02 0.16, 0.26 against
  0.14, 0.26; wide_break 0.15, 0.24 against 0.11, 0.22 (gain 1.06). 20-24% of its spikes are real pairs, the rest bursts at one pixel.

  Pooling instead (one neuron per 2 × 2 or 4 × 4 block, `lif_pairs.py 60 10 0.6 2.5 4
  32x15@1/2,32x15@1/4`)
  fails: gain 0.13-0.36, rms 0.73-0.94, 12-19% real pairs. Events from different pixels of a
  block coincide whatever the speed, so the neuron loses its timing.

  Sites on a grid with a smaller bank, plain counts against the summing LIF (`lif_pairs.py 60
  10 0.6 2.5 2 32x15@4,24x12@4,16x15@4,32x15@8`), median and rms:

  | Layout | Neurons | small_01 | wide_02 | wide_break |
  |---|---|---|---|---|
  | 32 × 15, 4 px, plain | 681k | 0.25, 0.56 | 0.16, 0.36 | 0.13, 0.27 |
  | 32 × 15, 4 px, LIF | 681k | 0.29, 0.54 | 0.25, 0.49 | 0.23, 0.45 |
  | 24 × 12, 4 px, plain | 408k | 0.23, 0.48 | 0.20, 0.41 | 0.14, 0.29 |
  | 24 × 12, 4 px, LIF | 408k | 0.29, 0.54 | 0.25, 0.49 | 0.25, 0.48 |
  | 16 × 15, 4 px, plain | 340k | 0.23, 0.52 | 0.15, 0.39 | 0.11, 0.26 |
  | 16 × 15, 4 px, LIF | 340k | 0.31, 0.59 | 0.27, 0.54 | 0.24, 0.51 |
  | 32 × 15, 8 px, LIF | 170k | 0.54, 0.97 | 0.40, 0.72 | 0.37, 0.71 |

  A smaller bank costs little (16 × 15 is as good as 32 × 15 in plain counts). On a sparse
  grid the summing LIF falls behind the plain counts, to rms no better than the input now:
  76-83% of its spikes are bursts, and with fewer sites they no longer average out.

  Uneven inputs, so that two partner events cannot fire it (16 × 15, 4 px): own 0.65 / partner
  0.45, 5 ms gives 0.28, 0.55 / 0.22, 0.46 / 0.19, 0.42; own 0.7 / partner 0.35, 6.5 ms gives
  0.26, 0.60 / 0.20, 0.72 / 0.16, 0.53. Better than even inputs, still short of the plain
  counts, so the detector becomes the gated neuron (decided).

  The gated neuron, 2 ms window (`lif_pairs.py 60 10 0.6 gate2 2 16x15@4,32x15@4,16x15@8`),
  median and rms; every spike is a real pair:

  | Layout | Neurons | small_01 | wide_02 | wide_break |
  |---|---|---|---|---|
  | 16 × 15, 4 px | 340k | 0.22, 0.48 | 0.15, 0.36 | 0.11, 0.29 |
  | 32 × 15, 4 px | 681k | 0.22, 0.49 | 0.17, 0.39 | 0.14, 0.34 |
  | 16 × 15, 8 px | 85k | 0.27, 0.61 | 0.18, 0.46 | 0.13, 0.38 |
  | model's input now | – | 0.40, 0.48 | 0.37, 0.47 | 0.35, 0.44 |

  It matches the plain counts. 16 × 15 is as good as 32 × 15.

  The window, measured with the pairs (32 × 15, peak fit; `bank_speed.py <radius> 32 15
  10,20,30`), median and rms of the speed error:

  | Radius, events | small_01 | wide_02 | wide_break | Lag |
  |---|---|---|---|---|
  | 40 px, 10 ms | 0.26, 0.57 | 0.16, 0.39 | 0.11, 0.25 | 2.5 ms |
  | 50 px, 10 ms | 0.24, 0.54 | 0.14, 0.28 | 0.12, 0.23 | 2.5 ms |
  | 50 px, 20 ms | 0.25, 0.54 | 0.15, 0.30 | 0.11, 0.25 | 7.5 ms |
  | 60 px, 10 ms | 0.23, 0.51 | 0.14, 0.26 | 0.11, 0.22 | 2.5 ms |
  | 60 px, 30 ms | 0.25, 0.51 | 0.15, 0.28 | 0.12, 0.26 | 12.5 ms |

  The time span barely matters: the pairs already reach back by their own delays, so 10 ms
  is as good as 20-30 at the least lag. 40 px is worse (it clips the target); 60 px is a little
  better than 50 (rms 0.51 against 0.54 on small_01) for 1.44x the pixels.

  Measured in plain maths with the chosen bank (`scripts/cogsci/bank_speed.py 50`, 20 ms of
  events, every other step of the three development pendulum runs). Two read-outs: the
  activity-weighted average, and a peak fit (a parabola through the strongest group and its
  two neighbours, in direction and in log speed), which is better for every detector. Speed
  error as a fraction of the speed, median and rms:

  | Detector (peak fit) | small_01 | wide_02 | wide_break | Gain |
  |---|---|---|---|---|
  | pairs with a delay (4 px, opponent) | 0.44, 0.58 | 0.16, 0.35 | 0.13, 0.32 | 1.04-1.06 |
  | moving sheet, 4 px cells | 0.25, 0.45 | 0.17, 0.34 | 0.13, 0.29 | 0.95-1.00 |
  | moving sheet, 1 px cells | 0.32, 0.46 | 0.18, 0.42 | 0.13, 0.40 | 0.99-1.02 |
  | fine search (no bank, reference) | 0.18, 0.41 | 0.11, 0.20 | 0.08, 0.18 | 0.98-1.00 |
  | model's input now (localiser + 20 ms smoothing, 20 ms lag) | 0.40, 0.48 | 0.37, 0.47 | 0.35, 0.44 | 1.0 |

  The 16 × 10 bank gives up about half of the fine search's gain (activity is broad around
  the peak, and 22.5° steps show). The sheet on 4 px cells is the best bank detector: 1.5-2.7x
  lower median error than the model's input now, at a third of the lag. Pairs match it on the
  wide swings but not on the smaller, slower one, read 4-6% fast, and their slowest detectors
  need events up to ~90 ms old.

  A finer bank, 32 directions × 15 speeds (`bank_speed.py 50 32 15`), peak fit, median and rms:

  | Detector | small_01 | wide_02 | wide_break | Gain |
  |---|---|---|---|---|
  | pairs with a delay | 0.25, 0.54 | 0.15, 0.30 | 0.11, 0.25 | 1.01 |
  | moving sheet, 1 px cells | 0.24, 0.44 | 0.16, 0.29 | 0.12, 0.30 | 0.98-1.01 |
  | moving sheet, 4 px cells | 0.28, 0.45 | 0.19, 0.31 | 0.15, 0.26 | 0.95-1.00 |

  The finer bank wins back about half of the lost gain. Pairs gain most (no longer fast,
  small_01 0.44 → 0.25) and now equal the 1 px sheet; the 4 px sheet no longer improves (its
  cells, not the bank, limit it). Best bank detectors: 1.6-3.2x lower median error than the
  model's input now. Pairs have the larger rare errors on small_01 (rms 0.54).

## Phases

### 1. Question and first design — Nov 21 – Nov 26

- [x] Sagi signs off `cogsci/materials/question.md`.
- [x] D1-D6 settled.
- [x] Download the CogSci template (2027 version, in `cogsci/paper/template/`; builds with MiKTeX).
- [ ] Sagi and Elishai create PCS accounts (by 2027-01-08, two weeks before our submission).

### 2. Reading — Nov 22 – Dec 6

Notes in `cogsci/materials/`, one file per topic; every paper used goes into
`BIBLIOGRAPHY.md` in the same change. Author lists and years below are from memory and are
**verified before citing**. Paywalled papers are not obtained: a number is used only if it comes
from a paper readable in full for free, or from a free paper that reports it; abstract-only
sources are used for trends, not numbers.

**Sagi's list: to understand the account and its rivals** (about 8 papers; on hold, Claude
summarises a paper when Sagi asks):

| Topic | Start with |
|---|---|
| How pursuit works, and its models | Robinson et al. 1986; Lisberger et al. 1987; a recent review (Kowler et al. 2019) |
| Prediction in pursuit, Barnes's account | Barnes 1991 (cited); Barnes & Asselman 1991; Barnes 2008 |
| Pursuit when the target vanishes | Becker & Fuchs 1985 |
| The clock account: rhythm as an entrained oscillator | Large & Jones 1999; Lakatos et al. 2008 |
| Keeping time with a beat | Repp 2005 |
| Learning from slip in the cerebellum | Lisberger's work on pursuit learning; Marr–Albus–Ito in a review |
| Prediction errors and surprise | Rao & Ballard 1999; Clark 2013 (cited) |
| A spiking model presented to this audience | Eliasmith et al. 2012 (Spaun) |

**Claude's list: the human numbers.** For each, the value, its spread, the stimulus (period,
amplitude, speed) and the source:

| Situation | Number wanted |
|---|---|
| Eye loop | visual delay (141 ± 15 ms, Brostek et al. 2017); eye plant time constant; eye acceleration per unit target velocity in the first ~100 ms of pursuit (sets the reaction, D1) |
| Start of motion | cycles until gain is near 1 and lag near 0 for a sinusoid; dependence on period |
| Steady motion | gain and lag across periods; where prediction stops working |
| Target hidden | how eye velocity decays through a gap, and over what time |
| Target stops | how long and how far the eye carries on after an unexpected stop |
| Rhythm changes | cycles to adapt after a step change in period |
| One odd cycle | whether the next cycle copies it |
| Unpredictable motion | gain and lag when the motion cannot be predicted (the floor) |

Also: CogSci papers from 2022–2026 modelling pursuit or rhythm prediction.

**Done when** each situation has at least one sourced number, or is dropped with the
reason noted, and the adjust-on values (D6) are sourced from free papers.

### 3. Build — Nov 24 – Dec 10

In order, each one tested before the next:

- [x] `pursuit/eye.py` and `pursuit/loop.py`, tested with a "perfect" memory that outputs the true
      target velocity. On the development pendulum runs (`scripts/cogsci/check_eye.py`, 100 ms
      delay): perfect memory gain 0.99, lag within 5 ms; reaction alone gain 0.80, lag ~260 ms.
- [x] Velocity rebuilt from the localiser (D2; `pursuit/velocity.py`). The learned velocity is
      clean (error 0.14-0.18x the speed on the development pendulum runs, against ~1x going in),
      so the positions-in fallback is not needed.
- [x] Clock memory (D3). On the three steady development pendulum runs the clock sits at
      0.98-0.99x the period; memory gain 0.97-1.01, lag 1-6 ms; eye gain 1.00-1.02
      (`scripts/cogsci/check_clock.py`). The velocity smoothing (+17 ms) and the map's own lead
      cancel, so nothing is added to the read-ahead.
- [x] Settings (D6).
- [x] Start-up, decided with Sagi (D3). No 3 s wait (it would have set S1's answer). Each clock
      is judged by how well its read-ahead one visual delay earlier matches what then arrives,
      averaged over 1 s; the best is chosen every step, and it moves the eye only while it
      beats assuming the target kept its speed. Steady runs: on 100% of the time, gain and lag unchanged. Clean sinusoids: the memory
      comes in at cycle 2.4 (0.8 s), 2.3 (1.2 s), 1.8 (2 s), 1.3 (4 s) and is then on 77-100%
      of the time; eye gain from then 0.84-1.11, except one overshoot of 1.30 in cycle 4 of
      the 0.8 s swing. That one is the map's fast start-up learning overshooting for a cycle
      (its own prediction reaches 1.12x the speed it learns from), as a repetitive controller
      with high gain does. Slower start learning, learning in proportion to the clock's swing,
      a map that stores speeds and three ways of handing over from the reaction each traded it
      for a dip of similar size at another period, so it is kept and reported under S1 as the
      model's start-up wobble (decided with Sagi).
- [x] Motion bank (D7; `pursuit/bank.py`). The gated detectors are counted event by event (a
      2 ms gate is finer than the 5 ms step). On the development pendulum runs it gives exactly
      the gated line of the D7 table (`scripts/cogsci/check_bank.py`), at ~12 ms of CPU per 5 ms
      step. The eye does not change what the bank reads, so each clip is read once
      (`scripts/cogsci/bank_speeds.py`; `make_sims.py` saves `speed`) and `follow(speed=...)`
      hands it to the memory one delay late. Read-out: the slowest velocity the firing groups
      agree on (D7). Bank error on the full simulated swings: median 0.04-0.06, rms 0.11-0.23 of
      their speed, 91-94% of steps read.
- [x] Sagi checks D6.

Code goes in `pursuit/`, tests in `tests/pursuit/`; `trajmem/` and `runs/paper/` stay as
the MCSoC paper left them (`cogsci/CLAUDE.md`).

### 4. Runs — Dec 7 – Dec 23 (paused Dec 14–17 for MCSoC)

The model and the reaction alone, same eye, same input. Outputs to `runs/cogsci/`, one script per situation
(`scripts/cogsci/`), every quoted number in `runs/cogsci/numbers.csv`.

| # | Situation | On | Measure |
|---|---|---|---|
| S1 | Start of motion | steady real runs | cycles until gain and lag settle |
| S2 | Steady motion (one period adjusts) | steady real runs; sim across periods | gain and lag; the period range where prediction holds |
| S3 | Target hidden 0.5, 1, 2 cycles, from 8 starts, 4 dampings | steady pendulum runs (`blank=`) | eye velocity through the gap, as a fraction of before |
| S4 | Target stops, 4 dampings | sim (no real run has a clean stop: the pendulum caught in `wide_break` stops only after 4 s of wild motion; there the near-still target gives few events, the localiser hops up to ~180 px and the eye jumps after it, so check the sim for the same after the stop) | how long and how far the eye carries on |
| S5 | Rhythm changes | the pendulum push run; sim period steps | cycles to adapt |
| S6 | One odd cycle | sim | how much of it shows up in the next cycle |
| S7 | Unpredictable motion | sim (random path) | gain and lag against the reactive path alone; also apart on stretches where the bar moves along itself and across it (the aperture problem, D7) |

S8 (surprise) is dropped (D5).

Real against simulated: S2 and S5 are also run on a simulation of the real clip (same period,
swing and change). The same answer on both is what lets the sim-only situations (S4, S6, S7)
stand. It is also the answer to "why simulate?": the human experiments move a dot by formula
too, a clean stop, one odd cycle or a period step on cue cannot be made with a real pendulum,
and the simulation goes through the same camera model and frozen localiser with the true
motion known exactly.

**Done when** every kept situation has a human number, a model number and a reaction-alone number.

### 5. Skeleton — Dec 18 – Dec 23

`cogsci/paper/` in the CogSci LaTeX template, anonymised from the first line. Written for
this audience, not copied from MCSoC. Six pages; references and the AI-use declaration extra:

| Section | Content | Pages |
|---|---|---|
| Abstract | the account, the model, the comparison with people, the outcome | — |
| 1 Introduction | following a repeating motion; prediction by an inner clock; why a working model helps | 0.6 |
| 2 Background | pursuit and its delay; prediction in pursuit; the clock account; rival accounts; what each implies | 0.8 |
| 3 Model | the eye loop; the front end in one paragraph (cited); the clock memory; one figure | 1.3 |
| 4 Method | the recordings and simulations; each situation and its human counterpart; units and match rule | 0.6 |
| 5 Results | the comparison table; one subsection per situation; figures for the gap and the rhythm change | 1.6 |
| 6 Discussion | where the model fits people, where it does not, and why; rival accounts; predictions for new experiments; limits (simulated eye, a catch-up rule not a saccade model, one target) | 0.9 |
| Declaration of Generative AI Use | tool name, version and purpose; outside the six pages. No acknowledgements at submission (anonymity) | — |

Stressed in the Introduction and Method: the adjust-on/test-on split (D6) is there because the
question is whether a model that works (reads the motion correctly and keeps the eye in step)
also behaves like people where it was never set to, not to fit people. The one adjust-on
point is where working well and people agree (gain ~1, no lag).

**Done when** Sagi has approved the outline with bullet points and sources per section.

### 6. Writing — Dec 24 – Jan 10

- Section by section; Claude writes a section only when Sagi names it, as with `paper/`.
  Status per section in `cogsci/PAPER_PROGRESS.md`.
- Suggested order: 3 Model → 4 Method → 5 Results → 2 Background → 6 Discussion →
  1 Introduction → Abstract.
- [ ] Full draft to Elishai by **2027-01-11**.

### 7. Revision and submission — Jan 11 – Jan 22

- [ ] Elishai's comments in.
- [ ] Anonymity check: no names, lab, university, funding, repo links or "our previous
      work"; file named `<first two title words>_<date>.pdf`; PDF metadata clean.
- [ ] Page check in the unchanged template: 6 pages, appendices inside them, fonts embedded,
      `anonymize=true`, no acknowledgements.
- [ ] Declaration of Generative AI Use written.
- [ ] Optional anonymised supplement (OSF) for what does not fit.
- [ ] Submit through PCS by **2027-01-22**.

## Calendar

| Dates | Main work | Also on |
|---|---|---|
| Nov 21–26 | question; design | reading starts |
| Nov 24–Dec 10 | build, reading | talk video due Dec 5 |
| Dec 7–13 | first runs | — |
| Dec 14–17 | — | MCSoC conference |
| Dec 18–23 | remaining runs, skeleton | — |
| Dec 24–Jan 10 | writing | draft to Elishai Jan 11 |
| Jan 11–22 | revision, submission | PCS accounts by Jan 8 |
