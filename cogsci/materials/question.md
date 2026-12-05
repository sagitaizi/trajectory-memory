# The CogSci question

Working note for the CogSci 2027 paper (`cogsci/PLAN.md`). Not paper text. Sources and how far
each was read: `cogsci/materials/reading-pursuit.md`; a source read only as an abstract or
through a review supports a trend, not a number.

## The question

When people follow a repeating motion with their eyes, the eyes soon move in step with it,
with almost no lag, so the brain must predict. One account: an inner **clock** falls into step
with the motion, and what to do at each point of the rhythm is learned.

> Built as a working spiking model that drives a simulated eye, how close does this account
> get to people's eyes, in which situations, and why?

## The situations

| # | What people do | What we measure in the model |
|---|---|---|
| S1 | **Start.** Eye speed builds up over the first 2-4 cycles of a repeating target (Barnes & Asselman 1991; trend). | Cycles until gain and lag settle. |
| S2 | **Steady.** On a 4 s sinusoid, gain 1.03 ± 0.09 and no lag (Brostek et al. 2017). Other periods: no sourced number yet. | Gain, lag, and the range of periods where they hold. |
| S3 | **Hidden.** On a sinusoid the eyes go on at the old rhythm (Whittaker & Eaholtz 1982), slowing, reversing and speeding up again as predicted (Kveraga et al. 2001); trend only. On a ramp, gain drops from 0.96 to 0.89 (Dowiasch et al. 2023). | Eye speed through gaps of 0.5, 1, 2 cycles. |
| S4 | **Stop.** On a sinusoid stopped without warning the eye goes on for 150-200 ms (Trillenberg et al. 1998); on a ramp it falls after ~100 ms, with a ~100 ms time constant (Robinson et al. 1986, via review). | How long and how far. |
| S5 | **Rhythm changes.** After an unexpected change of period the eye keeps the old timing for a while (Barnes & Asselman 1991; trend). | Cycles to adapt. |
| S6 | **One odd cycle.** The next movement follows the one before it (Barnes & Asselman 1991; trend). | How much of it carries over. |
| S7 | **Unpredictable motion.** On a sum of sines, gain 0.8-0.9 at the slowest part and ~0.5 at 3 Hz, lag growing with frequency (Soechting et al. 2010). | Gain and lag against the reaction alone; also apart where the bar moves along itself and across it. |

Expected of the model (to check, not assumed): after a change of rhythm the clock adapts
gradually (S5), and one odd cycle is mostly smoothed away (S6).

## Match or miss

Decided before the runs:

- **Match:** the model's value falls in the human range in the same units (gain, lag in
  ms, cycles), *or* shows the same trend (for example, slowing more in a longer gap).
  Where the human source gives only a trend, only the trend is compared.
- **Miss:** outside the range, or the opposite trend. Misses are reported, and the
  Discussion says which part of the model causes each.
- The model is adjusted on steady following (S2 at 4 s) and tested on everything else. The
  question is whether a model that works (reads the motion and keeps the eye in step) also
  behaves like people where it was never set to; there, working well and people agree. Only
  test situations count as a match or a miss; the split is fixed before the runs.
- Every situation is also run with the reaction alone (the same eye without the memory), to
  show what the memory adds.
- The hidden target (S3) is tested as a trend, over a range of dampings, since no human
  number exists for a repeating target.
- A situation with no human number or trend we can source is dropped, with the reason noted.

## Predictions for new experiments

Examples, to check on the model first:

- The eye through a gap should improve with the number of cycles seen before it, and stop
  improving once the rhythm is locked on.
- After a change in period, the path's *shape* should carry over while its *timing* adapts.

## What we do not claim

- That the brain uses this mechanism: we show what the account does when built and where it
  agrees with people. A mixed outcome is reported as one.
- A realistic eye: the eye is simulated (a delay and a plant), with a simple catch-up rule
  (jumps and a weak pull on position error), not a model of saccades; the camera is fixed and the retinal image is the target's position minus the gaze.
- That the localiser is biological: it stands in for early vision, is trained by
  backpropagation on simulation, and its output is described as a population code over
  image position (not "place cells"). The claims are about the memory only.
