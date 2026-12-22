# Trimming in detail

This page goes through the five steps of a trimming one by one: how the scan
of the step is taken, how its result is computed, and what can be changed
when the result is not good. For a first trimming,
[Trimming a detector](trimming.md) is enough.

## What all steps share

### Acquisition and analysis

Every step has two halves. The detector half records a scan into the run
file ([`trimming.acquire`](reference/trimming/acquire.md)). The analysis
half turns the recorded scan into results and writes them back
([`trimming.analysis`](reference/trimming/analysis.md)). The analysis needs no
detector and no `slsdet`.

This is why a step can be analysed again later, on another machine and with
other parameters:

```bash
mythencal trim trim.toml -a
```

The same from Python:

```python
from mythencal.trimming.run import TrimRun
from mythencal.trimming.analysis import analyze

run = TrimRun("standard_defaultGain_8000eV_103.h5")
run.set_config(nsigma=4)
analyze(run, ["threshold"])
```

### How a scan is taken

All four scans are taken by the same loop,
[`acquire.scan`](reference/trimming/acquire.md). The scan of the detector
itself is switched off; the program steps the value and takes one frame per
step:

1. Set the value: a DAC (`vth1`, `vtrim`) or the trimbit of all channels.
2. Wait 50 ms for the DAC to settle.
3. Start the detector, wait for the exposure time, then until the detector
   is idle.
4. Read the frame of every module from the ZMQ stream of the receiver.

Each step starts by setting up the detector from the run file (exposure
time, high voltage, `vicin`, gain and settings, then
[`vrpreamp` and `vrshaper`](configuration.md#vrpreamp) if they are
given), so a step does not depend on what ran before it.

Only the first counter is used for the scans: counter 0 is enabled, its
threshold `vth1` is the one that is scanned or set, and the thresholds of
the other two counters are parked at 2800. The trimbit files get the same
trimbit and the same threshold for all three counters.
<!-- TODO: add reason for using only first counter -->

A frame that does not arrive is stored as zeros and marked in the `valid`
dataset of the scan. The analysis prints a warning that names the module and
the step of every lost frame.

With [`verbose`](configuration.md#verbose) the timing of every scan is
printed: the exposure, the settling time and what is left over as overhead
per step.

### Exposure times

Every scan can have an exposure time of its own. The target counts and the
S-curves come from the threshold scan; before they are compared with another
scan they are multiplied by the ratio of the two exposure times.

### The state of a step

Every step has a status in the run file:

| Status | Meaning |
|---|---|
| `missing` | the step has not been run |
| `acquired` | the scan is recorded, there are no results yet |
| `done` | the results are up to date |
| `stale` | an earlier step was run again after these results were made |

Writing the scan or the results of a step marks the results of all later
steps as stale, and a step refuses to run on stale or missing results of an
earlier one. So after a change to one step, run it again together with the
steps after it.

A recorded scan also remembers what it was taken with (the target threshold,
the vtrim, the trimbits). When these no longer match the current results,
the scan cannot be analysed and has to be taken again. With
[`analyze_only`](configuration.md#analyze_only) and
[`force`](configuration.md#force) it is analysed all the same, with a
warning.

## Step 1: `threshold`

The step finds the target threshold of every module and the target counts of
every channel. Target threshold and target counts are explained below.

### The scan

A threshold scan of the untrimmed detector: trimbits 0 for all channels,
`vtrim` at 2800, and `vth1` stepped over
[`threshold_scan`](configuration.md#threshold_scan) with the exposure time
[`exptime`](configuration.md#exptime).

The step also starts the run: the run file is created from the configuration
and the state of the detector, and an existing file with the same name is
replaced.

### The S-curve fit

The counts of every channel against the threshold are fitted with an S-curve
([`fit_scurve`](reference/fit_scurve.md)):

```text
y(th) = A/2 * (1 + erf((flex - th) / (noise * sqrt(2)))) * (1 + cs * (flex - th)) + p0 + p1 * th
```

`flex` is the inflection point, which is the threshold of the channel in
DAC, `noise` the width of the edge, `A` the plateau, `cs` the slope of the
plateau from charge sharing, and `p0 + p1 * th` a linear baseline.

All channels of a module are fitted in one multi-threaded call of the
variable-projection solver of `aare`. A channel has no fit when the fit
fails or a parameter ends on its limit. The limits are 5 to 200 DAC for the
noise and the range of the scan for the inflection point.

### The noise cut

Towards the low end of the scan the counts run into the noise peak. Those
points must stay out of the fit, or they pull the fitted threshold up. There
are two ways to cut them.

**Automatic**, the default. The cut comes from the data:

1. The median over all channels of the module gives one curve. On it the
   S-curve edge is found where the curve is steepest. A step in front of the edge
   (another line of the spectrum) and the noise peak behind it are told
   apart from the S-curve edge by their counts growing by more than a factor
   4 within 30 DAC. This does not happen when climbing an S-curve edge.
   <!-- TODO: for the noise it's clear but how is "A step in front of the edge"  told apart from the S-curve ?? -->
2. A plateau window of 30 DAC is placed 3.5 edge widths below the edge.
3. Every channel is followed from that window towards the noise. A straight
   line through its plateau points is extended point by point, and the range
   ends where two points in a row lie more than 4 standard deviations above
   the line.
4. The fit stops a safety margin before that point: 4 times the distance
   over which the noise doubles, or 30 DAC when the scan shows too little of
   the noise to measure it.

<!--the "Auttomatic" secion confuses me in general, what is the amplitude here ? 'A' from the fit ? -->
The amplitude may lie between 0.1 and 4 times the plateau estimated from the
window, which leaves room for the strips at the module edges that count
about twice as much as the others.

**Expected plateau**, with [`nph`](configuration.md#nph) in the
configuration. The fit range ends 10 DAC before the counts exceed twice
`nph`, and the amplitude is limited to 0.1 to 2 times `nph`. The result
depends on the number: too high and noise points enter the fit, too low and
the plateau or the whole channel is lost.

### The results


The **target threshold** is the `vth1` setting at which all channels of a module
will have the same threshold once the module is trimmed. It is computed from the
fitted thresholds (median of inflection points) and their rms of the module's channels,
without the masked ones:

```text
target threshold = median + nsigma * rms
```
<!--question: is the trimming then also valid for other thresholds than the target threshold? 
    If 'no'  -> this should be commented here, how much deviation from target th is ok ..
    if 'yes' -> should also be commented here, why is it valid ?
-->

with nsigma from the configuration (default 3).

It is not put above the highest fitted channel, nor above 2500. The trimbits
move the threshold of a channel in one direction only, so the target lies at
the end of the distribution that nearly every channel can be moved to.

<!--does "half the plateau + baseline" not contradict the sentence above (also before my edit) "On it the S-curve edge is found as a peak of the slope" ? -->
The **target counts** of a channel are the value of its fitted curve at its
own inflection point: half the plateau plus the baseline. When the trimming
has moved the inflection point of the channel to the target threshold, the
channel counts this many with the detector at the target threshold. This is
what the next two steps look for. A channel without a fit and a masked
channel get the median of the others.

### What can be changed

| To change | Key | Needs |
|---|---|---|
| Range and step of the scan | [`threshold_scan`](configuration.md#threshold_scan) | a new run |
| Counts per step | [`exptime`](configuration.md#exptime) | a new run |
| How far the target lies from the median | [`nsigma`](configuration.md#nsigma) | analysis only |
| The noise cut | [`nph`](configuration.md#nph) | analysis only |
| Channels that are left out | [`[chanmask]`](configuration.md#chanmask) | analysis only |
| Leave out the channels without a fit | [`mask_failed_fits`](configuration.md#mask_failed_fits) | analysis only |

- The scan should reach from the baseline above the edge down into the
  noise, so that the automatic cut finds both. It needs at least 12 points.
- A warning is printed when more than 5 % of the channels of a module have
  no fit. Look at the scan first: `verbose = true` prints what the automatic
  cut found (edge, plateau window, noise onset, margin). When the cut is
  wrong for a module, give that module an `nph`.
- A warning is printed when the median target counts of a module are below
  1000\. The counts set the statistical error of everything that follows; a
  longer `exptime` is the remedy.
- A larger `nsigma` puts the target further up, so that more channels can
  reach it. The price is that trimbits have further to go and might require a 
  larger `vtrim` which increases the spread left after trimming.

A change to the target threshold makes the vtrim and trimbit scans unusable,
since they were taken at the old one: run the later steps again with the
detector.

## Step 2: `vtrim`

The step finds one `vtrim` per module. The `vtrim` DAC sets how far a
trimbit moves the threshold; it has to be strong enough that trimbit 63
brings nearly every channel to its target.

### The scan

Trimbits are set to 63 for all channels, `vth1` is at the target threshold of each module.
The `vtrim` DAC is stepped over
[`vtrim_scan`](configuration.md#vtrim_scan) with the exposure time
[`exptime_vtrim`](configuration.md#exptime_vtrim).

### The result

The scan is walked from its high end, where the trimbits have the least
effect, downwards. For every channel the first `vtrim` is taken at which its
counts exceed its target counts. A channel that never gets there in the scan
is left out of what follows, as is a channel that gets there at the last
point only.

For every channel this gives the weakest `vtrim` at which trimbit 63 brings
it to its target. The module gets

```text
vtrim = median - nsigma_vtrim * rms
```

of those values, but not below the lowest of them. A lower `vtrim` makes 
the trimbits stronger. At the median, trimbit 63 is enough for only half
the channels. Going `nsigma_vtrim` rms below the median makes the trimbits 
strong enough for the channels in the tail as well. Going below the lowest
channel would make them stronger than any channel needs.

When there is no channel to go by, the `vtrim` is 800 and a warning says so.

### What can be changed

| To change | Key | Needs |
|---|---|---|
| Range and step of the scan | [`vtrim_scan`](configuration.md#vtrim_scan) | the step run again |
| Counts per step | [`exptime_vtrim`](configuration.md#exptime_vtrim) | the step run again |
| How far the vtrim lies from the median | [`nsigma_vtrim`](configuration.md#nsigma_vtrim) | analysis only |
| A vtrim of your own | [`vtrim`](configuration.md#vtrim) | the step run again |

- The scan gives one number per module, so it needs few counts. Once the
  region is known, a narrower `vtrim_scan` with a finer step is faster and
  more precise than the full range.
- With a fixed [`vtrim`](configuration.md#vtrim) for every module the step
  takes no scan at all. A list with `"auto"` entries fixes some modules and
  leaves the others to the scan.
- A warning is printed when more than 5 % of the channels never reach their
  target in the scan. Either the scan does not go low enough, or the target
  threshold is too far away for these channels.
- A warning is printed when more than 5 % of the channels reach their target
  below the chosen `vtrim`. These channels will end at trimbit 63 without
  reaching the target; a larger `nsigma_vtrim` lowers the `vtrim`.

`mythencal plot RUN.h5 --vtrim` shows, per module, where the channels reach
their target and where the chosen `vtrim` lies in that distribution.

A new `vtrim` makes the trimbit scan unusable: run the `trimbits` step and
the ones after it again with the detector.

## Step 3: `trimbits`

The step finds the trimbit of every channel.

### The scan

`vth1` at the target threshold and `vtrim` at the value of step 2, and the
trimbit of all channels stepped from 0 to 63 with the exposure time
[`exptime_trimbits`](configuration.md#exptime_trimbits). The counts of a
channel rise with the trimbit, and the trimbit wanted is the one at which
they reach the target counts.

With a [`trimbit_step`](configuration.md#trimbit_step) above 1 not every
trimbit is scanned. A step that does not end on 63 leaves a few trimbits
over, and the scan is centred in the range: 1, 5, ... 61 in steps of 4.

### The fit

By default the trimbit comes from a fit of the scan around the target
([`analysis.find_trimbits`](reference/trimming/analysis.md)):

1. **Find the crossing.** A running mean of the counts, made monotone, gives
   the scan point nearest to where the channel crosses its target counts.
2. **Turn counts into thresholds.** The S-curve of the channel from step 1,
   scaled to the exposure of this scan, is inverted: the counts of a scan
   point become the threshold at which the channel would count them. This
   equivalent threshold is close to a straight line in the trimbit, where
   the counts themselves bend.
3. **Fit a line.** A straight line is fitted to the equivalent threshold of
   the points within 7 trimbits on either side of the crossing, and at least
   3 points on either side when the step is coarse. Only points on the edge
   of the S-curve are used, between 3 % and 97 % of the plateau, weighted
   with their Poisson error.
4. **Read off the trimbit.** It is where the line is at the threshold of the
   target counts, rounded to a whole trimbit.

Because the result is read off a line, trimbits between the scan points can
be chosen, and so can those up to one scan step beyond the ends of the scan.

Channels that cannot be treated this way:

| Channel | Trimbit |
|---|---|
| No S-curve from step 1 (masked, or the fit failed) | from a straight line through the counts, within 4 trimbits of the crossing |
| Fewer than 2 points on the edge, or a line without slope | the crossing of the running mean |
| Never reaches its target | the end of the range, 63 |
| Above its target from the start | the start of the range, 0 |

With [`fit_trimbits = false`](configuration.md#fit_trimbits) there is no
fit: the trimbit is the first scanned one at which the counts exceed
`target - sqrt(target)` and at which the next point does too. Only scanned
trimbits are chosen then.

### What can be changed

| To change | Key | Needs |
|---|---|---|
| Step of the scan | [`trimbit_step`](configuration.md#trimbit_step) | the step run again |
| Counts per step | [`exptime_trimbits`](configuration.md#exptime_trimbits) | the step run again |
| Fit or first trimbit above a cut | [`fit_trimbits`](configuration.md#fit_trimbits) | analysis only |

- The fit uses several points around the target, so the scan gets by with
  about a tenth of the exposure of the threshold scan per step. A coarser
  step with the same exposure per step saves time.
- A warning is printed when the median trimbit of a module is outside 16 to
  47: the `vtrim` does not suit the module. A high median means the trimbits
  are too weak, a low one that they are too strong. Change
  [`nsigma_vtrim`](configuration.md#nsigma_vtrim) or give a
  [`vtrim`](configuration.md#vtrim), and run the steps from `vtrim` on
  again.
- A warning is printed when more than 5 % of the channels are at trimbit 63.
  They did not reach their target: lower the `vtrim`, or lower the target
  with a smaller [`nsigma`](configuration.md#nsigma).
- A warning is printed when more than 5 % of the channels are at trimbit 0.
  They were above their target without trimming: raise the target with a
  larger `nsigma`.

The width of the fit windows and the fraction of the edge that is used are
constants at the top of
[`trimming.analysis`](reference/trimming/analysis.md) (`TRIMBIT_FIT_WINDOW`
and the ones next to it), not keys of the configuration file.

## Step 4: `trimfile`

The step takes no scan. It writes one trimbit file per module and loads the
files into the detector.

The thresholds of all three counters are set to the target threshold of the
module and `vtrim` to the value of step 2. The DACs are then read back from
the detector and written with the gain capacitor bits and the trimbits; the
trimbit of a channel is repeated for its three counters.

The files are written next to the run file, with the ending `.sn<serial>`
in place of `.h5`, and what went into them is recorded in the run file. The
layout of a file and the names of the files are described in
[Trimbit files](trimbit-files.md).

Without a detector (`analyze_only`) the files are written from the DACs that
were stored when the run was created, with `vth1`, `vth2`, `vth3` and
`vtrim` replaced by the results. They are not loaded, and an existing file
with other contents is only replaced with
[`force`](configuration.md#force).

To put the files in the settings folder of the detector, see
[`mythencal copytrim`](trimming.md#quick-start).

## Step 5: `verify`

The step measures the trimming. It changes nothing in the trimbit files.

### The scan

The trimbit files of step 4 are loaded, and `vth1` is scanned as in step 1
with the exposure time
[`exptime_verify`](configuration.md#exptime_verify). The range is that of
the threshold scan moved up by 100 DAC, since the thresholds of the
channels have moved up to the target; the step is
[`verify_step`](configuration.md#verify_step).

After the scan the three counters are enabled again and the trimbit files
are loaded once more, which leaves the detector in the trimmed state.

### The result

The scan is fitted as in step 1, with the same noise cut. The table of the
step compares, per module, the fitted thresholds with those of step 1:

| Column | Meaning |
|---|---|
| `target` | the target threshold of step 1 |
| `median` | median fitted threshold with the trimbits loaded |
| `offset` | `median` minus `target` |
| `rms before`, `rms after` | spread of the thresholds in step 1 and now |
| `outliers` | channels more than 5 sigma from the median of their module |

### What can be changed

| To change | Key | Needs |
|---|---|---|
| Step of the scan | [`verify_step`](configuration.md#verify_step) | the step run again |
| Counts per step | [`exptime_verify`](configuration.md#exptime_verify) | the step run again |

Warnings are printed when:

- the rms after trimming is more than half the rms before,
- the trimmed threshold is further from the target than half the rms before,
- more than 5 % of the channels are outliers, or have no fit.

A trimming that fails here is repaired in the earlier steps. Few counts in
the threshold scan, a `vtrim` that does not suit the module and channels at
the ends of the trimbit range are the usual causes, and each has its own
warning in the step that causes it.

`mythencal plot RUN.h5` shows the thresholds before and after trimming for
every channel.

## Running steps again

A step is run again by leaving the earlier ones out of
[`steps`](configuration.md#steps); the steps are then run on the existing
run file. What a change needs:

| Change | Run again |
|---|---|
| `exptime`, `highvoltage`, `vicin`, `settings`, `vrpreamp`, `vrshaper`, `threshold_scan` | everything, as a new run |
| `nsigma`, `nph`, `[chanmask]`, `mask_failed_fits` | `threshold` with `analyze_only`, then the later steps with the detector if the target threshold changed |
| `vtrim_scan`, `exptime_vtrim` | `vtrim` and the later steps |
| `nsigma_vtrim`, `vtrim` | `vtrim` (with `analyze_only` if only `nsigma_vtrim` changed), then the later steps with the detector |
| `trimbit_step`, `exptime_trimbits` | `trimbits`, `trimfile`, `verify` |
| `fit_trimbits` | `trimbits` with `analyze_only`, then `trimfile` and `verify` with the detector |
| `verify_step`, `exptime_verify` | `verify` |

A new run with the [`findex`](configuration.md#findex) of an existing one
replaces its run file. Give the run a new index to keep the old one for
comparison.
