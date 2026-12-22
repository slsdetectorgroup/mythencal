# Configuration file

A trimming is described by one [TOML](https://toml.io) file, which is what
`mythencal trim` and `mythencal plot` take:

```bash
mythencal trim --example > trim.toml    # a file to start from
mythencal trim trim.toml
```

The file is checked before the detector is touched: an unknown key, a
missing one or a value that cannot be right stops the program with a message
that names it.

## Overview

Top-level keys:

| Key | Type | Default | What it sets |
|---|---|---|---|
| [`energy`](#energy) | number | required | X-ray energy in eV, for the file names |
| [`exptime`](#exptime) | number | required | Exposure time in s of the threshold scan, and of the scans without their own |
| [`exptime_vtrim`](#exptime_vtrim) | number | `exptime` | Exposure time of the vtrim scan |
| [`exptime_trimbits`](#exptime_trimbits) | number | `exptime` | Exposure time of the trimbit scan |
| [`exptime_verify`](#exptime_verify) | number | `exptime` | Exposure time of the verify scan |
| [`findex`](#findex) | integer | required | Index of the run, the last part of the file names |
| [`fpath`](#fpath) | string | required | Folder the run files and trimbit files go to |
| [`highvoltage`](#highvoltage) | integer | `200` | Bias voltage in V |
| [`vicin`](#vicin) | integer | `1500` | The `vicin` DAC |
| [`vtrim_scan`](#vtrim_scan) | 3 integers | `[0, 2800, 20]` | Start, stop and step of the vtrim scan |
| [`trimbit_step`](#trimbit_step) | integer | `1` | Step of the trimbit scan, which covers the trimbits 0 to 63 |
| [`verify_step`](#verify_step) | integer | step of `threshold_scan` | Step of the verify scan in DAC |
| [`nsigma`](#nsigma) | number | `3` | Target threshold: median + `nsigma` rms |
| [`nsigma_vtrim`](#nsigma_vtrim) | number | `3` | Vtrim: median - `nsigma_vtrim` rms |
| [`vtrim`](#vtrim) | integer, list or `"auto"` | from the scan | A fixed vtrim in place of the one from the vtrim scan |
| [`fit_trimbits`](#fit_trimbits) | true/false | `true` | Trimbit from a fit of the trimbit scan |
| [`nph`](#nph) | number, list or `"auto"` | automatic | Expected plateau counts for the noise cut of the S-curve fit |
| [`mask_failed_fits`](#mask_failed_fits) | true/false | `false` | Mask the channels whose S-curve fit fails in the threshold scan |
| [`steps`](#steps) | list of strings | required | The steps to run |
| [`analyze_only`](#analyze_only) | true/false | `false` | No detector: compute the results again from the recorded scans |
| [`force`](#force) | true/false | `false` | With `analyze_only`: use scans taken with other settings, replace trimbit files |
| [`write_raw`](#write_raw) | true/false | `false` | Let the receiver write raw files as well |
| [`plot`](#plot) | true/false | `true` | Show the figures of the steps |
| [`verbose`](#verbose) | true/false | `false` | Print the details of the fits and the timing of the scans |

Tables:

| Table | Keys | What it sets |
|---|---|---|
| [`[chanmask]`](#chanmask) | one per module number | Channels left out of the analysis |
| [`[[gains]]`](#gains) | [`gain`](#gain), [`settings`](#settings), [`threshold_scan`](#threshold_scan); optional [`vrpreamp`](#vrpreamp), [`vrshaper`](#vrshaper) | One block per gain mode to trim; at least one is required |

!!! note "Order in the file"

    TOML reads every key that follows a `[table]` header as part of that
    table. Put the top-level keys first and `[chanmask]` and `[[gains]]` at
    the end of the file.

## Run and detector

### `energy`

X-ray energy in eV. It is not used in the analysis, only in the names of the
run file and the trimbit files; `mythencal copytrim` takes the settings
folder `<settings>/<energy>eV/` from it.

### `exptime`

Exposure time in seconds of every step of the threshold scan, and of the
other scans unless they have their own. Must be above 0.

The threshold scan sets the target of every channel, so it is the scan that
needs the most counts for an accurate trimming; see
[where the measuring time goes](trimming.md#where-the-measuring-time-goes).

### `exptime_vtrim`

### `exptime_trimbits`

### `exptime_verify`

Exposure time in seconds of the vtrim, trimbit and verify scan; left out,
that scan has `exptime`. The target counts of the threshold scan are scaled
to the exposure of the scan they are compared with, so the times are free to
choose.

```toml
exptime = 0.3
exptime_vtrim = 0.02
exptime_trimbits = 0.05
exptime_verify = 0.1
```

### `findex`

Index of the run, a whole number: the last part of the file names. A new run
with the index of an existing one replaces its run file.
`mythencal copytrim --findex` copies the trimbit files of every energy
trimmed with one index.

### `fpath`

Folder for the results. Each gain mode gets a folder of its own below it,
see [files](#files).

### `highvoltage`

Bias voltage in V. Default `200`.

### `vicin`

Value of the `vicin` DAC. Default `1500`.

## Scans

A scan is given as `[start, stop, step]` in whole numbers, the stop
included. The sign of the step has to match the direction from start to
stop. The range of the threshold scan belongs to the gain mode, see
[`threshold_scan`](#threshold_scan). The trimbit scan always covers the
trimbits from 0 to 63 and has its step only.

### `vtrim_scan`

The vtrim scan of step 2, taken with trimbits 63 at the target threshold.
Default `[0, 2800, 20]`. It has to stay within 0 to 2800 and end on its
stop.

### `trimbit_step`

Step of the trimbit scan of step 3, a whole number from 1 to 8. Default `1`.
The scan covers the trimbits 0 to 63 in steps of this. A step that does not
end on 63 leaves a few trimbits over, and the scan is centred in the range
so that they are shared between its two ends:

| `trimbit_step` | Scanned trimbits | Points |
|---|---|---|
| `1` | 0, 1, ... 63 | 64 |
| `2` | 0, 2, ... 62 | 32 |
| `3` | 0, 3, ... 63 | 22 |
| `4` | 1, 5, ... 61 | 16 |
| `5` | 1, 6, ... 61 | 13 |
| `6` | 1, 7, ... 61 | 11 |
| `7` | 0, 7, ... 63 | 10 |
| `8` | 3, 11, ... 59 | 8 |

```toml
trimbit_step = 4
```

Whatever the step, every trimbit from 0 to 63 can be chosen. The fit of the
scan takes the scan points within 7 trimbits on either side of the target,
and at least 3 points on either side when the step is coarse:

| `trimbit_step` | Points on either side | Trimbits on either side |
|---|---|---|
| `1` | 7 | 7 |
| `2` | 4 | 8 |
| `3` | 3 | 9 |
| `4` | 3 | 12 |
| `8` | 3 | 24 |

Of these only the points on the edge of the S-curve are used. A channel
without S-curve is fitted with a straight line through its counts, within 4
trimbits and at least 1 point on either side. Trimbits between the scan points are chosen as
well, and so are those beyond the ends of the scan: after a scan from 1 to
61 a channel can still get 0 or 63. With [`fit_trimbits`](#fit_trimbits) switched off
only the scanned trimbits are chosen.

A coarser scan with the same exposure per step saves time: the trimbits
depend on the exposure summed over the points around the target more than on
their number.

### `verify_step`

Step of the verify scan in DAC, a whole number above 0. Left out, it is the
step of the threshold scan. The verify scan has the range of the threshold
scan, moved up by 100 DAC.

## Analysis

These keys do not change what is recorded. They can be changed on an
existing run: the steps that are analysed again use the new values, and a
note says what changed.

### `nsigma`

The target threshold of a module is the median of the fitted thresholds of
its channels plus `nsigma` times their rms. Default `3`.

### `nsigma_vtrim`

The vtrim of a module is the median of the vtrim at which its channels reach
their target with trimbits 63, minus `nsigma_vtrim` times their rms.
Channels that never reach their target are left out. Default `3`.

### `vtrim`

A fixed vtrim, 0 to 2800, in place of the one chosen from the vtrim scan.
Give one number for all modules, or a list with one entry per module; an
entry `"auto"` leaves that module to the scan. Left out, every module gets
the vtrim of the scan.

```toml
vtrim = 1100                  # all modules
# vtrim = [1100, "auto"]      # or one entry per module
```

The value is put in by the `"vtrim"` step, which stays among the
[`steps`](#steps). With a vtrim for every module that step takes no scan,
and a vtrim scan the run file has from before is removed. Otherwise the scan
is taken as usual, and the table of the step still shows where the channels
of a module with a fixed vtrim reach their target.

On an existing run the vtrim changes when the `"vtrim"` step is run again,
followed by the steps after it. Without `"vtrim"` among the steps, a vtrim
that differs from the one of the run stops the program.

### `fit_trimbits`

With `true` (the default) the trimbit of a channel comes from a fit of its
trimbit scan around the target counts, using the S-curve of the channel from
the threshold scan. With `false` it is the first trimbit with counts above
target - sqrt(target).

### `nph`

Expected counts on the plateau of the S-curves, for the noise cut of the
fit. Left out, the cut is taken from the data, which is the recommended way.
To force a cut give one number for all modules, or a list with one entry per
module; an entry `"auto"` leaves that module automatic.

```toml
nph = 3000                          # all modules
# nph = [3000, 1200, "auto", 1200]  # or one entry per module
```

## Steps and output

### `steps`

The steps to run, any of `"threshold"`, `"vtrim"`, `"trimbits"`,
`"trimfile"` and `"verify"`. They are run in the order of the trimming,
whatever their order in the list.

With `"threshold"` a new run is started. Without it the steps are run on the
existing run file, so a step is repeated by leaving out the ones before it:

```toml
steps = ["trimbits", "trimfile", "verify"]
```

### `analyze_only`

With `true` no detector is used: the results of the steps are computed again
from the scans in the run file. Default `false`.

The option `-a` (`--analyze-only`) of `mythencal trim` does the same without
a change to the file:

```bash
mythencal trim trim.toml -a
```

### `force`

Only with `analyze_only`. Analyse a scan although it was taken with settings
that no longer match the results of the earlier steps, and replace trimbit
files that exist with other contents. Default `false`.

The option `-f` (`--force`) of `mythencal trim` does the same: `mythencal
trim trim.toml -af`. The options switch the two keys on; a `true` in the
file stays.

### `write_raw`

Let the receiver write its raw files as well. The scans are stored in the
run file either way. Default `false`.

### `plot`

Show the figures of the steps. Default `true`.

### `verbose`

Print the details that only matter when something went wrong: the noise cut
of the fits and the timing of the scans. Default `false`.

### `mask_failed_fits`

With `true` the channels whose S-curve fit fails in the threshold scan are
added to the masked channels: the steps that follow leave them out, like the
channels of [`[chanmask]`](#chanmask). The threshold step prints which
channels were added, and the tables of the later steps count them as masked.
Default `false`.

```
  mask_failed_fits: 5 channels whose fit failed were added to the mask; as lines of [chanmask]:
  0 = [17, [640, 643]]
  1 = [1279]
```

The channels are printed as lines of `[chanmask]`, one per module: copy them
there to leave the channels out for good. A module that already has a line
in `[chanmask]` takes the new entries into that line, since a module can
only be given once.

The channels are found again each time the threshold step is analysed, and
kept in the run file apart from `[chanmask]`, which stays as it is in the
configuration file. Switching the key off takes effect when the threshold
step is analysed again.

## `[chanmask]`

Channels left out of the analysis. One key per module, the module number,
with a list of channels: single channels, or ranges `[first, last]` with the
last channel not included. Modules that are not listed have none.

Example:

```toml
[chanmask]
0 = [[512, 578], 700, [1152, 1280]]
2 = [[256, 384]]
```

(Channels 512-577,700 and 1152-1279 of module 0 and channels 256-383 of module 2
are left out in the analysis.)

## `[[gains]]`

One block per gain mode to trim. Each block has the keys `gain`, `settings`
and `threshold_scan`, and may have `vrpreamp` and `vrshaper`. A combination
of gain and settings can only be given once.

```toml
[[gains]]
gain = "defaultGain"
settings = "standard"
threshold_scan = [1400, 900, -5]

[[gains]]
gain = "highestGain"
settings = "highgain"
threshold_scan = [2400, 900, -5]
```

### `gain`

The gain mode: `"defaultGain"`, `"highestGain"`, `"lowGain"`,
`"superHighGain"` or `"lowestGain"`.

### `settings`

The detector settings: `"standard"`, `"fast"` or `"highgain"`.

### `threshold_scan`

`[start, stop, step]` of the threshold scan of step 1 in DAC, and, moved up
by 100 DAC, of the verify scan. The scan should reach from the baseline
above the S-curve edge down to where the counts run into the noise, so that
the automatic noise cut can find both.

### `vrpreamp`

Optional. Loading the settings sets the DACs `vrpreamp` and `vrshaper` on
the detector (with the
defaults of the detector server: 1100 and 1280 for `"standard"`, 300 and
1500 for `"fast"`, 1300 and 1100 for `"highgain"`). A value given here, a
whole number from 0 to 4095, is set after the settings at the start of every
step and so replaces the one of the settings; a DAC that is left out keeps
it.

```toml
[[gains]]
gain = "defaultGain"
settings = "standard"
threshold_scan = [1400, 900, -5]
vrpreamp = 1200
```

The trimbit files are written with the DACs of the detector, so they hold
the values given here. The name of the run and the folder that
`mythencal copytrim` copies the files to do not: they are made of the
settings, gain and energy only.

### `vrshaper`

Optional. As [`vrpreamp`](#vrpreamp), for the `vrshaper` DAC.

## Files

Each gain mode has a run file of its own. Its name is made of the
configuration:

```text
<fpath>/<settings>/<gain>/<settings>_<gain>_<energy>eV_<findex>.h5
```

The trimbit files are written next to it, one per module, with the ending
`.sn<serial>` in place of `.h5`; see [Trimbit files](trimbit-files.md).

## Changing a run

What the scans were recorded with cannot change under a run file:

- `exptime`, `highvoltage`, `vicin`, `settings`, `vrpreamp`, `vrshaper` and
  `threshold_scan` need a new run, with `"threshold"` among the steps.
- `exptime_vtrim`, `exptime_trimbits`, `exptime_verify`, `vtrim_scan`,
  `trimbit_step` and `verify_step` can change when the step they belong to
  is run again.
- The [analysis](#analysis) keys and `[chanmask]` can always change. A fixed
  [`vtrim`](#vtrim) takes effect when the `"vtrim"` step is run again.
