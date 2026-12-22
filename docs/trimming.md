# Trimming a detector

Every channel of a Mythen3 module has a slightly different threshold for the
same threshold setting. Trimming finds a trimbit (0 to 63) and a setting for 
the correction strength `vtrim` that moves all channels to a common target threshold.


`vtrim` and the target threshold are found per module. Trimbit settings are found per channel.

## Quick start

Write an example configuration, edit it, and run it:

```bash
mythencal trim --example > trim.toml
mythencal trim trim.toml
```

When the trimming is done, look at the result and copy the trimbit files to
the settings folder of the detector:

```bash
mythencal plot trim.toml
mythencal copytrim trim.toml /path/to/settingspath
```

Runs are named `<settings>_<gain>_<energy>eV_<findex>` (using the settings in trim.toml). 
If you trim at several energies with the same `findex`,
copy the trimbit files of all energies at once using the index of the run:

```bash
mythencal copytrim /path/to/fpath /path/to/settingspath --findex 10
```

The source (`/path/to/fpath`) in the command above can be replaced 
with `/path/to/trim.toml` to search for trimbit files in the `fpath`
and for the [[gains]] blocks defined in the trim.toml file.


With `--latest` in place of the index, the run with the highest index is
taken at each energy. A run whose trimfile step was not run has no trimbit
files and is passed over for the next lower index, with a note:

```bash
mythencal copytrim /path/to/fpath /path/to/settingspath --latest
```

## The five steps

A trimming is five steps. The first three and the last each record one scan.

| Step | Scan | Result |
|---|---|---|
| `threshold` | threshold scan with trimbits 0 | target threshold per module, target counts per channel |
| `vtrim` | vtrim scan with trimbits 63 | vtrim per module |
| `trimbits` | trimbit scan at the target threshold and vtrim | trimbit per channel |
| `trimfile` | none | trimbit files written and loaded |
| `verify` | threshold scan with the trimbits loaded | threshold of every channel after trimming |

The scans and results of a gain mode go into one HDF5 **run file**. A step
can be run again on an existing run file by leaving the earlier steps out of the
`steps` setting in trim.toml, and every step can be analysed again later without the detector
(`analyze_only = true` in trim.toml, or `mythencal trim trim.toml -a`). 


The layout of the HDF5 run file is described in 
[`trimming.run`](reference/trimming/run.md).

## The configuration file

This is the file that `mythencal trim --example` prints:

```toml title="example.toml"
--8<-- "src/mythencal/trimming/example.toml"
```

Every key is described in the [configuration file](configuration.md) reference.

## Where the measuring time goes

The steps (`threshold`, `vtrim`, `trimbits`, `verify`) can have different exposure times:
the target counts of the threshold step are scaled to the exposure time of the others.

- The **threshold scan** sets the target of every channel, so it is the one
  that needs more counts for accuracy. Its accuracy depends on the exposure summed over the
  scan, not on the number of scan steps: fewer steps with a longer exposure save
  the overhead of the steps.
- The **trimbit scan** gets by with about a tenth of that exposure per step.
- The **vtrim scan** needs little: it gives one number per module. With a
  [`vtrim`](configuration.md#vtrim) in the configuration for every module it
  is not taken at all.
- The **verify scan** does not change the trimming, it only measures it.

## The steps in detail

How each step takes its scan, how the target threshold, the vtrim and the
trimbits are chosen, what the warnings mean and what to change when a result
is not good is described in [Trimming in detail](trimming-details.md).
