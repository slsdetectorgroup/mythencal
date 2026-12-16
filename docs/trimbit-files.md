# Trimbit files

The [`trimfile` step](trimming-details.md#step-4-trimfile) writes one
trimbit file per module. A file holds everything slsdet sets when it loads
it: the gain capacitors, the DACs and the trimbits of the module. This page
describes what is in a file and how the files are named.

## Layout

A file is a sequence of 3857 integers of 32 bit, signed, in the byte order
of the computer that wrote it (little-endian on x86 and ARM), with no header
and nothing between them: 15428 bytes.

| Offset (bytes) | Integers | Content |
|---|---|---|
| 0 | 1 | Gain capacitor bits |
| 4 | 16 | DACs |
| 68 | 3840 | Trimbits, 3 for each of the 1280 channels |

### Gain capacitor bits

The capacitors that are switched on, as the sum of their bits. The names are
those of `slsdet.M3_GainCaps`:

| Capacitor | Bit | Value |
|---|---|---|
| `M3_C10pre` | 7 | 128 |
| `M3_C15sh` | 10 | 1024 |
| `M3_C30sh` | 11 | 2048 |
| `M3_C50sh` | 12 | 4096 |
| `M3_C225ACsh` | 13 | 8192 |
| `M3_C15pre` | 14 | 16384 |

Each [gain mode](configuration.md#gain) of the configuration is a set of
them:

| `gain` | Capacitors | Value in the file |
|---|---|---|
| `"defaultGain"` | `M3_C30sh`, `M3_C10pre` | 2176 |
| `"highestGain"` | `M3_C15sh`, `M3_C10pre` | 1152 |
| `"lowGain"` | `M3_C30sh`, `M3_C15pre` | 18432 |
| `"superHighGain"` | none | 0 |
| `"lowestGain"` | `M3_C15pre`, `M3_C50sh` | 20480 |

### DACs

The 16 DACs in DAC units, in this order:

| Index | DAC | Index | DAC |
|---|---|---|---|
| 0 | `vcassh` | 8 | `vcas` |
| 1 | `vth2` | 9 | `vrpreamp` |
| 2 | `vrshaper` | 10 | `vcal_n` |
| 3 | `vrshaper_n` | 11 | `vipre` |
| 4 | `vipre_out` | 12 | `vishaper` |
| 5 | `vth3` | 13 | `vcal_p` |
| 6 | `vth1` | 14 | `vtrim` |
| 7 | `vicin` | 15 | `vdcsh` |

`vth1`, `vth2` and `vth3` are all the target threshold of the module from
step 1 and `vtrim` is the value of step 2. The other DACs are the ones the
detector had when the file was written, see
[where the values come from](#where-the-values-come-from).

### Trimbits

One trimbit, 0 to 63, for each counter of each channel, channel by channel:
the trimbit of counter `c` (0 to 2) of channel `ch` (0 to 1279) is integer
`3 * ch + c` of the block. The trimming finds one trimbit per channel, with
the first counter, and writes it for all three.

## Names

### Next to the run file

The step writes the files into the folder of the run file, under its name
with the serial number of the module in place of `.h5`:

```text
<fpath>/<settings>/<gain>/<settings>_<gain>_<energy>eV_<findex>.sn<serial>
```

| Part | From | Example |
|---|---|---|
| `<fpath>` | [`fpath`](configuration.md#fpath) | `/mnt/ssd/mythen` |
| `<settings>` | [`settings`](configuration.md#settings) of the `[[gains]]` block | `standard` |
| `<gain>` | [`gain`](configuration.md#gain) of the `[[gains]]` block | `defaultGain` |
| `<energy>` | [`energy`](configuration.md#energy), in eV | `8000` |
| `<findex>` | [`findex`](configuration.md#findex) | `0` |
| `<serial>` | serial number of the module, at least four digits | `0100` |

A trimming of two modules with the serial numbers 100 and 101 gives

```text
/mnt/ssd/mythen/standard/defaultGain/standard_defaultGain_8000eV_0.h5
/mnt/ssd/mythen/standard/defaultGain/standard_defaultGain_8000eV_0.sn0100
/mnt/ssd/mythen/standard/defaultGain/standard_defaultGain_8000eV_0.sn0101
```

slsdet loads the files of all modules by the name without the ending; this
is what the step does when it is run with the detector:

```python
d.trimbits = "/mnt/ssd/mythen/standard/defaultGain/standard_defaultGain_8000eV_0"
```

[`vrpreamp` and `vrshaper`](configuration.md#vrpreamp) of a `[[gains]]`
block are in the file but not in its name.

### In the settings folder

To load trimbits by settings and energy, slsdet looks in the folder its
`settingspath` points to for

```text
<settingspath>/<settings>/<energy>eV/trim.sn<serial>
```

[`mythencal copytrim`](trimming.md#quick-start) copies the files there under
these names. It takes the settings and the energy from the name of the
files; the energy is rounded to a whole number of eV. The files above become

```text
<settingspath>/standard/8000eV/trim.sn0100
<settingspath>/standard/8000eV/trim.sn0101
```

The gain mode and the index of the run are not part of these names. Two
gain modes that were trimmed with the same settings at the same energy go to
the same files, and `copytrim` copies nothing when two files would go to the
same place or when a file is there already with other contents.

## Where the values come from

With the detector, the step sets the thresholds of the three counters and
`vtrim` to the results, reads all DACs back and writes them with the gain
capacitor bits the detector reports. The files then hold the state the scans
were taken in, with the values a `[[gains]]` block gives for
[`vrpreamp` and `vrshaper`](configuration.md#vrpreamp).

Without a detector ([`analyze_only`](configuration.md#analyze_only)) the
files are written from the run file: the DACs that were stored when the run
was created, with `vth1`, `vth2`, `vth3` and `vtrim` replaced by the
results, and the gain capacitor bits of the run. An existing file with other
contents is only replaced with [`force`](configuration.md#force).

What went into the files is recorded in the group `/trimfile` of the run
file: `dacs` (16 x modules), `trimbits` (modules x 1280), the names of the
`files` and the attribute `gaincaps`.

## Reading a file

```python
from mythencal.trimming import trimfile

gaincaps, dacs, trimbits = trimfile.read_trimbits("standard_defaultGain_8000eV_0.sn0100")
vrpreamp = dacs[trimfile.dac_index("vrpreamp")]
per_channel = trimbits.reshape(1280, 3)  # [channel, counter]
```

See the [API reference](reference/trimming/trimfile.md) of the module.
