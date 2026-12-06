"""What a trimming prints: for each step a header, a table with one row per
module and warnings, enough to tell without the figures whether the step
produced reasonable data.

The details that only matter when something went wrong (the noise cut of
the fit, the timing of a scan) are printed with ``verbose = true`` in the
configuration file.
"""

from pathlib import Path

import numpy as np

from .. import fit_scurve as fsc
from . import plot
from .run import STEPS
from .trimfile import dac_index

MIN_TARGET_COUNTS = 1000     # recommended minimum of the target counts
MAX_NOFIT = 0.05             # fraction of the channels of a module without a fit that is warned about
MAX_OFF_VTRIM = 0.05         # the same for channels that never reach their target, or do below the chosen vtrim
MAX_AT_END = 0.05            # the same for channels with trimbit 0, or 63
MEDIAN_TRIMBIT = (16, 47)    # a median trimbit outside is warned about: the vtrim does not suit the module
MAX_RMS_LEFT = 0.5           # rms of the threshold after trimming over that before that is warned about
MAX_OFFSET = 0.5             # the same for the distance of the trimmed threshold from the target
OUTLIER = 5                  # a channel this many sigma (plot.spread) from the median of its module is an outlier
MAX_OUTLIERS = 0.05          # fraction of the channels of a module that is warned about

TITLES = {"threshold": "threshold scan with trimbits 0",
          "vtrim": "vtrim scan with trimbits 63 at the target threshold",
          "trimbits": "trimbit scan at the target threshold and vtrim",
          "trimfile": "write the trimbit files and load them",
          "verify": "threshold scan with the trimbits loaded"}

verbose = False


def set_verbose(on):
    """Print the details too, here and in the S-curve fit."""
    global verbose
    verbose = fsc.verbose = bool(on)


def detail(*args):
    """A line that is only printed with ``verbose``."""
    if verbose:
        print(*args)


def header(step):
    return f"Step {STEPS.index(step) + 1} of {len(STEPS)}, {step}: {TITLES[step]}"


def table(columns, rows, indent="  ", left=()):
    """Text of a table with right-aligned columns, two spaces apart; the
    columns named in ``left`` are left-aligned."""
    cells = [[str(c) for c in columns]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(columns))]
    align = [str.ljust if c in left else str.rjust for c in columns]
    return "\n".join(indent + "  ".join(a(c, w) for a, c, w in zip(align, row, widths)).rstrip() for row in cells)


def scan_line(name, values, acquired):
    """One line on the recorded scan of a step."""
    return (f"  scan  {name} {values[0]:g} to {values[-1]:g} in {len(values)} steps"
            + (f", taken {acquired}" if acquired else ""))


def threshold_rows(serials, chanmask, vth, counts, fit):
    """Step 1, one row per module and the warnings: channels without a fit
    and masked, median and rms of the fitted threshold, median plateau and
    target counts, and the target threshold."""
    rows, warnings = [], []
    for imod in range(len(vth)):
        flex = fit[imod]["flex"]
        masked = np.zeros(len(flex), dtype=bool)
        masked[list(chanmask[imod])] = True
        good = (flex > 0) & ~masked
        nofit = int((~good & ~masked).sum())
        nchan = int((~masked).sum())
        if not good.any():
            rows.append([imod, f"{int(serials[imod]):04d}", nofit, int(masked.sum()), "-", "-", "-", "-", int(vth[imod])])
            warnings.append(f"module {imod}: no channel could be fitted, there is no target threshold")
            continue
        median, rms = float(np.median(flex[good])), float(np.std(flex[good]))
        target = float(np.median(counts[imod][good]))
        rows.append([imod, f"{int(serials[imod]):04d}", nofit, int(masked.sum()), f"{median:.1f}", f"{rms:.1f}",
                     f"{np.median(fit[imod]['ampl'][good]):.0f}", f"{target:.0f}", int(vth[imod])])
        if nofit > MAX_NOFIT * nchan:
            warnings.append(f"module {imod}: {nofit} of {nchan} channels could not be fitted")
        if target < MIN_TARGET_COUNTS:
            warnings.append(f"module {imod}: target counts {target:.0f} are below the recommended"
                            f" {MIN_TARGET_COUNTS}")
    return rows, warnings


THRESHOLD_COLUMNS = ("module", "serial", "no fit", "masked", "median", "rms", "plateau", "target counts",
                     "threshold")


def threshold_report(run, vth, counts, fit):
    """The table of step 1 and its warnings, as text; a blank line ends
    the block."""
    rows, warnings = threshold_rows(run.serials, run.chanmask, vth, counts, fit)
    lines = ["", table(THRESHOLD_COLUMNS, rows)]
    if warnings:
        lines += [""] + [f"  WARNING {w}" for w in warnings]
    return "\n".join(lines + [""])


VTRIM_COLUMNS = ("module", "serial", "threshold", "masked", "never", "median", "rms", "below", "vtrim")


def vtrim_rows(serials, vth, counts, vt):
    """Step 2, one row per module and the warnings: the threshold of the
    scan, the channels masked and those that never reach their target, the
    median and rms of the vtrim at which the channels reach it, the channels
    that do so below the chosen vtrim, and that vtrim. ``vt`` is what
    plot.read_vtrim returns, so the numbers are those of its figures."""
    rows, warnings = [], []
    for imod in range(len(vth)):
        chan, cross, never, median, sigma = plot.vtrim_stats(vt, imod)
        chosen = int(vt["vtrim"][imod])
        masked = int(vt["masked"][imod].sum())
        start = [imod, f"{int(serials[imod]):04d}", int(vth[imod]), masked]
        if not (counts[imod][chan] > 0).any():
            rows.append(start + ["-", "-", "-", "-", chosen])
            warnings.append(f"module {imod}: no channel to choose the vtrim from, it is the default {chosen}")
            continue
        below = int(((cross < chosen) & ~never).sum())
        rows.append(start + [int(never.sum()), f"{median:.0f}", f"{sigma:.0f}", below, chosen])
        if never.sum() > MAX_OFF_VTRIM * len(chan):
            warnings.append(f"module {imod}: {int(never.sum())} of {len(chan)} channels never reach their target"
                            " counts in the scan")
        if below > MAX_OFF_VTRIM * len(chan):
            warnings.append(f"module {imod}: {below} of {len(chan)} channels reach their target counts below"
                            f" the chosen vtrim {chosen}")
    return rows, warnings


def vtrim_report(run):
    """The table of step 2 and its warnings, as text; a blank line ends the
    block."""
    rows, warnings = vtrim_rows(run.serials, run.read("threshold", "vth"), run.read("threshold", "counts"),
                                plot.read_vtrim(run.path))
    lines = ["", table(VTRIM_COLUMNS, rows)]
    if warnings:
        lines += [""] + [f"  WARNING {w}" for w in warnings]
    return "\n".join(lines + [""])


TRIMBITS_COLUMNS = ("module", "serial", "vtrim", "masked", "median", "rms", "at 0", "at 63")


def trimbits_rows(serials, chanmask, vtrim, trimbits):
    """Step 3, one row per module and the warnings: the vtrim of the scan,
    the channels masked, the median and rms of the chosen trimbit and the
    channels at either end of its range, all without the masked channels."""
    rows, warnings = [], []
    for imod in range(len(vtrim)):
        keep = np.ones(len(trimbits[imod]), dtype=bool)
        keep[list(chanmask[imod])] = False
        tb = trimbits[imod][keep]
        start = [imod, f"{int(serials[imod]):04d}", int(vtrim[imod]), int((~keep).sum())]
        if not len(tb):
            rows.append(start + ["-", "-", "-", "-"])
            continue
        median = float(np.median(tb))
        ends = {end: int((tb == end).sum()) for end in (0, 63)}
        rows.append(start + [f"{median:.0f}", f"{np.std(tb):.1f}", ends[0], ends[63]])
        for end, n in ends.items():
            if n > MAX_AT_END * len(tb):
                warnings.append(f"module {imod}: {n} of {len(tb)} channels are at trimbit {end}")
        if not MEDIAN_TRIMBIT[0] <= median <= MEDIAN_TRIMBIT[1]:
            warnings.append(f"module {imod}: median trimbit {median:.0f} is near the end of the range, the vtrim"
                            f" {int(vtrim[imod])} does not suit the module")
    return rows, warnings


def trimbits_report(run, trimbits):
    """The table of step 3 and its warnings, as text; a blank line ends the
    block."""
    rows, warnings = trimbits_rows(run.serials, run.chanmask, run.read("vtrim", "vtrim"), trimbits)
    lines = ["", table(TRIMBITS_COLUMNS, rows)]
    if warnings:
        lines += [""] + [f"  WARNING {w}" for w in warnings]
    return "\n".join(lines + [""])


TRIMFILE_COLUMNS = ("module", "serial", "threshold", "vtrim", "written", "file")


def trimfile_report(run, written, loaded):
    """Step 4 as text: where the trimbit files are, whether the detector
    loaded them, and for every module the threshold and vtrim in its file,
    what became of the file (see analysis.write_trim_files) and its name. A
    blank line ends the block."""
    files = [Path(f.decode() if isinstance(f, bytes) else str(f)) for f in run.read("trimfile", "files")]
    dacs = run.read("trimfile", "dacs")
    vth, vtrim = dacs[dac_index(f"vth{run.config['counter'] + 1}")], dacs[dac_index("vtrim")]
    rows = [[imod, f"{int(sn):04d}", int(vth[imod]), int(vtrim[imod]), written[imod], files[imod].name]
            for imod, sn in enumerate(run.serials)]
    return "\n".join([f"  folder  {files[0].parent}",
                      "  loaded into the detector" if loaded else "  not loaded: no detector",
                      "", table(TRIMFILE_COLUMNS, rows, left=("written", "file")), ""])


VERIFY_COLUMNS = ("module", "serial", "no fit", "masked", "target", "median", "offset", "rms before", "rms after",
                  "outliers")


def verify_rows(serials, chanmask, vth, before, after):
    """Step 5, one row per module and the warnings: channels without a fit
    and masked, the target threshold, the median of the fitted threshold
    with the trimbits loaded and its distance from the target, the rms of
    the threshold before (step 1) and after trimming, and the channels far
    from the median of their module. ``before`` and ``after`` are the fit
    records of steps 1 and 5; ``before`` may be None."""
    rows, warnings = [], []
    for imod in range(len(vth)):
        masked = np.zeros(len(after[imod]), dtype=bool)
        masked[list(chanmask[imod])] = True
        flex = after[imod]["flex"]
        good = (flex > 0) & ~masked
        nofit, nchan = int((~good & ~masked).sum()), int((~masked).sum())
        start = [imod, f"{int(serials[imod]):04d}", nofit, int(masked.sum()), int(vth[imod])]
        old = None if before is None else before[imod]["flex"][(before[imod]["flex"] > 0) & ~masked]
        rms_before = float(np.std(old)) if old is not None and len(old) else None
        text_before = "-" if rms_before is None else f"{rms_before:.1f}"
        if not good.any():
            rows.append(start + ["-", "-", text_before, "-", "-"])
            warnings.append(f"module {imod}: no channel could be fitted with the trimbits loaded")
            continue
        median, rms = float(np.median(flex[good])), float(np.std(flex[good]))
        offset = median - vth[imod]
        outliers = int((np.abs(flex[good] - median) > OUTLIER * plot.spread(flex[good])).sum())
        rows.append(start + [f"{median:.1f}", f"{offset:+.1f}", text_before, f"{rms:.1f}", outliers])
        if nofit > MAX_NOFIT * nchan:
            warnings.append(f"module {imod}: {nofit} of {nchan} channels could not be fitted")
        if rms_before is not None and rms > MAX_RMS_LEFT * rms_before:
            warnings.append(f"module {imod}: rms {rms:.1f} after trimming is not much below the"
                            f" {rms_before:.1f} before")
        if rms_before is not None and abs(offset) > MAX_OFFSET * rms_before:
            warnings.append(f"module {imod}: the trimmed threshold {median:.1f} is {abs(offset):.1f} from the"
                            f" target {int(vth[imod])}")
        if outliers > MAX_OUTLIERS * nchan:
            warnings.append(f"module {imod}: {outliers} of {nchan} channels are far from the trimmed threshold")
    return rows, warnings


def verify_report(run, fit):
    """The table of step 5 and its warnings, as text; a blank line ends the
    block."""
    before = run.read("threshold", "fit") if run.has("threshold", "fit") else None
    rows, warnings = verify_rows(run.serials, run.chanmask, run.read("threshold", "vth"), before, fit)
    lines = ["", table(VERIFY_COLUMNS, rows)]
    if warnings:
        lines += [""] + [f"  WARNING {w}" for w in warnings]
    return "\n".join(lines + [""])
