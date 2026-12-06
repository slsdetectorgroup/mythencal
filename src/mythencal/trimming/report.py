"""What a trimming prints: an opening block on the run, for each step a
header, a table with one row per module and warnings, and a closing summary
of the run, enough to tell without the figures whether the trimming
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
_warnings = {}               # step: warnings printed since the opening of the run


def set_verbose(on):
    """Print the details too, here and in the S-curve fit."""
    global verbose
    verbose = fsc.verbose = bool(on)


def detail(*args):
    """A line that is only printed with ``verbose``."""
    if verbose:
        print(*args)


def warning(step, text):
    """Print a warning of ``step`` and count it for the summary of the run."""
    _warnings[step] = _warnings.get(step, 0) + 1
    print(f"  WARNING {text}")


def _block(step, columns, rows, warnings, left=()):
    """Text of the table of a step and its warnings, which are counted; a
    blank line ends the block."""
    lines = ["", table(columns, rows, left=left)]
    if warnings:
        _warnings[step] = _warnings.get(step, 0) + len(warnings)
        lines += [""] + [f"  WARNING {w}" for w in warnings]
    return "\n".join(lines + [""])


def _value(v):
    return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def changed_note(key, was=None, now=None):
    """A setting of the analysis that differs from the one in the run file."""
    return (f"NOTE {key} changed" + ("" if was is None else f" from {_value(was)} to {_value(now)}")
            + ": it takes effect in the steps that are analysed again")


def opening(run, steps, how, notes=()):
    """The block that opens a run: its name, the run file and ``how`` it is
    used ("new", "continued", ...), the detector settings of the scans, the
    steps to run and the ``notes``. The warnings are counted from here."""
    _warnings.clear()
    cfg = run.config
    lines = [f"Trimming {cfg['name']}, index {cfg['findex']}",
             f"  run file  {run.path} ({how})",
             f"  detector  {run.nmod} module{'s' if run.nmod != 1 else ''}, counter {cfg['counter']},"
             f" exposure {cfg['exptime']:g} s, high voltage {cfg['highvoltage']} V",
             f"  steps     {', '.join(steps)}"]
    return "\n".join(lines + [f"  {note}" for note in notes] + [""])


SUMMARY_COLUMNS = ("module", "serial", "threshold", "vtrim", "median trimbit", "rms before", "rms after")


def summary_rows(run):
    """One row per module with the result of every step in the run file, a
    dash where a step has none: target threshold, vtrim, median trimbit and
    the rms of the fitted threshold before and after trimming, the last
    three without the masked channels."""
    def result(step, name):
        return run.read(step, name) if run.has(step, name) else None

    vth, vtrim, trimbits = result("threshold", "vth"), result("vtrim", "vtrim"), result("trimbits", "trimbits")
    fits = [result("threshold", "fit"), result("verify", "fit")]
    rows = []
    for imod, serial in enumerate(run.serials):
        def kept(values):
            keep = np.ones(len(values), dtype=bool)
            keep[list(run.chanmask[imod])] = False
            return values[keep]

        row = [imod, f"{int(serial):04d}", "-" if vth is None else int(vth[imod]),
               "-" if vtrim is None else int(vtrim[imod])]
        tb = None if trimbits is None else kept(trimbits[imod])
        row.append("-" if tb is None or not len(tb) else f"{np.median(tb):.0f}")
        for fit in fits:
            flex = None if fit is None else kept(fit[imod]["flex"])
            flex = None if flex is None else flex[flex > 0]
            row.append("-" if flex is None or not len(flex) else f"{np.std(flex):.1f}")
        rows.append(row)
    return rows


def closing(run):
    """The block that closes a run: the summary table (see summary_rows),
    the state of every step and the warnings printed since the opening."""
    cfg = run.config
    counted = [f"{n} in step {STEPS.index(step) + 1} ({step})" for step, n in
               sorted(_warnings.items(), key=lambda item: STEPS.index(item[0]))]
    return "\n".join([f"Summary of {cfg['name']}, index {cfg['findex']}", "",
                      table(SUMMARY_COLUMNS, summary_rows(run)), "",
                      "  steps     " + ", ".join(f"{step} {run.status(step)}" for step in STEPS),
                      "  warnings  " + (", ".join(counted) if counted else "none")])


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
    return _block("threshold", THRESHOLD_COLUMNS, rows, warnings)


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
    return _block("vtrim", VTRIM_COLUMNS, rows, warnings)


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
    return _block("trimbits", TRIMBITS_COLUMNS, rows, warnings)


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
    return _block("verify", VERIFY_COLUMNS, rows, warnings)
