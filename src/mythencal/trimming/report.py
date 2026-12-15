"""What a trimming prints: an opening block on the run, for each step a
header, a table with one row per module and warnings, and a closing summary
of the run, enough to tell without the figures whether the trimming
produced reasonable data.

The details that only matter when something went wrong (the noise cut of
the fit, the timing of a scan) are printed with ``verbose = true`` in the
configuration file.

On a terminal the lines and cells that need attention are coloured and a
scan shows a progress bar; redirected to a file the output is plain text.
"""

from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.text import Text
from rich.theme import Theme

from .. import fit_scurve as fsc
from . import plot
from .run import STEPS, exposure_text, settings_dacs
from .trimfile import dac_index

MIN_TARGET_COUNTS = 1000  # recommended minimum of the target counts
MAX_NOFIT = 0.05  # fraction of the channels of a module without a fit that is warned about
MAX_OFF_VTRIM = 0.05  # the same for channels that never reach their target, or do below the chosen vtrim
MAX_AT_END = 0.05  # the same for channels with trimbit 0, or 63
MEDIAN_TRIMBIT = (16, 47)  # a median trimbit outside is warned about: the vtrim does not suit the module
MAX_RMS_LEFT = 0.5  # rms of the threshold after trimming over that before that is warned about
MAX_OFFSET = 0.5  # the same for the distance of the trimmed threshold from the target
OUTLIER = 5  # a channel this many sigma (plot.spread) from the median of its module is an outlier
MAX_OUTLIERS = 0.05  # fraction of the channels of a module that is warned about

TITLES = {
    "threshold": "threshold scan with trimbits 0",
    "vtrim": "vtrim scan with trimbits 63 at the target threshold",
    "trimbits": "trimbit scan at the target threshold and vtrim",
    "trimfile": "write the trimbit files and load them",
    "verify": "threshold scan with the trimbits loaded",
}

WARN = "bold dark_orange3"  # the word WARNING and the cells of a table that a warning is about
STATUS_STYLE = {"done": "green", "stale": "dark_orange3", "missing": "red"}
SUMMARY_FLAGS = {
    ("trimbits", "median"): "median trimbit",  # (step, column) of a warning: the column of
    ("verify", "rms after"): "rms after",
}  # the summary that shows the same number

verbose = False
_warnings = {}  # step: the warnings printed since the opening of the run

# Strings are printed as they are (a path may hold [ or :), the styles come with rich Text;
# the numbers of the progress bar are not coloured
console = Console(
    highlight=False,
    markup=False,
    emoji=False,
    theme=Theme({f"progress.{name}": "none" for name in ("download", "elapsed", "remaining")}),
)


def out(*parts):
    """Print text of the report; a line is never wrapped or shortened to
    the width of the terminal."""
    console.print(*parts, soft_wrap=True)


def track(values, name, show=True):
    """Iterate over the ``values`` of the scan ``name`` with a progress bar.
    The bar is only drawn on a terminal, and what is printed during the scan
    goes above it."""
    if not (show and console.is_terminal):
        yield from values
        return
    bar = BarColumn(bar_width=max(5, min(40, console.width - 52)))  # the other columns are not shortened
    with Progress(
        TextColumn("  {task.description}"),
        bar,
        MofNCompleteColumn(),
        TextColumn("steps"),
        TimeElapsedColumn(),
        TextColumn("left"),
        TimeRemainingColumn(),
        console=console,
    ) as bar:
        yield from bar.track(values, description=name)


class Flagged(str):
    """The text of a warning that knows the cell it is about: the ``row``
    and the name of the ``column`` of the table of its step."""

    def __new__(cls, text, row, column):
        self = super().__new__(cls, text)
        self.row, self.column = row, column
        return self


def _flag(warnings, imod, column, text):
    """Add a warning on a module, about its cell in ``column``."""
    warnings.append(Flagged(f"module {imod}: {text}", imod, column))


def _lines(lines):
    return Text("\n").join(Text(line) if isinstance(line, str) else line for line in lines)


def _labelled(label, text, width=0):
    """A line that starts with a dim ``label``, padded to ``width``."""
    return Text.assemble("  ", (label.ljust(width), "dim"), "  ", text)


def _warning_line(text):
    return Text.assemble("  ", ("WARNING", WARN), f" {text}")


def set_verbose(on):
    """Print the details too, here and in the S-curve fit."""
    global verbose
    verbose = fsc.verbose = bool(on)


def detail(*args):
    """A line that is only printed with ``verbose``."""
    if verbose:
        out(*args)


def warning(step, text):
    """Print a warning of ``step`` and count it for the summary of the run."""
    _warnings.setdefault(step, []).append(text)
    out(_warning_line(text))


def _block(step, columns, rows, warnings, left=()):
    """Text of the table of a step and its warnings, which are counted; the
    cells the warnings are about stand out. A blank line ends the block."""
    lines = ["", table(columns, rows, left=left, flagged=_cells(warnings))]
    if warnings:
        _warnings.setdefault(step, []).extend(warnings)
        lines += [""] + [_warning_line(w) for w in warnings]
    return _lines(lines + [""])


def _cells(warnings):
    return {(w.row, w.column) for w in warnings if isinstance(w, Flagged)}


def _value(v):
    return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def changed_note(key, was=None, now=None):
    """A setting of the analysis that differs from the one in the run file."""
    return Text.assemble(
        ("NOTE", "cyan"),
        f" {key} changed",
        "" if was is None else f" from {_value(was)} to {_value(now)}",
        ": it takes effect in the steps that are analysed again",
    )


def opening(run, steps, how, notes=()):
    """The block that opens a run: its name, the run file and ``how`` it is
    used ("new", "continued", ...), the detector settings of the scans, the
    steps to run and the ``notes``. The warnings are counted from here."""
    _warnings.clear()
    cfg = run.config
    lines = [
        Text(f"Trimming {cfg['name']}, index {cfg['findex']}", style="bold"),
        _labelled("run file", f"{run.path} ({how})", 8),
        _labelled(
            "detector",
            f"{run.nmod} module{'s' if run.nmod != 1 else ''}, counter {cfg['counter']},"
            f" exposure {exposure_text(cfg)}, high voltage {cfg['highvoltage']} V"
            + "".join(f", {name} {value}" for name, value in settings_dacs(cfg).items()),
            8,
        ),
        _labelled("steps", ", ".join(steps), 8),
    ]
    return _lines(lines + [Text.assemble("  ", note) for note in notes] + [""])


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

        def kept(values, imod=imod):
            keep = np.ones(len(values), dtype=bool)
            keep[list(run.chanmask[imod])] = False
            return values[keep]

        row = [
            imod,
            f"{int(serial):04d}",
            "-" if vth is None else int(vth[imod]),
            "-" if vtrim is None else int(vtrim[imod]),
        ]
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
    the state of every step and the warnings printed since the opening,
    whose numbers stand out in the table."""
    cfg = run.config
    counted = [
        Text.assemble((str(len(warnings)), WARN), f" in step {STEPS.index(step) + 1} ({step})")
        for step, warnings in sorted(_warnings.items(), key=lambda item: STEPS.index(item[0]))
    ]
    flagged = {
        (row, SUMMARY_FLAGS[step, column])
        for step, warnings in _warnings.items()
        for row, column in _cells(warnings)
        if (step, column) in SUMMARY_FLAGS
    }
    states = [
        Text.assemble(f"{step} ", (status, STATUS_STYLE.get(status, "")))
        for step, status in ((step, run.status(step)) for step in STEPS)
    ]
    return _lines(
        [
            Text(f"Summary of {cfg['name']}, index {cfg['findex']}", style="bold"),
            "",
            table(SUMMARY_COLUMNS, summary_rows(run), flagged=flagged),
            "",
            _labelled("steps", Text(", ").join(states), 8),
            _labelled("warnings", Text(", ").join(counted) if counted else Text("none", style="green"), 8),
        ]
    )


def header(step):
    return Text(f"Step {STEPS.index(step) + 1} of {len(STEPS)}, {step}: {TITLES[step]}", style="bold")


def table(columns, rows, indent="  ", left=(), flagged=()):
    """Text of a table with right-aligned columns, two spaces apart; the
    columns named in ``left`` are left-aligned. The cells in ``flagged``,
    (index of the row, name of the column), stand out as a warning does."""
    cells = [[str(c) for c in columns]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(columns))]
    lines = []
    for irow, row in enumerate(cells):
        line = Text(indent)
        for icol, (name, cell, width) in enumerate(zip(columns, row, widths)):
            style = "dim" if irow == 0 or cell == "-" else WARN if (irow - 1, name) in flagged else ""
            line.append("  " if icol else "")
            line.append(cell.ljust(width) if name in left else cell.rjust(width), style=style)
        line.rstrip()
        lines.append(line)
    return _lines(lines)


def scan_line(name, values, acquired, exptime=None):
    """One line on the recorded scan of a step."""
    return _labelled(
        "scan",
        f"{name} {values[0]:g} to {values[-1]:g} in {len(values)} steps"
        + (f" of {exptime:g} s" if exptime else "")
        + (f", taken {acquired}" if acquired else ""),
    )


def fixed_vtrim_line(vtrim):
    """One line on the modules whose vtrim is the one of the configuration;
    ``vtrim`` has None for the others."""
    fixed = [imod for imod, v in enumerate(vtrim) if v is not None]
    if len(fixed) == len(vtrim):
        return _labelled("vtrim", "fixed in the configuration for every module")
    return _labelled(
        "vtrim",
        f"fixed in the configuration for module{'s' if len(fixed) > 1 else ''} "
        + ", ".join(str(imod) for imod in fixed),
    )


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
            rows.append(
                [imod, f"{int(serials[imod]):04d}", nofit, int(masked.sum()), "-", "-", "-", "-", int(vth[imod])]
            )
            _flag(warnings, imod, "no fit", "no channel could be fitted, there is no target threshold")
            continue
        median, rms = float(np.median(flex[good])), float(np.std(flex[good]))
        target = float(np.median(counts[imod][good]))
        rows.append(
            [
                imod,
                f"{int(serials[imod]):04d}",
                nofit,
                int(masked.sum()),
                f"{median:.1f}",
                f"{rms:.1f}",
                f"{np.median(fit[imod]['ampl'][good]):.0f}",
                f"{target:.0f}",
                int(vth[imod]),
            ]
        )
        if nofit > MAX_NOFIT * nchan:
            _flag(warnings, imod, "no fit", f"{nofit} of {nchan} channels could not be fitted")
        if target < MIN_TARGET_COUNTS:
            _flag(
                warnings,
                imod,
                "target counts",
                f"target counts {target:.0f} are below the recommended {MIN_TARGET_COUNTS}",
            )
    return rows, warnings


THRESHOLD_COLUMNS = ("module", "serial", "no fit", "masked", "median", "rms", "plateau", "target counts", "threshold")


def threshold_report(run, vth, counts, fit, chanmask=None):
    """The table of step 1 and its warnings, as text; a blank line ends
    the block. ``chanmask`` are the channels the fit left out, by default
    the masked channels of the run."""
    rows, warnings = threshold_rows(run.serials, run.chanmask if chanmask is None else chanmask, vth, counts, fit)
    return _block("threshold", THRESHOLD_COLUMNS, rows, warnings)


def chanmask_entry(channels):
    """Channel numbers as the list of a ``[chanmask]`` line of the
    configuration file, runs of neighbours as [first, last) ranges:
    "[3, [10, 13]]"."""
    channels = sorted(int(c) for c in channels)
    parts, first = [], 0
    for i in range(1, len(channels) + 1):
        if i == len(channels) or channels[i] != channels[i - 1] + 1:
            a, b = channels[first], channels[i - 1]
            parts.append(str(a) if a == b else f"[{a}, {b + 1}]")
            first = i
    return "[" + ", ".join(parts) + "]"


def masked_fits(failed):
    """The channels that were added to the mask because their S-curve fit
    failed (``mask_failed_fits``), one line per module that has any, written
    as the lines of ``[chanmask]`` in the configuration file so that they
    can be copied there; ``failed`` (nmod, nchan) is True for them. A blank
    line ends the block."""
    total = int(failed.sum())
    if not total:
        return _lines(["  mask_failed_fits: every fit succeeded, no channel was added to the mask", ""])
    lines = [
        f"  mask_failed_fits: {total} channel{'s' if total > 1 else ''} whose fit failed"
        f" {'were' if total > 1 else 'was'} added to the mask; as lines of [chanmask]:"
    ]
    for imod, row in enumerate(failed):
        if row.any():
            lines.append(f"  {imod} = {chanmask_entry(np.flatnonzero(row))}")
    return _lines(lines + [""])


VTRIM_COLUMNS = ("module", "serial", "threshold", "masked", "never", "median", "rms", "below", "vtrim")


def vtrim_rows(serials, vth, counts, vt):
    """Step 2, one row per module and the warnings: the threshold of the
    scan, the channels masked and those that never reach their target, the
    median and rms of the vtrim at which the other channels reach it, the
    channels that do so below the chosen vtrim, and that vtrim. ``vt`` is what
    plot.read_vtrim returns, so the numbers are those of its figures. A
    module with a fixed vtrim (``vt["fixed"]``) has that one as the chosen."""
    rows, warnings = [], []
    for imod in range(len(vth)):
        chan, cross, never, median, sigma = plot.vtrim_stats(vt, imod)
        chosen = int(vt["vtrim"][imod])
        masked = int(vt["masked"][imod].sum())
        start = [imod, f"{int(serials[imod]):04d}", int(vth[imod]), masked]
        if not ((counts[imod][chan] > 0) & ~never).any():
            rows.append(start + ["-", "-", "-", "-", chosen])
            if not vt.get("fixed", np.zeros(len(vth), dtype=bool))[imod]:
                _flag(warnings, imod, "vtrim", f"no channel to choose the vtrim from, it is the default {chosen}")
            continue
        below = int(((cross < chosen) & ~never).sum())
        rows.append(start + [int(never.sum()), f"{median:.0f}", f"{sigma:.0f}", below, chosen])
        if never.sum() > MAX_OFF_VTRIM * len(chan):
            _flag(
                warnings,
                imod,
                "never",
                f"{int(never.sum())} of {len(chan)} channels never reach their target counts in the scan",
            )
        if below > MAX_OFF_VTRIM * len(chan):
            _flag(
                warnings,
                imod,
                "below",
                f"{below} of {len(chan)} channels reach their target counts below the chosen vtrim {chosen}",
            )
    return rows, warnings


def vtrim_report(run):
    """The table of step 2 and its warnings, as text; a blank line ends the
    block."""
    vt = plot.read_vtrim(run.path)
    vth = run.read("threshold", "vth")
    if vt is None:  # a fixed vtrim for every module and no scan
        rows = [
            [imod, f"{int(sn):04d}", int(vth[imod]), len(run.chanmask[imod]), "-", "-", "-", "-", int(vtrim)]
            for imod, (sn, vtrim) in enumerate(zip(run.serials, run.read("vtrim", "vtrim")))
        ]
        return _block("vtrim", VTRIM_COLUMNS, rows, [])
    rows, warnings = vtrim_rows(run.serials, vth, run.read("threshold", "counts"), vt)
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
                _flag(warnings, imod, f"at {end}", f"{n} of {len(tb)} channels are at trimbit {end}")
        if not MEDIAN_TRIMBIT[0] <= median <= MEDIAN_TRIMBIT[1]:
            _flag(
                warnings,
                imod,
                "median",
                f"median trimbit {median:.0f} is near the end of the range, the vtrim"
                f" {int(vtrim[imod])} does not suit the module",
            )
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
    rows = [
        [imod, f"{int(sn):04d}", int(vth[imod]), int(vtrim[imod]), written[imod], files[imod].name]
        for imod, sn in enumerate(run.serials)
    ]
    return _lines(
        [
            _labelled("folder", str(files[0].parent)),
            "  loaded into the detector" if loaded else "  not loaded: no detector",
            "",
            table(TRIMFILE_COLUMNS, rows, left=("written", "file")),
            "",
        ]
    )


VERIFY_COLUMNS = (
    "module",
    "serial",
    "no fit",
    "masked",
    "target",
    "median",
    "offset",
    "rms before",
    "rms after",
    "outliers",
)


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
            _flag(warnings, imod, "no fit", "no channel could be fitted with the trimbits loaded")
            continue
        median, rms = float(np.median(flex[good])), float(np.std(flex[good]))
        offset = median - vth[imod]
        outliers = int((np.abs(flex[good] - median) > OUTLIER * plot.spread(flex[good])).sum())
        rows.append(start + [f"{median:.1f}", f"{offset:+.1f}", text_before, f"{rms:.1f}", outliers])
        if nofit > MAX_NOFIT * nchan:
            _flag(warnings, imod, "no fit", f"{nofit} of {nchan} channels could not be fitted")
        if rms_before is not None and rms > MAX_RMS_LEFT * rms_before:
            _flag(
                warnings,
                imod,
                "rms after",
                f"rms {rms:.1f} after trimming is not much below the {rms_before:.1f} before",
            )
        if rms_before is not None and abs(offset) > MAX_OFFSET * rms_before:
            _flag(
                warnings,
                imod,
                "offset",
                f"the trimmed threshold {median:.1f} is {abs(offset):.1f} from the target {int(vth[imod])}",
            )
        if outliers > MAX_OUTLIERS * nchan:
            _flag(warnings, imod, "outliers", f"{outliers} of {nchan} channels are far from the trimmed threshold")
    return rows, warnings


def verify_report(run, fit):
    """The table of step 5 and its warnings, as text; a blank line ends the
    block."""
    before = run.read("threshold", "fit") if run.has("threshold", "fit") else None
    rows, warnings = verify_rows(run.serials, run.chanmask, run.read("threshold", "vth"), before, fit)
    return _block("verify", VERIFY_COLUMNS, rows, warnings)
