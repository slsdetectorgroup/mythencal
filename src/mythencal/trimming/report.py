"""What a trimming prints: for each step a header, a table with one row per
module and warnings, enough to tell without the figures whether the step
produced reasonable data.

The details that only matter when something went wrong (the noise cut of
the fit, the timing of a scan) are printed with ``verbose = true`` in the
configuration file.
"""

import numpy as np

from .. import fit_scurve as fsc
from .run import STEPS

MIN_TARGET_COUNTS = 1000     # recommended minimum of the target counts
MAX_NOFIT = 0.05             # fraction of the channels of a module without a fit that is warned about

TITLES = {"threshold": "threshold scan with trimbits 0"}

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


def table(columns, rows, indent="  "):
    """Text of a table with right-aligned columns, two spaces apart."""
    cells = [[str(c) for c in columns]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(columns))]
    return "\n".join(indent + "  ".join(c.rjust(w) for c, w in zip(row, widths)).rstrip() for row in cells)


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
