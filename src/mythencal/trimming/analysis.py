"""Analysis half of the trimming steps; needs no detector and no slsdet.

Every step of the trimming (see run) is split in two: the detector side
records a scan into the run file (acquire), and the functions here turn
the recorded scan into results. They read everything from the TrimRun and
write the results back, so a step can be analysed again later, on another
machine, with other parameters:

    run = TrimRun("standard_defaultGain_8000eV_103.h5")
    run.set_config(nsigma=4)
    analyze(run, ["threshold"])

``analyze_step`` refuses to work on a scan that was taken with settings that
no longer match the results of the earlier steps (for example a vtrim scan
taken at another threshold than the current target): that scan has to be
acquired again.
"""

import numpy as np

from .. import fit_scurve as fsc
from . import config as trimconfig
from . import report
from .run import SCAN_STEPS, SETTINGS_DACS, STEPS, StepError, TrimRun, missing_run_file
from .trimfile import dac_index, write_trimbits


def find_target_threshold(data, smin, smax, initNPh, initFlex, chanmask, nSigma=5):
    """Fit the S-curves of one module and return the target threshold, the
    target counts per channel and the fit records. ``initNPh`` is the
    expected plateau; None takes the noise cut from the data.

    The target threshold is the median of the fitted thresholds plus
    ``nSigma`` times their rms, but not above the highest fitted channel nor
    above 2500; it is 0 when no channel could be fitted."""
    if data.shape[0] <= 1:
        return 0, 0, 0, 0
    sstep = (smax - smin) / (data.shape[0] - 1)
    thresholds = np.arange(smin, smax + sstep, sstep)

    fsc.init_params(initFlex, initNPh)
    fit = fsc.fit_all_records(thresholds, data, chanmask)
    flex, counts = fit["flex"], fit["counts"].copy()
    for ich in chanmask:
        flex[ich] = 0
        counts[ich] = 0

    thr0 = 0
    vv = flex[flex > 0]
    if len(vv):
        thr0 = min(np.median(vv) + nSigma * np.sqrt(np.var(vv)), max(vv))
    thr0 = min(thr0, 2500)
    if len(counts[counts == 0]) > 0:
        counts[counts == 0] = np.median(counts[counts > 0])
    return thr0, counts, fit


def find_target_vtrim(data, smin, smax, counts, chanmask, nSigma=5, return_channels=False):
    """Vtrim at which trimbit 63 brings the channels to their target counts.

    It is the median of the vtrim found for the channels minus ``nSigma``
    times their rms, but not below the lowest of them. Channels that never
    reach their target are left out of all three: they sit at the end of the
    scan, as does a channel that reaches its target at the last step only.
    Without a channel to go by (all masked, without target counts or never
    reaching them) it is 800, or 1500 for the other sign of the scan.

    ``counts`` is modified in place (masked channels get the median). With
    ``return_channels`` the vtrim found for every channel is returned too."""
    sstep = (smax - smin) / (data.shape[0] - 1) if data.shape[0] > 1 else 1
    vtrim = np.arange(smin, smax + sstep, sstep)[: data.shape[0]]
    inds = np.arange(0, vtrim.shape[0])
    if sstep > 0 and fsc.sign:
        inds = np.flip(inds, 0)
    if sstep < 0 and not fsc.sign:
        inds = np.flip(inds, 0)
    # Walk the scan from the baseline end and take the first vtrim where the
    # counts exceed the channel's target; the last visited vtrim if never.
    exceed = data[inds] > np.asarray(counts)[None, :]
    first = np.where(exceed.any(axis=0), exceed.argmax(axis=0), len(inds) - 1)
    flex = vtrim[inds][first].astype(np.float64)

    for ich in chanmask:
        counts[ich] = 0
    vtrim0 = 800 if fsc.sign else 1500
    vv = flex[(counts > 0) & (flex != vtrim[inds][-1])]
    if len(vv):
        vtrim0 = max(np.median(vv) - nSigma * np.sqrt(np.var(vv)), min(vv))
    if len(counts[counts == 0]) > 0:
        counts[counts == 0] = np.median(counts[counts > 0])
    if return_channels:
        return vtrim0, flex
    return vtrim0


# The fit of the trimbit scan takes the scan points within this many trimbits on
# either side of the crossing, whatever the step of the scan, but not fewer
# than the minimum number of points, see _window_points. With a coarse step
# the minimum decides: 3 points on either side for the S-curve fit, and 1 for
# the straight line through the counts, which bend.
TRIMBIT_FIT_WINDOW = 7  # S-curve fit (trimbits)
TRIMBIT_FIT_MIN_POINTS = 3
TRIMBIT_LINE_WINDOW = 4  # straight line of a channel without S-curve (trimbits)
TRIMBIT_LINE_MIN_POINTS = 1
TRIMBIT_MEAN_WINDOW = 2  # the running mean that finds the crossing: points within this many trimbits
TRIMBIT_FIT_NPOINTS = 2  # the S-curve fit needs this many points on the edge (a scan in steps of 8 has no more)
TRIMBIT_FIT_EDGE = (0.03, 0.97)  # points of the scan this far up the edge are used by the S-curve fit
TRIMBIT_FIT_GRID = np.linspace(-4, 4, 161)  # the S-curve is inverted on this grid, in units of its noise

# one record per channel of the fit of its trimbit scan: the trimbit at which
# the fit is at the target (NaN without a fit), the fitted line offset +
# slope * trimbit, the trimbits lo..hi of the points it was fitted to and the
# method: 1 for the line through the equivalent threshold (DAC from the
# inflection point of the S-curve of step 1), 2 for the line through the
# counts of a channel without S-curve, 0 without a fit
TRIMBIT_FIT_DTYPE = np.dtype(
    [("crossing", "f8"), ("slope", "f8"), ("offset", "f8"), ("method", "i4"), ("lo", "f8"), ("hi", "f8")]
)
FIT_SCURVE, FIT_LINE = 1, 2


def scaled_fit(fit, scale):
    """The S-curve records ``fit`` of a scan with ``scale`` times the
    exposure: amplitude, baseline and counts follow the exposure, the
    inflection point, noise and charge sharing do not."""
    if scale == 1:
        return fit
    fit = fit.copy()
    for name in ("ampl", "p0", "p1", "counts"):
        fit[name] *= scale
    return fit


def find_trimbits(data, counts, smin=0, smax=63, fit=None, return_fit=False):
    """Trimbit per channel that brings its counts to the target ``counts``.

    Without ``fit`` it is the first trimbit (walking from 0, or from 63 for
    the other sign) at which the counts exceed target - sqrt(target), and at
    which the next scan point does too.

    With ``fit``, the S-curve records of the channels from the threshold scan
    of step 1, the scan is fitted around that crossing, see
    ``_fit_trimbits``: the choice is then made from the scan points within
    7 trimbits of the crossing (15 of a scan of every trimbit) in place of
    one, which matters with few counts, and it is the trimbit nearest to the
    target, not the first one above a cut below it.

    A scan need not hold every trimbit (0 to 62 in steps of 2, say). The
    trimbits of the range 0..63 that lie up to one scan step beyond its ends
    can be chosen all the same: the fit is followed that far, and a channel
    that never reaches its target gets the last of them (63 after a scan to
    62), one above it from the start the first.

    With ``return_fit`` the TRIMBIT_FIT_DTYPE records of the channels are
    returned too; without ``fit`` no channel has one."""
    if data.shape[0] <= 1:
        raise ValueError("trimbit scan needs more than one step")
    sstep = (smax - smin) / (data.shape[0] - 1)

    trims = np.arange(smin, smax + sstep, sstep)[: data.shape[0]]

    inds = np.arange(0, trims.shape[0])
    if not fsc.sign:
        inds = np.flip(inds, 0)
    if fit is not None:
        tb, rec = _fit_trimbits(np.asarray(data, dtype=float)[inds], np.asarray(counts, dtype=float), trims[inds], fit)
        return (tb, rec) if return_fit else tb

    # First trimbit (in walk order) where the counts exceed target - sqrt(target)
    # and the point at the next array index does too (the last index needs no
    # neighbour); the last visited trimbit if no point qualifies.
    target = np.asarray(counts) - np.sqrt(np.asarray(counts))
    above = data > target[None, :]
    above_next = np.vstack([above[1:], np.ones((1, above.shape[1]), dtype=bool)])
    ok = (above & above_next)[inds]
    first = np.where(ok.any(axis=0), ok.argmax(axis=0), len(inds) - 1)
    tb = trims[inds][first]
    # a channel that never gets there: the end of the range, if the scan stops within a step of it
    end = 63.0 if fsc.sign else 0.0
    if abs(end - trims[inds][-1]) <= abs(sstep):
        tb = np.where(ok.any(axis=0), tb, end)
    tb = np.clip(tb.astype(np.int32), 0, 63)
    return (tb, no_trimbit_fit(data.shape[1])) if return_fit else tb


def no_trimbit_fit(nchan):
    """TRIMBIT_FIT_DTYPE records of channels without a fit."""
    rec = np.zeros(nchan, dtype=TRIMBIT_FIT_DTYPE)
    rec["crossing"] = np.nan
    return rec


def trimbit_fit_counts(trimbits, rec, scurve):
    """Counts of the fit ``rec`` (one TRIMBIT_FIT_DTYPE record) at
    ``trimbits``; ``scurve`` is the record of the channel from step 1."""
    line = rec["offset"] + rec["slope"] * np.asarray(trimbits, dtype=float)
    return fsc.evaluate(scurve["flex"] + line, scurve) if rec["method"] == FIT_SCURVE else line


def _coarse_crossing(y, target, half=2):
    """Scan point nearest to where the counts ``y`` (nsteps, nchan), which
    rise along the scan, cross ``target``: on a running mean over ``half``
    points on either side, made monotone. The last point if they never do.
    Also returned: whether the counts reach the target at all, and whether
    they are above it from the first point on."""
    n = y.shape[0]
    pad = np.pad(y, ((half, half), (0, 0)), mode="edge")
    width = 2 * half + 1
    smooth = np.maximum.accumulate(sum(pad[k : k + n] for k in range(width)) / width, axis=0)
    above = smooth >= target[None, :]
    i = np.clip(np.where(above.any(axis=0), above.argmax(axis=0), n - 1), 1, n - 1)
    j = np.arange(y.shape[1])
    lo, hi = smooth[i - 1, j], smooth[i, j]
    frac = np.clip((target - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
    return np.clip(np.round(i - 1 + frac).astype(int), 0, n - 1), above.any(axis=0), above[0]


def _window_points(window, step, minimum):
    """Scan points on either side of the crossing that a fit over ``window``
    trimbits takes from a scan in steps of ``step`` trimbits: those within
    the window, but not fewer than ``minimum``."""
    return max(int(np.ceil(window / abs(step) - 1e-9)), minimum)


def _line_crossing(x, v, weight, level, npoints=3):
    """Weighted straight line through (x, v): where it is at ``level``, its
    slope and its value at x = 0; None without a slope or with fewer than
    ``npoints`` points."""
    sw = weight.sum()
    if len(x) < npoints or sw <= 0:
        return None
    xm, vm = (weight * x).sum() / sw, (weight * v).sum() / sw
    sxx = (weight * (x - xm) ** 2).sum()
    if sxx <= 0:
        return None
    slope = (weight * (x - xm) * (v - vm)).sum() / sxx
    return (xm + (level - vm) / slope, slope, vm - slope * xm) if slope != 0 else None


def _fit_trimbits(y, target, trims, fit):
    """The trimbit of every channel from a fit around the crossing of its
    target. ``y`` (nsteps, nchan) and ``trims`` are in the order the scan is
    walked, with the counts rising.

    The S-curve of the channel from step 1 turns the counts of a scan point
    into the threshold at which the channel would count them. That equivalent
    threshold is close to a straight line in the trimbit, where the counts
    themselves bend, so a line can be fitted over ``TRIMBIT_FIT_WINDOW``
    trimbits on either side of the crossing. Only points on the edge of the
    S-curve are used (``TRIMBIT_FIT_EDGE``), weighted with their Poisson
    error. The trimbit is where the line is at the threshold of the target
    counts, rounded.

    A channel without S-curve (masked, or its fit failed) gets a straight
    line through the counts over ``TRIMBIT_LINE_WINDOW`` trimbits on either
    side. A channel whose fit has no slope, or too few points on the edge,
    is put at the crossing of the running mean; one that never reaches its
    target at the end of the scan, one above it from the start at the start.

    The windows are widths in trimbits, so that a scan with a coarser step
    is fitted over the same part of the curve with fewer points, down to a
    minimum number of points (``_window_points``). The running mean that
    finds the crossing follows the step in the same way: five points of a
    scan of every trimbit, three in steps of 2 to 4, none beyond.

    The scan may stop short of the range 0..63 of the trimbits, or step over
    its end (0 to 62 in steps of 2). At an end of the scan the line is
    followed up to one scan step further, as far as the range goes, and the
    channels put at that end of the scan are put there.

    Returns the trimbits and the TRIMBIT_FIT_DTYPE records of the fits."""
    n, nch = y.shape
    steps = np.arange(n, dtype=float)
    trims = trims.astype(float)
    per_step = (trims[-1] - trims[0]) / (n - 1)  # trimbits per scan point, negative for the other sign
    coarse, reached, above = _coarse_crossing(y, target, int(TRIMBIT_MEAN_WINDOW / abs(per_step) + 0.5))
    # how far beyond the first and the last scan point a trimbit can be chosen, in scan points
    first_tb, last_tb = (0.0, 63.0) if per_step > 0 else (63.0, 0.0)
    before = min(max((trims[0] - first_tb) / per_step, 0.0), 1.0)
    after = min(max((last_tb - trims[-1]) / per_step, 0.0), 1.0)
    found = np.where(~reached, n - 1 + after, np.where(above, -before, coarse.astype(float)))
    records = no_trimbit_fit(nch)
    w_scurve = _window_points(TRIMBIT_FIT_WINDOW, per_step, TRIMBIT_FIT_MIN_POINTS)
    w_line = _window_points(TRIMBIT_LINE_WINDOW, per_step, TRIMBIT_LINE_MIN_POINTS)
    for ich in range(nch):
        rec = fit[ich]
        scurve = rec["flex"] > 0 and rec["noise"] > 0 and rec["ampl"] > 0
        w = w_scurve if scurve else w_line
        lo, hi = max(coarse[ich] - w, 0), min(coarse[ich] + w, n - 1)
        x, v = steps[lo : hi + 1], y[lo : hi + 1, ich]
        if scurve:
            grid = rec["noise"] * TRIMBIT_FIT_GRID  # threshold - inflection point
            model = fsc.evaluate(rec["flex"] + grid, rec)
            order = np.argsort(model)
            base = rec["p0"] + rec["p1"] * rec["flex"]
            use = (v > base + TRIMBIT_FIT_EDGE[0] * rec["ampl"]) & (v < base + TRIMBIT_FIT_EDGE[1] * rec["ampl"])
            # threshold with these counts, and how fast the counts change there
            thr = np.interp(v[use], model[order], grid[order])
            slope = np.abs(np.interp(thr, grid, np.gradient(model, grid)))
            x = x[use]
            line = _line_crossing(
                x,
                thr,
                slope**2 / np.maximum(v[use], 1.0),
                np.interp(target[ich], model[order], grid[order]),
                TRIMBIT_FIT_NPOINTS,
            )
        else:
            line = _line_crossing(x, v, 1 / np.maximum(v, 1.0), target[ich])
        if line is not None:
            found[ich] = min(max(line[0], lo - before if lo == 0 else lo), hi + after if hi == n - 1 else hi)
            # the line in trimbits: scan point k is trimbit trims[0] + k * per_step
            ends = sorted((trims[int(x[0])], trims[int(x[-1])]))
            records[ich] = (
                trims[0] + found[ich] * per_step,
                line[1] / per_step,
                line[2] - line[1] * trims[0] / per_step,
                FIT_SCURVE if scurve else FIT_LINE,
                *ends,
            )
    tb = trims[0] + found * per_step  # scan point, with its fraction, to trimbit
    return np.clip(np.round(tb), 0, 63).astype(np.int32), records


# ------------------------------------------------------------------ steps
def _check_used(run, step, name, source_step, force):
    """The scan of ``step`` must have been taken with the current result
    ``name`` of ``source_step``."""
    used = run.read(step, f"{name}_used")
    current = run.read(source_step, name)
    if np.array_equal(used, current):
        return
    if used.ndim == 1:
        detail = f"taken with {name} {used.tolist()}, the current {name} is {current.tolist()}"
    else:
        detail = f"taken with other {name} ({int((used != current).sum())} channels differ)"
    message = f"the {step} scan was {detail}"
    if not force:
        raise StepError(message + "; acquire the scan again")
    report.warning(step, message)


def _warn_lost(step, valid):
    lost = np.argwhere(~valid)
    if len(lost):
        report.warning(
            step,
            f"{len(lost)} frame(s) of the {step} scan were lost and are zero: "
            + ", ".join(f"module {m} step {s}" for m, s in lost[:10])
            + (" ..." if len(lost) > 10 else ""),
        )


def _fit_modules(run, step, nsigma, chanmask):
    """S-curve fit of every module of a threshold scan: target threshold
    (nmod), target counts and fit records (nmod, nchan). ``chanmask`` has
    the channels of each module that are left out."""
    cfg = run.config
    values, data, valid = run.read_scan(step)
    _warn_lost(step, valid)
    nmod = data.shape[0]
    fsc.sign = bool(cfg["sign"])
    vth = np.zeros(nmod, dtype=np.int32)
    counts = np.zeros((nmod, data.shape[2]), dtype=np.int32)
    fit = np.zeros((nmod, data.shape[2]), dtype=fsc.FIT_DTYPE)
    for imod in range(nmod):
        vth[imod], counts[imod], fit[imod] = find_target_threshold(
            data[imod], values[0], values[-1], cfg["nph"][imod], cfg["flex0"], chanmask[imod], nsigma
        )
    return vth, counts, fit


def analyze_threshold(run, force=False):
    """Fit the untrimmed threshold scan; target threshold per module and
    target counts per channel."""
    if run.has_scan("threshold"):  # without one the fit says so
        report.out(
            report.scan_line(
                f"vth{run.config['counter'] + 1}",
                run.read("threshold", "values"),
                run.attrs("threshold").get("acquired"),
                run.scan_exptime("threshold"),
            )
        )
    # the mask of the configuration: the channels this step masked before are fitted again
    chanmask = run.config_chanmask
    vth, counts, fit = _fit_modules(run, "threshold", run.config["nsigma"], chanmask)
    failed = np.zeros(fit.shape, dtype=bool)
    if run.config["mask_failed_fits"]:
        failed = ~(fit["flex"] > 0)
        for imod, channels in enumerate(chanmask):
            failed[imod, channels] = False
    run.write_results("threshold", vth=vth, counts=counts, fit=fit, failed=failed)
    report.out(report.threshold_report(run, vth, counts, fit, chanmask))
    if run.config["mask_failed_fits"]:
        report.out(report.masked_fits(failed))
    return vth


def analyze_vtrim(run, force=False):
    """Vtrim per module from the vtrim scan with trimbits 63. A module with
    a fixed vtrim in the configuration gets that one; when all have one, no
    scan is needed (one that is there is analysed all the same, to show
    where the channels reach their target)."""
    run.require("threshold", "vth", "counts")
    cfg = run.config
    given = cfg["vtrim"]
    fixed = np.array([v is not None for v in given])
    if fixed.any():
        report.out(report.fixed_vtrim_line(given))
    if fixed.all() and not run.has_scan("vtrim"):
        vtrim = np.array(given, dtype=np.int32)
        run.write_results("vtrim", vtrim=vtrim, fixed=fixed)
        report.out(report.vtrim_report(run))
        return vtrim
    values, data, valid = run.read_scan("vtrim")
    report.out(report.scan_line("vtrim", values, run.attrs("vtrim").get("acquired"), run.scan_exptime("vtrim")))
    _check_used(run, "vtrim", "vth", "threshold", force)
    _warn_lost("vtrim", valid)
    counts = run.read("threshold", "counts") * run.target_scale("vtrim")  # at the exposure of this scan
    chanmask = run.chanmask
    fsc.sign = bool(cfg["sign"])
    nmod = data.shape[0]
    vtrim = np.zeros(nmod, dtype=np.int32)
    per_channel = np.zeros((nmod, data.shape[2]))
    for imod in range(nmod):
        # find_target_vtrim fills in the counts of masked channels: on a copy
        vtrim[imod], per_channel[imod] = find_target_vtrim(
            data[imod],
            values[0],
            values[-1],
            counts[imod].copy(),
            chanmask[imod],
            cfg["nsigma_vtrim"],
            return_channels=True,
        )
        if fixed[imod]:
            vtrim[imod] = given[imod]
    run.write_results("vtrim", vtrim=vtrim, per_channel=per_channel, fixed=fixed)
    report.out(report.vtrim_report(run))
    return vtrim


def analyze_trimbits(run, force=False):
    """Trimbit per channel from the trimbit scan."""
    run.require("threshold", "vth", "counts", "fit")
    run.require("vtrim", "vtrim")
    values, data, valid = run.read_scan("trimbits")
    report.out(
        report.scan_line("trimbits", values, run.attrs("trimbits").get("acquired"), run.scan_exptime("trimbits"))
    )
    _check_used(run, "trimbits", "vth", "threshold", force)
    _check_used(run, "trimbits", "vtrim", "vtrim", force)
    _warn_lost("trimbits", valid)
    scale = run.target_scale("trimbits")  # target and S-curves at the exposure of this scan
    counts = run.read("threshold", "counts") * scale
    # the scan is fitted with the S-curves of step 1 unless the configuration switches that off
    fit = scaled_fit(run.read("threshold", "fit"), scale) if run.config["fit_trimbits"] else None
    fsc.sign = bool(run.config["sign"])
    nmod = data.shape[0]
    trimbits = np.zeros((nmod, data.shape[2]), dtype=np.int32)
    records = np.zeros((nmod, data.shape[2]), dtype=TRIMBIT_FIT_DTYPE)
    for imod in range(nmod):
        trimbits[imod], records[imod] = find_trimbits(
            data[imod], counts[imod], values[0], values[-1], fit=None if fit is None else fit[imod], return_fit=True
        )
    run.write_results("trimbits", trimbits=trimbits, fit=records)
    report.out(report.trimbits_report(run, trimbits))
    return trimbits


def trim_file_base(run, folder=None):
    """Path of the trimbit files without the .sn<serial> ending."""
    cfg = run.config
    folder = run.path.parent if folder is None else folder
    return f"{folder}/{cfg['name']}_{cfg['findex']}"


def write_trim_files(run, dacs=None, gaincaps=None, folder=None, force=False, written=None):
    """Write one trimbit file per module and record them in /trimfile.

    ``dacs`` (ndac, nmod) and ``gaincaps`` are what the detector reports
    after the target thresholds and vtrim were set. Without them (no
    detector) the dacs stored when the run was created are used, with vth1,
    vth2, vth3 and vtrim replaced by the results, and an existing file with
    other contents is only replaced with ``force``. Returns the file name
    without the .sn<serial> ending, which is what the detector loads.

    A list passed as ``written`` gets, for every module, what became of its
    file: "new", "unchanged" (it was there with these contents) or
    "replaced" (it was there with other contents)."""
    run.require("threshold", "vth")
    run.require("vtrim", "vtrim")
    run.require("trimbits", "trimbits")
    cfg = run.config
    vth, vtrim, trimbits = run.read("threshold", "vth"), run.read("vtrim", "vtrim"), run.read("trimbits", "trimbits")
    offline = dacs is None
    if offline:
        dacs = run.dacs
        if dacs is None:
            raise StepError("the run file has no dac values; the trimbit files can only be written with the detector")
        dacs = dacs.copy()
        for name in ("vth1", "vth2", "vth3"):
            dacs[dac_index(name)] = vth
        dacs[dac_index("vtrim")] = vtrim
    dacs = np.asarray(dacs, dtype=np.int32)
    gaincaps = np.int32(cfg["gaincaps"] if gaincaps is None else gaincaps)
    base = trim_file_base(run, folder)
    serials = run.serials
    contents, files = [], []
    for imod in range(run.nmod):
        files.append(f"{base}.sn{int(serials[imod]):04d}")
        # the same trimbit for the three counters of a channel
        contents.append((gaincaps, dacs[:, imod].copy(), np.repeat(trimbits[imod], 3).astype(np.int32)))
    states = []
    for fname, (gain, d, tb) in zip(files, contents):
        try:
            old = np.fromfile(fname, dtype=np.int32)
        except FileNotFoundError:
            states.append("new")
            continue
        states.append("unchanged" if np.array_equal(old, np.concatenate([[gain], d, tb])) else "replaced")
        if states[-1] == "replaced" and offline and not force:
            raise StepError(f"{fname} exists with other contents; pass force to replace it")
    for fname, (gain, d, tb) in zip(files, contents):
        write_trimbits(fname, gain, d, tb)
    if written is not None:
        written[:] = states
    run.write_results(
        "trimfile", attrs={"gaincaps": int(gaincaps)}, dacs=dacs, trimbits=trimbits, files=np.array(files)
    )
    return base


def analyze_trimfile(run, force=False):
    """The trimfile step without detector, see write_trim_files."""
    written = []
    base = write_trim_files(run, force=force, written=written)
    report.out(report.trimfile_report(run, written, loaded=False))
    return base


def analyze_verify(run, force=False):
    """Fit the threshold scan taken with the trimbit files loaded."""
    for name, source in (("vth", "threshold"), ("vtrim", "vtrim"), ("trimbits", "trimbits")):
        run.require(source, name)
    values = run.read_scan("verify")[0]
    report.out(
        report.scan_line(
            f"vth{run.config['counter'] + 1}", values, run.attrs("verify").get("acquired"), run.scan_exptime("verify")
        )
    )
    for name, source in (("vth", "threshold"), ("vtrim", "vtrim"), ("trimbits", "trimbits")):
        _check_used(run, "verify", name, source, force)
    vth, counts, fit = _fit_modules(run, "verify", 0, run.chanmask)
    run.write_results("verify", fit=fit)
    report.out(report.verify_report(run, fit))
    return fit


def _show_trimbit_fit(viewer, run):
    """The fit of the trimbit scan in its viewer: the fitted curve of the
    selected channel over the trimbits it was fitted to, the numbers of the
    fit in the side bar and, on request, the fitted crossing of the target
    of every channel on the image."""
    records = np.concatenate(run.read("trimbits", "fit"))
    scurves = scaled_fit(np.concatenate(run.read("threshold", "fit")), run.target_scale("trimbits"))
    masked = np.zeros((run.nmod, len(records) // run.nmod), dtype=bool)
    for imod, channels in enumerate(run.chanmask):
        masked[imod, channels] = True
    # the curve needs the S-curve of the channel too: its number goes along, unseen in the side bar
    params = np.zeros(len(records), dtype=TRIMBIT_FIT_DTYPE.descr + [("_channel", "i8")])
    for name in TRIMBIT_FIT_DTYPE.names:
        params[name] = records[name]
    params["_channel"] = np.arange(len(records))
    viewer.set_fit(
        params,
        lambda trimbits, p: trimbit_fit_counts(trimbits, p, scurves[p["_channel"]]),
        masked=masked.ravel(),
        position="crossing",
        fitted=records["method"] > 0,
        label="Fitted crossing",
    )


ANALYSIS = {
    "threshold": analyze_threshold,
    "vtrim": analyze_vtrim,
    "trimbits": analyze_trimbits,
    "trimfile": analyze_trimfile,
    "verify": analyze_verify,
}


def analyze_step(run, step, force=False, header=True):
    """Compute the results of one step from its recorded scan and print
    what it found; ``header`` is false when the header of the step has been
    printed, before its scan."""
    if step not in ANALYSIS:
        raise KeyError(f"unknown step '{step}', the steps are {', '.join(STEPS)}")
    if header:
        report.out(report.header(step))
    return ANALYSIS[step](run, force=force)


def analyze(run, steps=None, force=False):
    """Analyse ``steps`` in order; by default every step with a recorded scan."""
    if steps is None:
        steps = [s for s in SCAN_STEPS if run.has_scan(s)]
    for step in ordered(steps):
        analyze_step(run, step, force=force)


def ordered(steps):
    """``steps`` in the order of the trimming, checked for unknown names."""
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise KeyError(f"unknown step(s) {unknown}, the steps are {', '.join(STEPS)}")
    return [s for s in STEPS if s in steps]


# ---------------------------------------------------- configuration file
def _plain(value):
    return list(value) if isinstance(value, tuple) else value


def continue_run(cfg, gain, notes=None):
    """The existing run file of a gain mode, with the analysis settings of
    the configuration. The settings the scans were recorded with must be the
    ones of the configuration. The notes on analysis settings that changed
    are added to the list ``notes``, or printed without one."""
    path = trimconfig.run_path(cfg, gain)
    if not path.is_file():
        raise StepError(
            f"{missing_run_file(path)}. The file name is made of the settings, gain, energy"
            " and findex of the configuration; to start a new run"
            " 'threshold' must be among the steps"
        )
    run = TrimRun(path)
    old = run.config
    recorded = dict(
        exptime=cfg["exptime"],
        highvoltage=cfg["highvoltage"],
        vicin=cfg["vicin"],
        settings=trimconfig.SETTINGS_NAME[gain["settings"]],
        threshold_scan=gain["threshold_scan"],
        **{key: gain.get(key) for key in SETTINGS_DACS},
    )
    # a dac of SETTINGS_DACS that is None was left as the settings set it
    differ = [
        f"{key} is {'not given' if value is None else value} in the configuration, the run was taken with"
        f" {'the value of the settings' if old[key] is None else old[key]}"
        for key, value in recorded.items()
        if old[key] != value
    ]
    if differ:
        raise StepError(
            f"{path.name}: " + "; ".join(differ) + ". Start a new run with 'threshold' among the steps to change this"
        )
    # The exposure time, range and step of a later scan can change under a
    # run, when that scan is taken again.
    scans = {key: (old[key], value) for key, value in trimconfig.scan_settings(cfg, gain).items() if old[key] != value}
    again = [] if cfg["analyze_only"] else cfg["steps"]
    kept = sorted({trimconfig.KEY_STEP[key] for key in scans} - set(again), key=STEPS.index)
    if kept:
        raise StepError(
            f"{path.name}: "
            + "; ".join(
                f"{key} is {_plain(now)} in the configuration, the {trimconfig.KEY_STEP[key]} scan was taken with"
                f" {_plain(was)}"
                for key, (was, now) in scans.items()
                if trimconfig.KEY_STEP[key] in kept
            )
            + f". Run the step{'s' if len(kept) > 1 else ''} {', '.join(kept)} again to change this"
        )
    run.set_config(**{key: now for key, (was, now) in scans.items()})
    nmod = run.nmod
    # A fixed vtrim is put in by the vtrim step: the later steps must not go on with another one
    given = trimconfig.per_module_vtrim(cfg, nmod)
    if "vtrim" not in cfg["steps"] and run.has("vtrim", "vtrim"):
        found = run.read("vtrim", "vtrim").tolist()
        differ = [
            f"module {imod}: {v} in the configuration, {found[imod]} in the run"
            for imod, v in enumerate(given)
            if v is not None and v != found[imod]
        ]
        if differ:
            raise StepError(
                f"{path.name}: the vtrim of the configuration is not the one of the run ("
                + "; ".join(differ)
                + "). Run the step vtrim again to change it"
            )
    new = dict(
        nsigma=float(cfg["nsigma"]),
        nsigma_vtrim=float(cfg["nsigma_vtrim"]),
        vtrim=given,
        fit_trimbits=cfg["fit_trimbits"],
        nph=trimconfig.per_module_nph(cfg, nmod),
        write_raw=cfg["write_raw"],
        mask_failed_fits=cfg["mask_failed_fits"],
    )
    chanmask = trimconfig.chanmask_lists(cfg, nmod)
    changed = {key: (old[key], value) for key, value in new.items() if old[key] != value}
    if run.config_chanmask != chanmask:
        changed["chanmask"] = ("...", "...")
        run.set_chanmask(chanmask)
    run.set_config(**new)
    for key, (was, now) in changed.items():
        note = report.changed_note(key) if key == "chanmask" else report.changed_note(key, was, now)
        if notes is None:
            report.out(note)
        else:
            notes.append(note)
    return run


def analyze_config(cfg, gain):
    """Run the steps of the configuration ``cfg`` for one of its gain modes
    on the existing run file, without detector. Returns the TrimRun and the
    scan viewers of the figures."""
    notes = []
    run = continue_run(cfg, gain, notes)
    report.set_verbose(cfg["verbose"])
    report.out(report.opening(run, cfg["steps"], "analysis only, no detector", notes))
    run.set_source(cfg.get("source", ""), cfg.get("source_file", ""))
    viewers = []
    try:
        for step in cfg["steps"]:
            analyze_step(run, step, force=cfg["force"])
            if cfg["plot"]:
                viewers.extend(plot_step(run, step))
    finally:
        report.out(report.closing(run))
    return run, viewers


# ------------------------------------------------------------------ plots
def _title(run, step, what, fig, suptitle=True):
    """Title of a figure and its window: the step with its number and what
    is shown, and for the figure the run on a second line. Returns it."""
    cfg = run.config
    number = "Steps 1 and 5" if step == "dispersion" else f"Step {STEPS.index(step) + 1} of {len(STEPS)}, {step}"
    title = f"{number}: {what}\n{cfg['name']}  index {cfg['findex']}"
    if fig is not None:
        if suptitle:
            fig.suptitle(title, fontsize=10)
        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title(f"{number}: {what}")
    return title


def _module_edges(ax, per_module):
    """Vertical lines in the style of grid lines on the edges of the modules
    of a plot against the channel number; ``per_module`` has one row of
    channels per module."""
    import matplotlib.pyplot as plt

    for edge in np.cumsum([0] + [len(c) for c in per_module]):
        ax.axvline(
            edge,
            color=plt.rcParams["grid.color"],
            linestyle=plt.rcParams["grid.linestyle"],
            linewidth=plt.rcParams["grid.linewidth"],
            alpha=plt.rcParams["grid.alpha"],
            zorder=0.5,
        )


def plot_step(run, step):
    """Figures of one step; returns the scan viewers, which must be kept
    alive for the figures to stay interactive."""
    import matplotlib.pyplot as plt

    from .. import plot_scan as psc

    vth_name = f"vth{run.config['counter'] + 1}"
    scans = {
        "threshold": ("threshold scan with trimbits 0", f"Threshold ({vth_name}, DAC)"),
        "vtrim": ("vtrim scan with trimbits 63 at the target threshold", "Vtrim (DAC)"),
        "trimbits": ("trimbit scan at the target threshold and vtrim", "Trimbit"),
        "verify": ("threshold scan with the trimbits loaded", f"Threshold ({vth_name}, DAC)"),
    }
    viewers = []
    if run.has_scan(step):
        what, ylabel = scans[step]
        values, data, valid = run.read_scan(step)
        sstep = values[1] - values[0]
        viewer = psc.plot_thrscan(
            np.concatenate(data, axis=1),
            values[0],
            values[-1],
            sstep,
            ylabel=ylabel,
            title=_title(run, step, what, None),
        )
        _title(run, step, what, viewer.fig, suptitle=False)
        if step in ("threshold", "verify") and run.has(step, "fit"):  # the S-curves of a threshold scan
            masked = np.zeros(data.shape[::2], dtype=bool)  # (nmod, nchan)
            for imod, channels in enumerate(run.chanmask):
                masked[imod, channels] = True
            viewer.set_fit(np.concatenate(run.read(step, "fit")), fsc.evaluate, masked=masked.ravel())
        if step == "trimbits" and run.has(step, "trimbits") and run.has("threshold", "counts"):
            # without the fit the trimbit is the first with counts above target - sqrt(target), see find_trimbits
            counts = np.concatenate(run.read("threshold", "counts")) * run.target_scale("trimbits")
            viewer.set_chosen(
                np.concatenate(run.read(step, "trimbits")),
                target=counts,
                cut=None if run.config["fit_trimbits"] else counts - np.sqrt(counts),
            )
            if run.config["fit_trimbits"] and run.has(step, "fit") and run.has("threshold", "fit"):
                _show_trimbit_fit(viewer, run)
        if step == "vtrim" and run.has(step, "per_channel") and run.has(step, "vtrim"):
            per_channel = run.read(step, "per_channel")
            # a channel that never reaches its target is put at the end the scan is walked to, see find_target_vtrim
            end = values.min() if run.config["sign"] else values.max()
            masked = np.zeros(per_channel.shape, dtype=bool)
            for imod, channels in enumerate(run.chanmask):
                masked[imod, channels] = True
            viewer.set_reached(
                per_channel.ravel(),
                run.read(step, "vtrim"),
                target=np.concatenate(run.read("threshold", "counts")) * run.target_scale("vtrim"),
                never=(per_channel == end).ravel(),
                masked=masked.ravel(),
            )
        viewers.append(viewer)
    if step == "threshold" and run.has(step, "counts"):
        per_module = run.read(step, "counts")
        counts = np.concatenate(per_module).astype(float)
        fig, (ax, axh) = plt.subplots(1, 2, figsize=(11, 4.8), width_ratios=(3, 2), constrained_layout=True)
        ax.plot(counts)
        ax.set_xlabel("Channel")
        ax.set_ylabel("Target counts")
        # Histogram of the same counts; the range follows the bulk of the
        # channels (a few outliers must not squeeze it) and always holds
        # the recommended 1000 counts.
        recommended = 1000
        good = counts[np.isfinite(counts) & (counts > 0)]
        hi = max(1.2 * np.percentile(good, 99) if len(good) else 0, 1.2 * recommended)
        h = psc.histogram(good, 0, hi, hi / 100)
        psc.plot_histogram(axh, h)
        axh.stairs(h.values(), h.axes[0].edges, color="black", linewidth=0.6)
        axh.axvline(recommended, color="red", linestyle="--", label="recommended min")
        axh.set_xlim(0, hi)
        axh.set_xlabel("Target counts")
        axh.set_ylabel("Channels")
        axh.legend(fontsize=8)
        # left: horizontal grid lines, and vertical lines in the same style
        # on the module boundaries in place of the ones on the ticks
        ax.grid(True, axis="y")
        _module_edges(ax, per_module)
        ax.set_xlim(0, counts.size)
        axh.grid(True)
        _title(run, step, "target counts per channel (model at the target threshold)", fig)
        fig.show()
    if step == "trimbits" and run.has(step, "trimbits"):
        trimbits = run.read(step, "trimbits")
        fig, ax = plt.subplots(constrained_layout=True)
        ax.plot(np.concatenate(trimbits))
        ax.set_xlabel("Channel")
        ax.set_ylabel("Trimbit")
        _module_edges(ax, trimbits)
        ax.set_xlim(0, trimbits.size)
        _title(run, step, "trimbit chosen for every channel", fig)
        fig.show()
        fig1, ax1 = plt.subplots(constrained_layout=True)
        # without the masked channels, those of [chanmask] and those of mask_failed_fits alike;
        # the bins are centred on the trimbits
        from .plot import unmasked

        chanmask = run.chanmask
        for imod in range(len(trimbits)):
            psc.plot_histogram(
                ax1,
                psc.histogram(unmasked(trimbits[imod], chanmask[imod]), -0.5, 63.5, 1),
                color=f"C{imod % 10}",
                label=f"module {imod}",
            )
        ax1.set_xlim(-0.5, 63.5)
        ax1.grid(True)
        ax1.set_xlabel("Trimbit")
        ax1.set_ylabel("Channels")
        ax1.legend(fontsize=7, ncol=max(1, len(trimbits) // 8), title="trimbits per module")
        _title(run, step, "distribution of the trimbits per module, without the masked channels", fig1)
        fig1.show()
    if step == "verify" and run.has(step, "fit") and run.has("threshold", "fit"):
        # the first panel of the figures of ``mythencal plot``
        from .plot import plot_threshold_per_channel

        before, after = (np.nan_to_num(run.read(s, "fit")["flex"]) for s in ("threshold", "verify"))
        vth = [int(v) for v in run.read("threshold", "vth")] if run.has("threshold", "vth") else [None] * len(before)
        fig2, ax2 = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
        plot_threshold_per_channel(ax2, before, after, vth, list(range(len(before))), sigma=True)
        ax2.set_title("")
        _title(
            run,
            "dispersion",
            "fitted threshold of every channel before and after trimming, and the target threshold",
            fig2,
        )
        fig2.show()
    return viewers
