"""Analysis half of the trimming steps; needs no detector and no slsdet.

Every step of the trimming (see run) is split in two: the detector side
records a scan into the run file (acquire), and the functions here turn
the recorded scan into results. They read everything from the TrimRun and
write the results back, so a step can be analysed again later, on another
machine, with other parameters:

    run = TrimRun("standard_defaultGain_8000eV_200V_100ms_103.h5")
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
from .run import TrimRun, StepError, STEPS, SCAN_STEPS, missing_run_file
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


def find_target_vtrim(data, smin, smax, counts,chanmask, nSigma=5, return_channels=False):
    """Vtrim at which trimbit 63 brings the channels to their target counts.

    It is the median of the vtrim found for the channels minus ``nSigma``
    times their rms, but not below the lowest of them. Without a channel to
    go by (all masked or without target counts) it is 800, or 1500 for the
    other sign of the scan.

    ``counts`` is modified in place (masked channels get the median). With
    ``return_channels`` the vtrim found for every channel is returned too."""
    sstep = (smax - smin) / (data.shape[0] - 1) if data.shape[0] > 1 else 1
    vtrim = np.arange(smin, smax+sstep, sstep)[:data.shape[0]]
    inds=np.arange(0, vtrim.shape[0])
    if sstep>0 and fsc.sign:
        inds=np.flip(inds,0)
    if sstep<0 and not fsc.sign:
        inds=np.flip(inds,0)
    # Walk the scan from the baseline end and take the first vtrim where the
    # counts exceed the channel's target; the last visited vtrim if never.
    exceed = data[inds] > np.asarray(counts)[None, :]
    first = np.where(exceed.any(axis=0), exceed.argmax(axis=0), len(inds) - 1)
    flex = vtrim[inds][first].astype(np.float64)

    for ich in chanmask:
        counts[ich]=0
    vtrim0 = 800 if fsc.sign else 1500
    vv = flex[counts > 0]
    if len(vv):
        vtrim0 = max(np.median(vv) - nSigma * np.sqrt(np.var(vv)), min(vv))
    if len(counts[counts==0])>0:
        counts[counts==0]=np.median(counts[counts>0])
    if return_channels:
        return vtrim0, flex
    return vtrim0

def find_trimbits(data, counts, smin=0, smax=63):
    if data.shape[0] <= 1:
        raise ValueError("trimbit scan needs more than one step")
    sstep=(smax-smin)/(data.shape[0]-1)

    trims = np.arange(smin, smax+sstep, sstep)[:data.shape[0]]

    inds=np.arange(0, trims.shape[0])
    if not fsc.sign:
        inds=np.flip(inds,0)

    # First trimbit (in walk order) where the counts exceed target - sqrt(target)
    # and the point at the next array index does too (the last index needs no
    # neighbour); the last visited trimbit if no point qualifies.
    target = np.asarray(counts) - np.sqrt(np.asarray(counts))
    above = data > target[None, :]
    above_next = np.vstack([above[1:], np.ones((1, above.shape[1]), dtype=bool)])
    ok = (above & above_next)[inds]
    first = np.where(ok.any(axis=0), ok.argmax(axis=0), len(inds) - 1)
    tb = trims[inds][first].astype(np.int32)
    return np.clip(tb, 0, 63)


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
    print("WARNING:", message)


def _warn_lost(step, valid):
    lost = np.argwhere(~valid)
    if len(lost):
        print(f"WARNING: {len(lost)} frame(s) of the {step} scan were lost and are zero:",
              ", ".join(f"module {m} step {s}" for m, s in lost[:10]), "..." if len(lost) > 10 else "")


def _fit_modules(run, step, nsigma):
    """S-curve fit of every module of a threshold scan: target threshold
    (nmod), target counts and fit records (nmod, nchan)."""
    cfg = run.config
    values, data, valid = run.read_scan(step)
    _warn_lost(step, valid)
    chanmask = run.chanmask
    nmod = data.shape[0]
    fsc.sign = bool(cfg["sign"])
    vth = np.zeros(nmod, dtype=np.int32)
    counts = np.zeros((nmod, data.shape[2]), dtype=np.int32)
    fit = np.zeros((nmod, data.shape[2]), dtype=fsc.FIT_DTYPE)
    for imod in range(nmod):
        vth[imod], counts[imod], fit[imod] = find_target_threshold(
            data[imod], values[0], values[-1], cfg["nph"][imod], cfg["flex0"], chanmask[imod], nsigma)
    return vth, counts, fit


def analyze_threshold(run, force=False):
    """Fit the untrimmed threshold scan; target threshold per module and
    target counts per channel."""
    if run.has_scan("threshold"):                  # without one the fit says so
        print(report.scan_line(f"vth{run.config['counter'] + 1}", run.read("threshold", "values"),
                               run.attrs("threshold").get("acquired")))
    vth, counts, fit = _fit_modules(run, "threshold", run.config["nsigma"])
    run.write_results("threshold", vth=vth, counts=counts, fit=fit)
    print(report.threshold_report(run, vth, counts, fit))
    return vth


def analyze_vtrim(run, force=False):
    """Vtrim per module from the vtrim scan with trimbits 63."""
    run.require("threshold", "vth", "counts")
    cfg = run.config
    values, data, valid = run.read_scan("vtrim")
    print(report.scan_line("vtrim", values, run.attrs("vtrim").get("acquired")))
    _check_used(run, "vtrim", "vth", "threshold", force)
    _warn_lost("vtrim", valid)
    counts = run.read("threshold", "counts")
    chanmask = run.chanmask
    fsc.sign = bool(cfg["sign"])
    nmod = data.shape[0]
    vtrim = np.zeros(nmod, dtype=np.int32)
    per_channel = np.zeros((nmod, data.shape[2]))
    for imod in range(nmod):
        # find_target_vtrim fills in the counts of masked channels: on a copy
        vtrim[imod], per_channel[imod] = find_target_vtrim(
            data[imod], values[0], values[-1], counts[imod].copy(), chanmask[imod], cfg["nsigma_vtrim"],
            return_channels=True)
    run.write_results("vtrim", vtrim=vtrim, per_channel=per_channel)
    print(report.vtrim_report(run))
    return vtrim


def analyze_trimbits(run, force=False):
    """Trimbit per channel from the trimbit scan."""
    run.require("threshold", "vth", "counts")
    run.require("vtrim", "vtrim")
    values, data, valid = run.read_scan("trimbits")
    print(report.scan_line("trimbits", values, run.attrs("trimbits").get("acquired")))
    _check_used(run, "trimbits", "vth", "threshold", force)
    _check_used(run, "trimbits", "vtrim", "vtrim", force)
    _warn_lost("trimbits", valid)
    counts = run.read("threshold", "counts")
    fsc.sign = bool(run.config["sign"])
    nmod = data.shape[0]
    trimbits = np.zeros((nmod, data.shape[2]), dtype=np.int32)
    for imod in range(nmod):
        trimbits[imod] = find_trimbits(data[imod], counts[imod], values[0], values[-1])
    run.write_results("trimbits", trimbits=trimbits)
    print(report.trimbits_report(run, trimbits))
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
    run.write_results("trimfile", attrs={"gaincaps": int(gaincaps)}, dacs=dacs, trimbits=trimbits,
                      files=np.array(files))
    return base


def analyze_trimfile(run, force=False):
    """The trimfile step without detector, see write_trim_files."""
    written = []
    base = write_trim_files(run, force=force, written=written)
    print(report.trimfile_report(run, written, loaded=False))
    return base


def analyze_verify(run, force=False):
    """Fit the threshold scan taken with the trimbit files loaded."""
    for name, source in (("vth", "threshold"), ("vtrim", "vtrim"), ("trimbits", "trimbits")):
        run.require(source, name)
    run.read_scan("verify")
    for name, source in (("vth", "threshold"), ("vtrim", "vtrim"), ("trimbits", "trimbits")):
        _check_used(run, "verify", name, source, force)
    vth, counts, fit = _fit_modules(run, "verify", 0)
    for imod in range(len(vth)):
        flex = fit[imod]["flex"][fit[imod]["flex"] > 0]
        print("MODULE", imod, "TRIMMED THRESHOLD median", np.median(flex) if len(flex) else 0,
              "RMS", np.std(flex) if len(flex) else 0)
    run.write_results("verify", fit=fit)
    report_dispersion(run)
    return fit


def report_dispersion(run):
    for label, step in (("before", "threshold"), ("after", "verify")):
        if run.has(step, "fit"):
            flex = run.read(step, "fit")["flex"]
            v = flex[flex > 0]
            if len(v):
                print("THRESHOLD DISPERSION", label, "trimming: median", np.median(v), "RMS", np.std(v),
                      "channels", len(v))


ANALYSIS = {"threshold": analyze_threshold, "vtrim": analyze_vtrim, "trimbits": analyze_trimbits,
            "trimfile": analyze_trimfile, "verify": analyze_verify}


def analyze_step(run, step, force=False, header=True):
    """Compute the results of one step from its recorded scan and print
    what it found; ``header`` is false when the header of the step has been
    printed, before its scan."""
    if step not in ANALYSIS:
        raise KeyError(f"unknown step '{step}', the steps are {', '.join(STEPS)}")
    if step not in report.TITLES:
        print(f"*** Analysing step {step}")
    elif header:
        print(report.header(step))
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
def continue_run(cfg, gain):
    """The existing run file of a gain mode, with the analysis settings of
    the configuration. The settings the scans were recorded with must be the
    ones of the configuration."""
    path = trimconfig.run_path(cfg, gain)
    if not path.is_file():
        raise StepError(f"{missing_run_file(path)}. The file name is made of the settings, gain, energy,"
                        " highvoltage, exptime and findex of the configuration; to start a new run"
                        " 'threshold' must be among the steps")
    run=TrimRun(path)
    old=run.config
    recorded=dict(exptime=cfg["exptime"], highvoltage=cfg["highvoltage"], vicin=cfg["vicin"],
                  settings=trimconfig.SETTINGS_NAME[gain["settings"]],
                  threshold_scan=gain["threshold_scan"])
    differ=[f"{key} is {value} in the configuration, the run was taken with {old[key]}"
            for key, value in recorded.items() if old[key]!=value]
    if differ:
        raise StepError(f"{path.name}: " + "; ".join(differ)
                        + ". Start a new run with 'threshold' among the steps to change this")
    nmod=run.nmod
    new=dict(nsigma=float(cfg["nsigma"]), nsigma_vtrim=float(cfg["nsigma_vtrim"]),
             nph=trimconfig.per_module_nph(cfg, nmod), write_raw=cfg["write_raw"])
    chanmask=trimconfig.chanmask_lists(cfg, nmod)
    changed={key: (old[key], value) for key, value in new.items() if old[key]!=value}
    if run.chanmask!=chanmask:
        changed["chanmask"]=("...", "...")
        run.set_chanmask(chanmask)
    run.set_config(**new)
    for key, (was, now) in changed.items():
        print(f"NOTE {key} changed" + ("" if key=="chanmask" else f" from {was} to {now}")
              + ": it takes effect in the steps that are analysed again")
    return run


def analyze_config(cfg, gain):
    """Run the steps of the configuration ``cfg`` for one of its gain modes
    on the existing run file, without detector. Returns the TrimRun and the
    scan viewers of the figures."""
    run = continue_run(cfg, gain)
    report.set_verbose(cfg["verbose"])
    print("analysing", run.path, "steps", cfg["steps"])
    run.set_source(cfg.get("source", ""), cfg.get("source_file", ""))
    viewers = []
    try:
        for step in cfg["steps"]:
            analyze_step(run, step, force=cfg["force"])
            if cfg["plot"]:
                viewers.extend(plot_step(run, step))
    finally:
        print(run.summary())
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
        ax.axvline(edge, color=plt.rcParams["grid.color"], linestyle=plt.rcParams["grid.linestyle"],
                   linewidth=plt.rcParams["grid.linewidth"], alpha=plt.rcParams["grid.alpha"], zorder=0.5)


def plot_step(run, step):
    """Figures of one step; returns the scan viewers, which must be kept
    alive for the figures to stay interactive."""
    import matplotlib.pyplot as plt
    from .. import plot_scan as psc

    vth_name = f"vth{run.config['counter'] + 1}"
    scans = {"threshold": ("threshold scan with trimbits 0", f"Threshold ({vth_name}, DAC)"),
             "vtrim": ("vtrim scan with trimbits 63 at the target threshold", "Vtrim (DAC)"),
             "trimbits": ("trimbit scan at the target threshold and vtrim", "Trimbit"),
             "verify": ("threshold scan with the trimbits loaded", f"Threshold ({vth_name}, DAC)")}
    viewers = []
    if run.has_scan(step):
        what, ylabel = scans[step]
        values, data, valid = run.read_scan(step)
        sstep = values[1] - values[0]
        viewer = psc.plot_thrscan(np.concatenate(data, axis=1), values[0], values[-1], sstep, ylabel=ylabel,
                                  title=_title(run, step, what, None))
        _title(run, step, what, viewer.fig, suptitle=False)
        if run.has(step, "fit"):
            masked = np.zeros(data.shape[::2], dtype=bool)            # (nmod, nchan)
            for imod, channels in enumerate(run.chanmask):
                masked[imod, channels] = True
            viewer.set_fit(np.concatenate(run.read(step, "fit")), fsc.evaluate, masked=masked.ravel())
        if step == "trimbits" and run.has(step, "trimbits") and run.has("threshold", "counts"):
            # the trimbit is the first with counts above target - sqrt(target), see find_trimbits
            counts = np.concatenate(run.read("threshold", "counts")).astype(float)
            viewer.set_chosen(np.concatenate(run.read(step, "trimbits")), target=counts,
                              cut=counts - np.sqrt(counts))
        if step == "vtrim" and run.has(step, "per_channel") and run.has(step, "vtrim"):
            per_channel = run.read(step, "per_channel")
            # a channel that never reaches its target is put at the end the scan is walked to, see find_target_vtrim
            end = values.min() if run.config["sign"] else values.max()
            masked = np.zeros(per_channel.shape, dtype=bool)
            for imod, channels in enumerate(run.chanmask):
                masked[imod, channels] = True
            viewer.set_reached(per_channel.ravel(), run.read(step, "vtrim"),
                               target=np.concatenate(run.read("threshold", "counts")).astype(float),
                               never=(per_channel == end).ravel(), masked=masked.ravel())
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
        for imod in range(len(trimbits)):
            psc.plot_histogram(ax1, psc.histogram(trimbits[imod], 0, 64, 1), color=f"C{imod % 10}",
                               label=f"module {imod}")
        ax1.set_xlabel("Trimbit")
        ax1.set_ylabel("Channels")
        ax1.legend(fontsize=7, ncol=max(1, len(trimbits) // 8), title="trimbits per module")
        _title(run, step, "distribution of the trimbits per module", fig1)
        fig1.show()
    if step == "verify" and run.has(step, "fit") and run.has("threshold", "fit"):
        # the first panel of the figures of ``mythencal plot``
        from .plot import plot_threshold_per_channel
        before, after = (np.nan_to_num(run.read(s, "fit")["flex"]) for s in ("threshold", "verify"))
        vth = [int(v) for v in run.read("threshold", "vth")] if run.has("threshold", "vth") else [None] * len(before)
        fig2, ax2 = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
        plot_threshold_per_channel(ax2, before, after, vth, list(range(len(before))), sigma=True)
        ax2.set_title("")
        _title(run, "dispersion", "fitted threshold of every channel before and after trimming,"
                                  " and the target threshold", fig2)
        fig2.show()
    return viewers
