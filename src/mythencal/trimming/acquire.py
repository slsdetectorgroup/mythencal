"""Detector side of the trimming: record the scans and drive the steps.

The trimming is five steps (see run for the file they share):

    threshold   threshold scan with trimbits 0 -> target threshold and counts
    vtrim       vtrim scan with trimbits 63    -> vtrim per module
    trimbits    trimbit scan                   -> trimbit per channel
    trimfile    write the trimbit files and load them
    verify      threshold scan with the trimbits loaded

``trim_config`` runs the steps of a configuration file, ``run_steps`` any of
them on an existing run file; each step configures the detector from the run
file, so it does not depend on what ran before in the same process. The
scans are stored in the run file, the receiver writes no raw files unless
the configuration says ``write_raw``. The analysis of the scans is in
analysis and needs no detector. ``det`` is a detector.Detector and ``rx``
its receivers (make_receivers).
"""

import time
from pathlib import Path

import numpy as np
from matplotlib._pylab_helpers import Gcf

from .. import fit_scurve as fsc
from ..zmqreceiver import ZmqReceiver, to_dtype
from . import config as trimconfig
from . import report
from .analysis import analyze_step, continue_run, ordered, plot_step, trim_file_base, write_trim_files
from .detector import COUNTER_DAC
from .run import (
    NCHAN,
    SETTINGS_DACS,
    STEPS,
    TrimRun,
    scan_values,
    settings_dacs,
    step_exptime,
    trimbit_scan,
    verify_scan,
)

DAC_SETTLE = 0.05  # seconds between setting the dac and starting the detector

_viewers = []  # scan viewers of the steps, kept alive so that they stay interactive


def wait(seconds):
    """Sleep while keeping open figures painted and responsive.

    Runs the GUI event loop for the interval, so plots made earlier show up
    during the scan instead of at the end. Unlike plt.pause it does not
    re-show the figures, which would raise every window and move the
    keyboard focus around on each call."""
    managers = Gcf.get_all_fig_managers()
    if not managers:
        time.sleep(seconds)
    elif seconds > 0:
        managers[0].canvas.start_event_loop(seconds)
    else:
        managers[0].canvas.flush_events()


def make_receivers(det):
    return [ZmqReceiver(endpoint) for endpoint in det.zmq_endpoints()]


def scan(det, rx, dac, start, stop, step, progress=True):
    """Step ``dac`` (a dac name, or "trimbits") from start to stop and return
    the counts (nmod, nsteps, nchan) and valid (nmod, nsteps), which is False
    for a frame that was not received (incomplete, or not there within the
    timeout of the receiver); its counts are zero.

    Shows a progress bar over the steps (see report.track)."""
    nmod = det.nmod
    values = range(start, stop + step, step)
    nsteps = len(values)
    data = np.zeros((nmod, nsteps, len(det.counters) * NCHAN), dtype=to_dtype(det.dr))
    valid = np.zeros((nmod, nsteps), dtype=bool)
    frames = []
    caught = 0
    det.start_receiver()
    name = f"scan {dac}"
    t_scan = time.perf_counter()
    for value in report.track(values, name, show=progress):
        if dac == "trimbits":
            det.set_trimval(value)
        else:
            det.set_dac(dac, value)
        wait(DAC_SETTLE)
        nf = det.expose(wait)
        if nf > caught:
            caught = nf
            frames.append([r.receive_one_frame() for r in rx])
    t_loop = time.perf_counter() - t_scan

    def store(i, imod, counts, header):
        if header is None:
            print(f"step {i} module {imod}: no frame within the timeout")
        elif counts is None:
            print(f"step {i} module {imod}: lost frame")
        elif header["frameIndex"] < nsteps:
            data[imod, header["frameIndex"]] = counts
            valid[imod, header["frameIndex"]] = True
        else:
            print(f"step {i} module {imod}: frame {header['frameIndex']} outside the scan", header)

    for i, frame in enumerate(frames):
        for imod, (counts, header) in enumerate(frame):
            store(i, imod, counts, header)

    det.stop_receiver()
    # The end-of-acquisition message. A frame that came after its timeout is
    # still ahead of it in the stream: it is stored, and does not stay behind
    # for the next scan.
    for imod, r in enumerate(rx):
        for _ in range(nsteps + 1):
            counts, header = r.receive_one_frame()
            if header is None or not header.get("data", 0):
                break
            store("late", imod, counts, header)
    if progress:
        exposure = nsteps * det.exptime
        settle = nsteps * DAC_SETTLE
        overhead = t_loop - exposure - settle
        report.detail(
            f"{name}: {nsteps} steps in {t_loop:.2f} s = exposure {exposure:.2f} s"
            f" + settle {settle:.2f} s + overhead {overhead:.2f} s"
            f" ({1e3 * overhead / nsteps:.1f} ms/step)"
        )
    return data, valid


###########################################################
# Run file and detector configuration
###########################################################


def new_run(det, name, minthr, maxthr, thrstep, nph, nsigma, chanmask, path=None, counter=0, write_raw=False, **extra):
    """Start the run file of a trimming with the detector as it is set up now
    (gain, settings, exposure time of the threshold scan, high voltage, vicin). The file is
    <fpath>/<name>_<findex>.h5 of the detector unless ``path`` is given; an
    existing file is replaced. ``nph`` is the expected plateau: one entry
    per module, one number for all, or None for the automatic noise cut.
    ``extra`` are further configuration values, see run.DEFAULT_CONFIG."""
    state = det.state()
    config = dict(
        name=name,
        counter=counter,
        threshold_scan=(minthr, maxthr, thrstep),
        nsigma=nsigma,
        nph=nph,
        sign=bool(fsc.sign),
        write_raw=write_raw,
        **state,
        **extra,
    )
    if path is None:
        path = Path(det.fpath) / f"{name}_{state['findex']}.h5"
    return TrimRun.create(path, config, det.serials, chanmask, det.dacs(), overwrite=True)


def apply_config(det, cfg, step="threshold"):
    """Set up the detector as the run file says, with the exposure time of
    ``step``, vrpreamp and vrshaper after the settings when the run has them.
    Every step starts with this and then sets its own trimbits, vtrim and
    thresholds."""
    det.configure(
        step_exptime(cfg, step),
        cfg["highvoltage"],
        cfg["vicin"],
        cfg["gaincaps"],
        cfg["settings"],
        cfg["write_raw"],
        dacs=settings_dacs(cfg),
    )


def _scan(det, rx, run, tag, dac, rng):
    """One scan over the (start, stop, step) range: values, counts, valid."""
    cfg = run.config
    if cfg["write_raw"]:
        det.set_file(f"{cfg['name']}_{tag}_c{cfg['counter']}", cfg["findex"])
    start, stop, step = (int(v) for v in rng)
    data, valid = scan(det, rx, dac, start, stop, step)
    return scan_values(start, stop, step), data, valid


###########################################################
# Threshold scan with trimbits=0 to find target threshold
###########################################################


def acquire_threshold(det, rx, run):
    cfg = run.config
    ic = cfg["counter"]
    apply_config(det, cfg)
    det.set_trimval(0)
    det.set_dac("vtrim", 2800)
    det.set_counters([ic])
    det.set_thresholds(None, counter=ic)
    values, data, valid = _scan(det, rx, run, "TB0", COUNTER_DAC[ic], cfg["threshold_scan"])
    run.write_scan("threshold", values, data, valid)


###########################################################
# Vtrim scan with trimbits=63 to find target vtrim
###########################################################


def acquire_vtrim(det, rx, run):
    """The vtrim scan; with a fixed vtrim for every module there is none, and
    a scan the run file has from before is removed."""
    run.require("threshold", "vth")
    cfg = run.config
    if all(v is not None for v in cfg["vtrim"]):
        run.clear("vtrim")
        return
    ic = cfg["counter"]
    vth = run.read("threshold", "vth")
    apply_config(det, cfg, "vtrim")
    det.set_trimval(63)
    det.set_counters([ic])
    det.set_thresholds(vth, counter=ic)
    values, data, valid = _scan(det, rx, run, "TB63", "vtrim", cfg["vtrim_scan"])
    run.write_scan("vtrim", values, data, valid, vth=vth)


###########################################################
# Trimbit scan to find target trimbits
###########################################################


def acquire_trimbits(det, rx, run):
    run.require("threshold", "vth")
    run.require("vtrim", "vtrim")
    cfg = run.config
    ic = cfg["counter"]
    vth = run.read("threshold", "vth")
    vtrim = run.read("vtrim", "vtrim")
    apply_config(det, cfg, "trimbits")
    det.set_counters([ic])
    det.set_thresholds(vth, counter=ic)
    det.set_dac("vtrim", vtrim)
    values, data, valid = _scan(det, rx, run, "TBscan", "trimbits", trimbit_scan(cfg))
    run.write_scan("trimbits", values, data, valid, vth=vth, vtrim=vtrim)


###########################################################
# Trimbit files
###########################################################


def write_and_load_trim_files(det, run):
    """Set the target thresholds (the same for the three counters) and vtrim,
    write the trimbit files with the dacs of the detector and load them."""
    run.require("threshold", "vth")
    run.require("vtrim", "vtrim")
    run.require("trimbits", "trimbits")
    vth = run.read("threshold", "vth")
    vtrim = run.read("vtrim", "vtrim")
    apply_config(det, run.config)
    det.set_counters([0, 1, 2])
    det.set_thresholds(vth)
    det.set_dac("vtrim", vtrim)
    report.out(report.header("trimfile"))
    written = []
    base = write_trim_files(run, dacs=det.dacs(), gaincaps=det.gaincaps, written=written)
    det.load_trimbits(base)
    report.out(report.trimfile_report(run, written, loaded=True))
    return base


###########################################################
# Test trimming
###########################################################


def acquire_verify(det, rx, run):
    for step, name in (("threshold", "vth"), ("vtrim", "vtrim"), ("trimbits", "trimbits")):
        run.require(step, name)
    run.require("trimfile", "files")
    cfg = run.config
    ic = cfg["counter"]
    base = trim_file_base(run)
    apply_config(det, cfg, "verify")
    det.load_trimbits(base)
    det.set_counters([ic])
    det.set_thresholds(None, counter=ic)
    values, data, valid = _scan(det, rx, run, "trimmed", COUNTER_DAC[ic], verify_scan(cfg))
    run.write_scan(
        "verify",
        values,
        data,
        valid,
        vth=run.read("threshold", "vth"),
        vtrim=run.read("vtrim", "vtrim"),
        trimbits=run.read("trimfile", "trimbits"),
    )
    # the scan leaves the thresholds at its last value: back to the trimmed state
    det.set_counters([0, 1, 2])
    det.load_trimbits(base)


ACQUIRE = {
    "threshold": acquire_threshold,
    "vtrim": acquire_vtrim,
    "trimbits": acquire_trimbits,
    "verify": acquire_verify,
}


###########################################################
# Steps
###########################################################


def run_step(det, rx, run, step, analyze_only=False, plot=True, force=False):
    """Run one step on the run file: record its scan (unless analyze_only)
    and compute its results. The trimfile step writes the trimbit files and,
    with a detector, loads them."""
    if step not in STEPS:
        raise KeyError(f"unknown step '{step}', the steps are {', '.join(STEPS)}")
    if step == "trimfile" and not analyze_only:
        write_and_load_trim_files(det, run)
    else:
        if not analyze_only:
            report.out(report.header(step))  # before the scan; the analysis does not repeat it
            ACQUIRE[step](det, rx, run)
        analyze_step(run, step, force=force, header=analyze_only)
    if plot and step != "trimfile":
        _viewers.extend(plot_step(run, step))


def run_steps(det, rx, run, steps=None, analyze_only=False, plot=True, force=False):
    """Run ``steps`` (all five by default) in the order of the trimming."""
    for step in ordered(STEPS if steps is None else steps):
        run_step(det, rx, run, step, analyze_only=analyze_only, plot=plot, force=force)


def trim_config(det, rx, cfg, gain):
    """Run the steps of the configuration ``cfg`` (config.load_config) for
    one of its gain modes; ``det`` and ``rx`` may be None with analyze_only.

    With 'threshold' among the steps (and a detector) the detector is set up
    from the configuration and a new run file is started. Otherwise the
    steps are run on the existing run file. Returns the TrimRun."""
    steps = cfg["steps"]
    name = trimconfig.run_name(cfg, gain)
    if "threshold" in steps and not cfg["analyze_only"]:
        nmod = det.nmod
        nph = trimconfig.per_module_nph(cfg, nmod)  # these fail here, before the detector is touched
        vtrim = trimconfig.per_module_vtrim(cfg, nmod)
        chanmask = trimconfig.chanmask_lists(cfg, nmod)
        folder = trimconfig.run_folder(cfg, gain)
        det.stop_receiver()
        det.configure(
            cfg["exptime"],
            cfg["highvoltage"],
            cfg["vicin"],
            det.gain_caps(gain["gain"]),
            trimconfig.SETTINGS_NAME[gain["settings"]],
            cfg["write_raw"],
            dacs=settings_dacs(gain),
        )
        det.set_file(name, cfg["findex"], f"{folder}/")
        det.set_counters([0, 1, 2])
        run = new_run(
            det,
            name,
            *gain["threshold_scan"],
            nph,
            cfg["nsigma"],
            chanmask,
            path=trimconfig.run_path(cfg, gain),
            write_raw=cfg["write_raw"],
            nsigma_vtrim=cfg["nsigma_vtrim"],
            vtrim=vtrim,
            fit_trimbits=cfg["fit_trimbits"],
            mask_failed_fits=cfg["mask_failed_fits"],
            **{key: gain.get(key) for key in SETTINGS_DACS},
            **trimconfig.scan_settings(cfg),
        )
        how, notes = "new", []
    else:
        how, notes = "continued", []
        run = continue_run(cfg, gain, notes)
    run.set_source(cfg.get("source", ""), cfg.get("source_file", ""))
    report.set_verbose(cfg["verbose"])
    report.out(report.opening(run, steps, how, notes))
    try:
        run_steps(det, rx, run, steps, analyze_only=cfg["analyze_only"], plot=cfg["plot"], force=cfg["force"])
    finally:
        report.out(report.closing(run))
    return run
