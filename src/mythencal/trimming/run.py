"""HDF5 file of one trimming run: configuration, recorded scans and results.

The trimming is done in five steps, each with a group of its own in the file:

    /config      attributes: name, findex, counter, gaincaps, settings, exptime,
                 highvoltage, vicin, dr, scan ranges, nsigma, nph, ...; vrpreamp
                 and vrshaper when they are not those of the settings; created,
                 version (of this package); source, source_file (the configuration file)
        serials  [nmod]          module serial numbers
        chanmask [nmod, 1280]    True for channels left out of the analysis by the configuration
        dacs     [ndac, nmod]    dacs of the detector when the run was created
    /threshold   threshold scan with trimbits 0
        values [nsteps], data [nmod, nsteps, 1280], valid [nmod, nsteps]; attribute exptime
        fit [nmod, 1280] (fit_scurve.FIT_DTYPE), vth [nmod], counts [nmod, 1280]
        failed [nmod, 1280]  True for channels masked because their fit failed (mask_failed_fits)
    /vtrim       vtrim scan with trimbits 63 at the target threshold
        values, data, valid, vth_used [nmod]
        per_channel [nmod, 1280], vtrim [nmod], fixed [nmod] (True: the vtrim is the one of the
        configuration; when that holds for every module there is no scan and no per_channel)
    /trimbits    trimbit scan at the target threshold and vtrim
        values, data, valid, vth_used, vtrim_used
        trimbits [nmod, 1280], fit [nmod, 1280] (analysis.TRIMBIT_FIT_DTYPE)
    /trimfile    what was written to the trimbit files
        dacs [ndac, nmod], trimbits [nmod, 1280], files [nmod]; attribute gaincaps
    /verify      threshold scan with the trimbit files loaded
        values, data, valid, vth_used, vtrim_used, trimbits_used
        fit [nmod, 1280]

``values``, ``data`` and ``valid`` are what the detector recorded (``valid``
is False for a frame that was lost), the ``*_used`` datasets are the settings
the scan was taken with, and the rest are results that can be computed again
from the recorded data. Every scan has an exposure time of its own (the
``exptime`` attribute of its group): the target counts of the threshold scan
are scaled to the exposure of the scan they are compared with.

Every step group has a ``status`` attribute:

    acquired   the scan is recorded, there are no results yet
    done       the results are up to date
    stale      an earlier step was run again after these results were made

A step without a group is ``missing``. Writing the scan or the results of a
step marks the results of all later steps as stale. Whether a recorded scan
can still be used is a separate question, answered by comparing its ``*_used``
datasets with the current results of the earlier steps (see analysis).

The file is opened and closed for every read and write, so a crash in the
middle of a scan leaves the earlier steps intact.
"""

import time
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np

NCHAN = 1280
STEPS = ("threshold", "vtrim", "trimbits", "trimfile", "verify")
SCAN_STEPS = ("threshold", "vtrim", "trimbits", "verify")
SCAN_DATASETS = ("values", "data", "valid")

# Every key of the configuration with its default. nph is the expected
# plateau of the S-curve fit per module, None for the automatic noise cut.
# vtrim is a fixed vtrim per module, None for the one chosen from the vtrim scan.
# exptime is the exposure of the threshold scan; the other scans have it too
# unless exptime_<step> is given. The verify scan has the range of the
# threshold scan, moved by verify_offset, in steps of verify_step (None: the
# step of the threshold scan). The trimbit scan covers 0 to 63 in steps of
# trimbit_step, see trimbit_scan. vrpreamp and vrshaper are None for the values
# that loading the settings puts on the detector.
DEFAULT_CONFIG = dict(
    name="",
    findex=0,
    counter=0,
    gaincaps=0,
    settings="STANDARD",
    exptime=0.1,
    highvoltage=200,
    vicin=1500,
    vrpreamp=None,
    vrshaper=None,
    dr=32,
    exptime_vtrim=None,
    exptime_trimbits=None,
    exptime_verify=None,
    threshold_scan=(1400, 900, -5),
    vtrim_scan=(0, 2800, 20),
    trimbit_step=1,
    verify_offset=100,
    verify_step=None,
    nsigma=3.0,
    nsigma_vtrim=3.0,
    vtrim=None,
    fit_trimbits=True,
    nph=None,
    flex0=1500.0,
    sign=True,
    mask_failed_fits=False,
    write_raw=False,
)


MAX_TRIMBIT = 63
MAX_TRIMBIT_STEP = 8  # coarser, the fit of the trimbit scan has too few points around the target
STEP_EXPTIME = {"vtrim": "exptime_vtrim", "trimbits": "exptime_trimbits", "verify": "exptime_verify"}
# keys that are not stored when they are None: the value then follows another key
FOLLOWING = (*STEP_EXPTIME.values(), "verify_step")
# keys with one entry per module, None for a module that is left to the analysis
# dacs that loading the settings sets, and that are set after it when they are not None
SETTINGS_DACS = ("vrpreamp", "vrshaper")
DAC_MAX = 4095
PER_MODULE = {"nph": "None for the automatic noise cut", "vtrim": "None for the vtrim of the scan"}


def settings_dacs(cfg):
    """The dacs of ``cfg`` (a configuration, or a [[gains]] block) that are
    set after the settings are loaded, as {name: value}."""
    return {key: int(cfg[key]) for key in SETTINGS_DACS if cfg.get(key) is not None}


def step_exptime(cfg, step):
    """Exposure time of the scan of ``step`` in the configuration ``cfg``."""
    value = cfg.get(STEP_EXPTIME.get(step, "exptime"))
    return float(cfg["exptime"] if value is None else value)


def verify_scan(cfg):
    """(start, stop, step) of the verify scan: the range of the threshold
    scan moved by verify_offset, in steps of verify_step; the stop is the
    last value of the scan."""
    start, stop, step = (int(v) for v in cfg["threshold_scan"])
    if cfg.get("verify_step") is not None:
        step = int(cfg["verify_step"]) * (1 if step > 0 else -1)
    stop = start + ((stop - start) // step) * step
    off = int(cfg["verify_offset"])
    return start + off, stop + off, step


def trimbit_scan(cfg):
    """(start, stop, step) of the trimbit scan in steps of trimbit_step; the
    stop is the last value of the scan. Steps that do not end on 63 leave
    some trimbits over: the scan is centred in the range, with the smaller
    half of them before its start (1 to 61 in steps of 4, 3 to 59 in steps of
    8). The trimbits beyond its ends are less than a step away and can be
    chosen all the same, see analysis.find_trimbits."""
    step = int(cfg["trimbit_step"])
    start = (MAX_TRIMBIT % step) // 2
    return start, start + (MAX_TRIMBIT // step) * step, step


def exposure_text(cfg):
    """The exposure time of the scans as text, naming the ones that differ
    from that of the threshold scan."""
    other = [
        f"{step} {step_exptime(cfg, step):g} s" for step in STEP_EXPTIME if step_exptime(cfg, step) != cfg["exptime"]
    ]
    return f"{cfg['exptime']:g} s" + (f" ({', '.join(other)})" if other else "")


class StepError(RuntimeError):
    """A step cannot run: its inputs are missing, stale or do not match."""


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def scan_values(start, stop, step):
    """Scanned values of a (start, stop, step) range, stop included."""
    return np.arange(start, stop + step, step)


def missing_run_file(path):
    """What to say when the run file ``path`` is not there: its full path,
    and the run files that are in its folder, if any."""
    path = Path(path).expanduser().absolute()
    if path.is_dir():
        return f"{path} is a folder, not a trimming run file"
    if not path.parent.is_dir():
        return f"no trimming run file {path}: the folder {path.parent} does not exist"
    others = sorted(f.name for f in path.parent.glob("*.h5"))
    found = f"it has {', '.join(others)}" if others else "it has no .h5 files"
    return f"no trimming run file {path}: not in the folder {path.parent}, {found}"


class TrimRun:
    """One trimming run in an HDF5 file, see the module documentation."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(missing_run_file(self.path))

    def __repr__(self):
        return f"TrimRun({str(self.path)!r})"

    # ------------------------------------------------------------ creation
    @classmethod
    def create(cls, path, config, serials, chanmask=None, dacs=None, overwrite=False):
        """Start a new file. ``config`` overrides DEFAULT_CONFIG, ``chanmask``
        is a list of channel lists, one per module, ``dacs`` (ndac, nmod) the
        dac values of the detector, kept for writing trimbit files offline."""
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists; pass overwrite=True to start the run again")
        unknown = set(config) - set(DEFAULT_CONFIG)
        if unknown:
            raise KeyError(f"unknown configuration key(s) {sorted(unknown)}")
        serials = np.asarray(serials, dtype=np.int64)
        nmod = len(serials)
        cfg = dict(DEFAULT_CONFIG, **config)
        mask = np.zeros((nmod, NCHAN), dtype=bool)
        if chanmask is not None:
            if len(chanmask) < nmod:
                raise ValueError(f"chanmask has {len(chanmask)} entries for {nmod} modules")
            for imod in range(nmod):
                mask[imod, np.asarray(list(chanmask[imod]), dtype=int)] = True
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            g = f.create_group("config")
            g.attrs["created"] = _now()
            g.attrs["version"] = version("mythencal")
            g.create_dataset("serials", data=serials)
            g.create_dataset("chanmask", data=mask)
            if dacs is not None:
                g.create_dataset("dacs", data=np.asarray(dacs, dtype=np.int32))
        run = cls(path)
        run.set_config(**cfg)
        return run

    # ------------------------------------------------------- configuration
    @property
    def nmod(self):
        return len(self.serials)

    @property
    def serials(self):
        with h5py.File(self.path, "r") as f:
            return f["config/serials"][...]

    @property
    def chanmask(self):
        """Masked channels as a list of channel lists, one per module: those
        of the configuration and the ones the threshold step masked because
        their fit failed (``mask_failed_fits``)."""
        with h5py.File(self.path, "r") as f:
            mask = f["config/chanmask"][...]
            if "threshold/failed" in f:
                failed = f["threshold/failed"][...]
                mask[:, : failed.shape[1]] |= failed
        return [[int(c) for c in np.flatnonzero(m)] for m in mask]

    @property
    def config_chanmask(self):
        """The masked channels of the configuration alone, as ``chanmask``."""
        with h5py.File(self.path, "r") as f:
            mask = f["config/chanmask"][...]
        return [[int(c) for c in np.flatnonzero(m)] for m in mask]

    @property
    def dacs(self):
        """Dac values (ndac, nmod) stored when the run was created, or None."""
        with h5py.File(self.path, "r") as f:
            return f["config/dacs"][...] if "config/dacs" in f else None

    @property
    def config(self):
        """The configuration as a dict; ``nph`` and ``vtrim`` are lists with
        one entry per module, None where the noise cut is taken from the data
        and where the vtrim is chosen from the vtrim scan."""
        with h5py.File(self.path, "r") as f:
            attrs = {k: v for k, v in f["config"].attrs.items() if k in DEFAULT_CONFIG}
            if "trimbit_step" not in attrs and "trimbit_scan" in f["config"].attrs:
                # a run file from before the key: it had the range of the scan (start, stop, step)
                attrs["trimbit_step"] = abs(int(f["config"].attrs["trimbit_scan"][2]))
            nmod = len(f["config/serials"])
        cfg = {}
        for key, value in attrs.items():
            if isinstance(value, np.ndarray):
                value = value.tolist()
            elif isinstance(value, np.generic):
                value = value.item()
            cfg[key] = value
        for key, kind in (("nph", float), ("vtrim", int)):
            values = np.atleast_1d(np.asarray(cfg.get(key, np.nan), dtype=float))
            if len(values) == 1:
                values = np.repeat(values, nmod)
            cfg[key] = [None if np.isnan(v) else kind(v) for v in values]
        for key in ("threshold_scan", "vtrim_scan"):
            cfg[key] = tuple(cfg[key])
        cfg.setdefault("fit_trimbits", DEFAULT_CONFIG["fit_trimbits"])  # a run file from before the key
        cfg["fit_trimbits"] = bool(cfg["fit_trimbits"])
        cfg["mask_failed_fits"] = bool(cfg.get("mask_failed_fits", DEFAULT_CONFIG["mask_failed_fits"]))
        # not stored: the exposure of the threshold scan, and its step
        for key in STEP_EXPTIME.values():
            cfg.setdefault(key, cfg["exptime"])
        cfg.setdefault("verify_step", abs(cfg["threshold_scan"][2]))
        for key in SETTINGS_DACS:  # not stored: left to the settings
            cfg.setdefault(key, None)
        return cfg

    def set_config(self, **changes):
        """Change configuration values. Results made with the old values are
        not touched; run the analysis of the affected steps again."""
        unknown = set(changes) - set(DEFAULT_CONFIG)
        if unknown:
            raise KeyError(f"unknown configuration key(s) {sorted(unknown)}")
        with h5py.File(self.path, "a") as f:
            nmod = len(f["config/serials"])
            for key, value in changes.items():
                if key in FOLLOWING and value is None:
                    f["config"].attrs.pop(key, None)
                    continue
                if key in SETTINGS_DACS:
                    if value is None:
                        f["config"].attrs.pop(key, None)
                        continue
                    if int(value) != value or not 0 <= value <= DAC_MAX:
                        raise ValueError(f"{key} must be a whole number from 0 to {DAC_MAX}, got {value}")
                    value = int(value)
                if key in FOLLOWING and not value > 0:
                    raise ValueError(f"{key} must be above 0, got {value}")
                if key in PER_MODULE:
                    if value is None or np.isscalar(value):
                        value = [value] * nmod
                    if len(value) != nmod:
                        raise ValueError(
                            f"{key} has {len(value)} entries for {nmod} modules; give one per"
                            f" module, a single number, or {PER_MODULE[key]}"
                        )
                    value = np.array([np.nan if v is None else float(v) for v in value])
                elif key == "trimbit_step":
                    if not 1 <= value <= MAX_TRIMBIT_STEP or int(value) != value:
                        raise ValueError(
                            f"trimbit_step must be a whole number from 1 to {MAX_TRIMBIT_STEP}, got {value}"
                        )
                    value = int(value)
                elif key in ("threshold_scan", "vtrim_scan"):
                    value = np.asarray(value)
                    if value.shape != (3,) or value[2] == 0:
                        raise ValueError(f"{key} must be (start, stop, step) with a step, got {value}")
                f["config"].attrs[key] = value

    def set_chanmask(self, chanmask):
        """Replace the masked channels of the configuration: a list of channel
        lists, one per module."""
        with h5py.File(self.path, "a") as f:
            mask = np.zeros(f["config/chanmask"].shape, dtype=bool)
            if len(chanmask) != len(mask):
                raise ValueError(f"chanmask has {len(chanmask)} entries for {len(mask)} modules")
            for imod, channels in enumerate(chanmask):
                mask[imod, np.asarray(list(channels), dtype=int)] = True
            f["config/chanmask"][...] = mask

    @property
    def source(self):
        """Text and path of the configuration file the run was last driven
        with, ('', '') if there was none."""
        with h5py.File(self.path, "r") as f:
            a = f["config"].attrs
            return str(a.get("source", "")), str(a.get("source_file", ""))

    def set_source(self, text, path=""):
        with h5py.File(self.path, "a") as f:
            f["config"].attrs["source"] = text
            f["config"].attrs["source_file"] = str(path)

    # ---------------------------------------------------------------- state
    def status(self, step):
        """'missing', 'acquired', 'done' or 'stale'."""
        self._check_step(step)
        with h5py.File(self.path, "r") as f:
            return str(f[step].attrs.get("status", "missing")) if step in f else "missing"

    def has_scan(self, step):
        with h5py.File(self.path, "r") as f:
            return step in f and "data" in f[step]

    def has(self, step, name):
        with h5py.File(self.path, "r") as f:
            return step in f and name in f[step]

    def require(self, step, *names):
        """Raise StepError unless ``step`` has up to date results (and the
        datasets ``names``)."""
        status = self.status(step)
        if status != "done":
            reason = {
                "missing": "has not been run",
                "acquired": "has a scan but no results",
                "stale": "has results from before an earlier step was run again",
            }[status]
            raise StepError(f"step '{step}' {reason}; run it first")
        for name in names:
            if not self.has(step, name):
                raise StepError(f"step '{step}' has no '{name}'")

    @staticmethod
    def _check_step(step):
        if step not in STEPS:
            raise KeyError(f"unknown step '{step}', the steps are {', '.join(STEPS)}")

    @staticmethod
    def _mark_later_stale(f, step):
        for later in STEPS[STEPS.index(step) + 1 :]:
            if later in f and f[later].attrs.get("status") == "done":
                f[later].attrs["status"] = "stale"

    # ---------------------------------------------------------------- scans
    def write_scan(self, step, values, data, valid=None, exptime=None, **used):
        """Store a recorded scan, replacing everything the step had before.
        ``exptime`` is the exposure time of the scan, by default that of the
        configuration for the step. ``used`` are the settings the scan was
        taken with, stored as ``<name>_used`` (give the names without the
        suffix)."""
        self._check_step(step)
        values = np.asarray(values)
        data = np.asarray(data)
        if data.ndim != 3 or data.shape[1] != len(values):
            raise ValueError(f"scan data {data.shape} must be (nmod, {len(values)} steps, nchan)")
        if valid is None:
            valid = np.ones(data.shape[:2], dtype=bool)
        if exptime is None:
            exptime = step_exptime(self.config, step)
        with h5py.File(self.path, "a") as f:
            if step in f:
                del f[step]
            g = f.create_group(step)
            g.create_dataset("values", data=values)
            g.create_dataset("data", data=data, compression="gzip", compression_opts=4, shuffle=True)
            g.create_dataset("valid", data=np.asarray(valid, dtype=bool))
            for name, value in used.items():
                g.create_dataset(f"{name}_used", data=np.asarray(value))
            g.attrs["status"] = "acquired"
            g.attrs["acquired"] = _now()
            g.attrs["exptime"] = float(exptime)
            self._mark_later_stale(f, step)

    def clear(self, step):
        """Remove the recorded scan and the results of ``step``; the results
        of the later steps go stale."""
        self._check_step(step)
        with h5py.File(self.path, "a") as f:
            if step in f:
                del f[step]
            self._mark_later_stale(f, step)

    def scan_exptime(self, step):
        """Exposure time the recorded scan of ``step`` was taken with; in a
        run file from before the scans had their own it is that of the run."""
        value = self.attrs(step).get("exptime")
        return float(self.config["exptime"] if value is None else value)

    def target_scale(self, step):
        """What the target counts and the S-curves of the threshold scan are
        multiplied with to compare them with the scan of ``step``: the ratio
        of the exposure times."""
        own, threshold = self.scan_exptime(step), self.scan_exptime("threshold")
        if own == threshold:
            return 1.0
        if threshold <= 0:
            raise StepError(
                f"the threshold scan has no exposure time to scale its counts to the {own:g} s of the {step} scan"
            )
        return own / threshold

    def read_scan(self, step):
        """(values, data, valid) of the recorded scan of ``step``."""
        self._check_step(step)
        with h5py.File(self.path, "r") as f:
            if step not in f or "data" not in f[step]:
                raise StepError(f"step '{step}' has no recorded scan; acquire it first")
            g = f[step]
            return g["values"][...], g["data"][...], g["valid"][...]

    # -------------------------------------------------------------- results
    def write_results(self, step, attrs=None, **datasets):
        """Store results of ``step`` (replacing datasets of the same name),
        mark the step done and the results of the later steps stale."""
        self._check_step(step)
        with h5py.File(self.path, "a") as f:
            g = f.require_group(step)
            for name, value in datasets.items():
                if name in SCAN_DATASETS or name.endswith("_used"):
                    raise ValueError(f"'{name}' belongs to the recorded scan, not to the results")
                if name in g:
                    del g[name]
                value = np.asarray(value)
                if value.dtype.kind in "US":
                    value = value.astype(h5py.string_dtype())
                g.create_dataset(name, data=value)
            for name, value in (attrs or {}).items():
                g.attrs[name] = value
            g.attrs["status"] = "done"
            g.attrs["analysed"] = _now()
            self._mark_later_stale(f, step)

    def read(self, step, name):
        """One dataset of a step group."""
        self._check_step(step)
        with h5py.File(self.path, "r") as f:
            if step not in f or name not in f[step]:
                raise StepError(f"step '{step}' has no '{name}'")
            ds = f[step][name]
            return ds.asstr()[...] if h5py.check_string_dtype(ds.dtype) else ds[...]

    def attrs(self, step):
        self._check_step(step)
        with h5py.File(self.path, "r") as f:
            return dict(f[step].attrs) if step in f else {}

    # -------------------------------------------------------------- summary
    def summary(self):
        """Text with the state of every step, one line each."""
        cfg = self.config
        lines = [
            f"{self.path}",
            f"  {cfg['name']} index {cfg['findex']}, {self.nmod} module(s), counter {cfg['counter']},"
            f" exposure {exposure_text(cfg)}",
        ]
        with h5py.File(self.path, "r") as f:
            for step in STEPS:
                if step not in f:
                    lines.append(f"  {step:10s} missing")
                    continue
                g = f[step]
                parts = [str(g.attrs.get("status", "?"))]
                if "data" in g:
                    lost = int((~g["valid"][...]).sum())
                    v = g["values"]
                    parts.append(
                        f"scan {v[0]:g}..{v[-1]:g} in {len(v)} steps ({g.attrs.get('acquired', '?')})"
                        + (f", {lost} lost frame(s)" if lost else "")
                    )
                for name in ("vth", "vtrim"):
                    if name in g:
                        parts.append(f"{name} {g[name][...].tolist()}")
                if step == "trimbits" and "trimbits" in g:
                    parts.append(f"median trimbit {np.median(g['trimbits'][...]):.0f}")
                if "fit" in g:
                    flex = g["fit"]["flex"]
                    good = flex > 0
                    if good.any():
                        parts.append(
                            f"threshold median {np.median(flex[good]):.1f} rms {flex[good].std():.1f}"
                            f" ({int(good.sum())} of {flex.size} channels)"
                        )
                lines.append(f"  {step:10s} " + "; ".join(parts))
        return "\n".join(lines)
