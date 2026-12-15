"""Configuration file of a trimming (TOML), read by ``mythencal trim``.

    energy = 8000            # eV, only used in the file name
    exptime = 0.1            # s, of the threshold scan and of the scans without a time of their own
    # exptime_vtrim = 0.02   # s, of the vtrim scan
    # exptime_trimbits = 0.05
    # exptime_verify = 0.1
    findex = 103
    fpath = "/mnt/ssd/mythen"
    highvoltage = 200
    vicin = 1500

    # vtrim_scan = [0, 2800, 20]     # start, stop, step
    # trimbit_step = 4               # the trimbit scan covers 0 to 63 in steps of this
    # verify_step = 10               # DAC; left out, the step of the threshold scan

    nsigma = 3               # target threshold: median + nsigma rms
    nsigma_vtrim = 3         # vtrim: median - nsigma_vtrim rms, of the channels that reach their target
    # vtrim = 1100           # a fixed vtrim in place of the one from the vtrim scan; one number, or one
                             # entry per module ("auto" for a module with the vtrim of the scan)
    # fit_trimbits = false   # trimbits: the first above target - sqrt(target), in place of a fit of the scan

    # Expected plateau counts for the noise cut of the S-curve fit. Left out,
    # the cut is taken from the data. One number, or one entry per module
    # ("auto" for a module with the automatic cut).
    # nph = [3000, 1200, "auto"]

    steps = ["threshold", "vtrim", "trimbits", "trimfile", "verify"]
    # analyze_only = true    # no detector: compute again from the recorded scans
    # force = true           # analyse scans although they were taken with other settings
    #                        # (the options -a and -f of mythencal trim do the same)
    # verbose = true         # print the details of the fits and the timing of the scans too

    # mask_failed_fits = true   # mask the channels whose S-curve fit fails in the threshold scan

    [chanmask]               # module number = channels left out, single or [first, last) ranges
    # 0 = [[512, 578], 700]

    [[gains]]                # one block per gain mode to trim
    gain = "defaultGain"
    settings = "standard"
    threshold_scan = [1400, 900, -5]      # start, stop, step
    # vrpreamp = 1100        # these two dacs are set by the settings; given here, the
    # vrshaper = 1280        # value is set in their place

The scans may have different exposure times: the target counts of the
threshold scan are scaled to the exposure of the scan they are compared
with. The threshold scan is the one that needs the counts, see the example
configuration.

Each gain mode has a run file of its own,
<fpath>/<settings>/<gain>/<settings>_<gain>_<energy>eV_<findex>.h5.
With "threshold" among the steps a new run is started; without it the steps
are run on the existing run file, so a step is repeated by commenting out
the ones before it.

This module needs no detector.
"""

import tomllib
from pathlib import Path

from .run import DAC_MAX, DEFAULT_CONFIG, MAX_TRIMBIT_STEP, NCHAN, SETTINGS_DACS, STEP_EXPTIME, STEPS

GAINS = ("defaultGain", "highestGain", "lowGain", "superHighGain", "lowestGain")
SETTINGS_NAME = {"standard": "STANDARD", "fast": "FAST", "highgain": "HIGHGAIN"}  # of slsdet.detectorSettings
SETTINGS = tuple(SETTINGS_NAME)

REQUIRED = ("energy", "exptime", "findex", "fpath", "steps", "gains")
DEFAULTS = dict(
    highvoltage=200,
    vicin=1500,
    nsigma=3,
    nsigma_vtrim=3,
    vtrim=None,
    fit_trimbits=True,
    nph=None,
    chanmask={},
    mask_failed_fits=False,
    analyze_only=False,
    force=False,
    write_raw=False,
    plot=True,
    verbose=False,
    exptime_vtrim=None,
    exptime_trimbits=None,
    exptime_verify=None,  # None: exptime
    vtrim_scan=DEFAULT_CONFIG["vtrim_scan"],
    trimbit_step=DEFAULT_CONFIG["trimbit_step"],
    verify_step=None,
)  # None: of the threshold scan
SCAN_LIMITS = {"vtrim_scan": (0, 2800)}  # lowest and highest value of a scan
# the step whose scan a key of the configuration belongs to
KEY_STEP = dict(
    {key: step for step, key in STEP_EXPTIME.items()}, vtrim_scan="vtrim", trimbit_step="trimbits", verify_step="verify"
)
GAIN_KEYS = ("gain", "settings", "threshold_scan")
GAIN_DACS = SETTINGS_DACS  # optional keys of a [[gains]] block: dacs set in place of those of the settings
OLD_SCAN_KEYS = ("minthr", "maxthr", "thrstep")  # the range of the threshold scan, before it was one key


OLD_SCAN = (
    "the range of the threshold scan is now one key of each [[gains]] block,"
    " threshold_scan = [start, stop, step], in place of minthr, maxthr and thrstep"
)


class ConfigError(ValueError):
    """The configuration file is wrong."""


def _number(cfg, key, kind=(int, float)):
    value = cfg[key]
    if isinstance(value, bool) or not isinstance(value, kind):
        raise ConfigError(f"{key} must be a number, got {value!r}")


def _scan_range(key, scan, limits=None):
    """Checked (start, stop, step) of a scan; with ``limits`` (low, high) the
    scan has to stay inside and end on its stop."""
    if (
        not isinstance(scan, (list, tuple))
        or len(scan) != 3
        or any(isinstance(v, bool) or not isinstance(v, int) for v in scan)
    ):
        raise ConfigError(f"{key} must be three whole numbers [start, stop, step], got {scan!r}")
    start, stop, step = scan
    if step == 0:
        raise ConfigError(f"the step of {key} must not be 0")
    if (stop - start) * step <= 0:
        raise ConfigError(f"a {key} from {start} to {stop} needs the other sign of step ({step})")
    if limits is not None:
        low, high = limits
        if not (low <= start <= high and low <= stop <= high):
            raise ConfigError(f"{key} must stay within {low} to {high}, got {start} to {stop}")
        if (stop - start) % step:
            last = start + ((stop - start) // step) * step
            raise ConfigError(f"{key}: steps of {step} from {start} do not end on {stop}; the stop could be {last}")
    return tuple(scan)


def check_config(raw, source="configuration"):
    """Validated copy of the dict read from the file, with the defaults filled in."""
    known = set(REQUIRED) | set(DEFAULTS)
    if set(raw) & set(OLD_SCAN_KEYS):
        raise ConfigError(f"{source}: {OLD_SCAN} (found {sorted(set(raw) & set(OLD_SCAN_KEYS))})")
    if "trimbit_scan" in raw:
        raise ConfigError(
            f"{source}: the trimbit scan always covers the trimbits from 0 to 63 now; give its step,"
            " trimbit_step, in place of trimbit_scan = [start, stop, step]"
        )
    # keys below the [chanmask] header belong to that table in TOML, not to the file
    strayed = sorted(set(raw["chanmask"]) & known) if isinstance(raw.get("chanmask"), dict) else []
    if strayed:
        raise ConfigError(
            f"{source}: [chanmask] holds the key(s) {strayed}, which are settings of the file and not"
            " module numbers: everything below the line [chanmask] belongs to that table. Put"
            " [chanmask] after the top-level keys, just before [[gains]]"
        )
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError(f"{source}: unknown key(s) {unknown}; the keys are {sorted(known)}")
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise ConfigError(f"{source}: missing key(s) {missing}")
    cfg = dict(DEFAULTS, **raw)

    for key in ("energy", "exptime", "nsigma", "nsigma_vtrim"):
        _number(cfg, key)
    for key in ("exptime", *STEP_EXPTIME.values()):
        if cfg[key] is None:
            cfg[key] = cfg["exptime"]
        _number(cfg, key)
        if cfg[key] <= 0:
            raise ConfigError(f"{key} must be above 0, got {cfg[key]!r}")
    for key, limits in SCAN_LIMITS.items():
        cfg[key] = _scan_range(key, cfg[key], limits)
    _number(cfg, "trimbit_step", int)
    if not 1 <= cfg["trimbit_step"] <= MAX_TRIMBIT_STEP:
        raise ConfigError(f"trimbit_step must be from 1 to {MAX_TRIMBIT_STEP}, got {cfg['trimbit_step']}")
    if cfg["verify_step"] is not None:
        _number(cfg, "verify_step", int)
        if cfg["verify_step"] <= 0:
            raise ConfigError(f"verify_step must be above 0, got {cfg['verify_step']!r}")
    for key in ("findex", "highvoltage", "vicin"):
        _number(cfg, key, int)
    for key in ("analyze_only", "force", "write_raw", "plot", "verbose", "fit_trimbits", "mask_failed_fits"):
        if not isinstance(cfg[key], bool):
            raise ConfigError(f"{key} must be true or false, got {cfg[key]!r}")
    if not isinstance(cfg["fpath"], str):
        raise ConfigError("fpath must be a string")

    steps = cfg["steps"]
    if not isinstance(steps, list) or not steps:
        raise ConfigError(f"steps must be a list with at least one of {list(STEPS)}")
    bad = [s for s in steps if s not in STEPS]
    if bad:
        raise ConfigError(f"unknown step(s) {bad}; the steps are {list(STEPS)}")
    cfg["steps"] = [s for s in STEPS if s in steps]  # in the order of the trimming

    nph = cfg["nph"]
    if isinstance(nph, list):
        cfg["nph"] = [None if v == "auto" else v for v in nph]
        nph = cfg["nph"]
    elif nph == "auto":
        cfg["nph"] = nph = None
    for v in nph if isinstance(nph, list) else [nph]:
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
            raise ConfigError(f'nph entries must be numbers or "auto", got {v!r}')

    vtrim = cfg["vtrim"]
    if isinstance(vtrim, list):
        cfg["vtrim"] = vtrim = [None if v == "auto" else v for v in vtrim]
    elif vtrim == "auto":
        cfg["vtrim"] = vtrim = None
    low, high = SCAN_LIMITS["vtrim_scan"]
    for v in vtrim if isinstance(vtrim, list) else [vtrim]:
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int):
            raise ConfigError(f'vtrim entries must be whole numbers or "auto", got {v!r}')
        if not low <= v <= high:
            raise ConfigError(f"vtrim must be within {low} to {high}, got {v}")

    mask = {}
    if not isinstance(cfg["chanmask"], dict):
        raise ConfigError("chanmask must be a table: module number = list of channels")
    for module, entries in cfg["chanmask"].items():
        try:
            imod = int(module)
        except ValueError:
            raise ConfigError(f"chanmask: '{module}' is not a module number") from None
        channels = set()
        for entry in entries if isinstance(entries, list) else [entries]:
            if isinstance(entry, int) and not isinstance(entry, bool):
                first, last = entry, entry + 1
            elif (
                isinstance(entry, list)
                and len(entry) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in entry)
            ):
                first, last = entry
            else:
                raise ConfigError(f"chanmask module {imod}: {entry!r} is neither a channel nor a [first, last) range")
            if not 0 <= first < last <= NCHAN:
                raise ConfigError(f"chanmask module {imod}: {entry!r} is outside 0..{NCHAN}")
            channels.update(range(first, last))
        mask[imod] = sorted(channels)
    cfg["chanmask"] = mask

    gains = cfg["gains"]
    if not isinstance(gains, list) or not gains:
        raise ConfigError("give at least one [[gains]] block")
    seen = set()
    for g in gains:
        if isinstance(g, dict) and set(g) & set(OLD_SCAN_KEYS):
            raise ConfigError(f"{source}: {OLD_SCAN} (found {sorted(set(g) & set(OLD_SCAN_KEYS))})")
        if not isinstance(g, dict) or sorted(set(g) - set(GAIN_DACS)) != sorted(GAIN_KEYS):
            raise ConfigError(
                f"a [[gains]] block has the keys {list(GAIN_KEYS)} and may have {list(GAIN_DACS)}, got {g!r}"
            )
        if g["gain"] not in GAINS:
            raise ConfigError(f"unknown gain '{g['gain']}'; the gains are {list(GAINS)}")
        if g["settings"] not in SETTINGS:
            raise ConfigError(f"unknown settings '{g['settings']}'; the settings are {list(SETTINGS)}")
        try:
            g["threshold_scan"] = _scan_range("threshold_scan", g["threshold_scan"])
        except ConfigError as e:
            raise ConfigError(f"{g['gain']}: {e}") from None
        for key in GAIN_DACS:
            v = g.get(key)
            if key in g and (isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= DAC_MAX):
                raise ConfigError(f"{g['gain']}: {key} must be a whole number from 0 to {DAC_MAX}, got {v!r}")
        if (g["gain"], g["settings"]) in seen:
            raise ConfigError(f"gain {g['gain']} with settings {g['settings']} is given twice")
        seen.add((g["gain"], g["settings"]))
    return cfg


def load_config(path):
    """Read and check a configuration file. The text of the file is kept in
    ``cfg["source"]`` and its path in ``cfg["source_file"]``."""
    path = Path(path).expanduser()
    text = path.read_text()
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None
    cfg = check_config(raw, str(path))
    cfg["source"] = text
    cfg["source_file"] = str(path.resolve())
    return cfg


def scan_settings(cfg, gain=None):
    """The exposure times, ranges and steps of the scans after the threshold
    scan, as the run file stores them. With ``gain`` the step of the verify
    scan is always a number, that of the threshold scan when it is left out."""
    out = {key: cfg[key] for key in KEY_STEP}
    if gain is not None and out["verify_step"] is None:
        out["verify_step"] = abs(gain["threshold_scan"][2])
    return out


def run_name(cfg, gain):
    """Base file name of the run of one gain mode."""
    return f"{gain['settings']}_{gain['gain']}_{cfg['energy']:g}eV"


def run_folder(cfg, gain):
    return Path(cfg["fpath"]).expanduser() / gain["settings"] / gain["gain"]


def run_path(cfg, gain):
    """Run file of one gain mode."""
    return run_folder(cfg, gain) / f"{run_name(cfg, gain)}_{cfg['findex']}.h5"


def chanmask_lists(cfg, nmod):
    """The channel mask as one list per module."""
    beyond = sorted(m for m in cfg["chanmask"] if not 0 <= m < nmod)
    if beyond:
        raise ConfigError(f"chanmask names module(s) {beyond} but there are {nmod} modules")
    return [list(cfg["chanmask"].get(imod, [])) for imod in range(nmod)]


def per_module_nph(cfg, nmod):
    nph = cfg["nph"]
    if isinstance(nph, list):
        if len(nph) != nmod:
            raise ConfigError(
                f"nph has {len(nph)} entries for {nmod} modules; give one per module,"
                " a single number, or leave it out for the automatic noise cut"
            )
        return list(nph)
    return [nph] * nmod


def per_module_vtrim(cfg, nmod):
    """The fixed vtrim of every module, None for a module whose vtrim is
    chosen from the vtrim scan."""
    vtrim = cfg["vtrim"]
    if isinstance(vtrim, list):
        if len(vtrim) != nmod:
            raise ConfigError(
                f"vtrim has {len(vtrim)} entries for {nmod} modules; give one per module,"
                " a single number, or leave it out for the vtrim of the scan"
            )
        return list(vtrim)
    return [vtrim] * nmod
