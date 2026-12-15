"""The trimming configuration file and ``mythencal trim`` driven by it, on
the simulated detector."""

import contextlib
import io
import re
from importlib.resources import files

import numpy as np
import pytest

from fakedetector import FakeMythen3, wrap
from mythencal import cli
from mythencal import fit_scurve as fsc
from mythencal.trimming import acquire, detector, trimfile
from mythencal.trimming import config as trimconfig
from mythencal.trimming.run import STEPS

NMOD = 2
BASE = """
energy = 8000
exptime = 0.1
findex = 5
fpath = "{fpath}"
plot = false
{extra}
steps = {steps}

[[gains]]
gain = "defaultGain"
settings = "standard"
threshold_scan = [1400, 900, -5]
"""
NAME = "standard_defaultGain_8000eV"


def write(tmp_path, steps=STEPS, extra="", tail=""):
    f = tmp_path / "trim.toml"
    f.write_text(BASE.format(fpath=tmp_path / "data", steps=list(steps), extra=extra) + tail)
    return f


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


@pytest.fixture
def det(monkeypatch):
    """mythencal trim talks to a simulated detector; no exposure time is waited for."""
    monkeypatch.setattr(acquire, "DAC_SETTLE", 0)
    monkeypatch.setattr(acquire, "wait", lambda seconds: None)
    made = []

    def make():
        d = FakeMythen3(nmod=NMOD)
        made.append(d)
        return d

    monkeypatch.setattr(detector, "Detector", lambda: wrap(make()))
    monkeypatch.setattr(acquire, "make_receivers", lambda det: det.d.receivers())
    fsc.sign = True
    return made


# ------------------------------------------------------------ the file
def test_load_config(tmp_path):
    cfg = trimconfig.load_config(
        write(
            tmp_path,
            steps=["verify", "vtrim"],
            extra='nph = [3000, "auto"]',
            tail="\n[chanmask]\n1 = [[10, 13], 700]\n",
        )
    )
    assert cfg["steps"] == ["vtrim", "verify"]  # in the order of the trimming
    assert cfg["nph"] == [3000, None] and cfg["nsigma"] == 3 and cfg["highvoltage"] == 200
    assert cfg["chanmask"] == {1: [10, 11, 12, 700]}
    assert trimconfig.chanmask_lists(cfg, 2) == [[], [10, 11, 12, 700]]
    assert cfg["analyze_only"] is False and cfg["plot"] is False
    gain = cfg["gains"][0]
    assert trimconfig.run_name(cfg, gain) == NAME
    assert trimconfig.run_path(cfg, gain) == tmp_path / "data" / "standard" / "defaultGain" / f"{NAME}_5.h5"
    assert "energy = 8000" in cfg["source"] and cfg["source_file"].endswith("trim.toml")
    with pytest.raises(trimconfig.ConfigError, match=r"module\(s\) \[1\] but there are 1 modules"):
        trimconfig.chanmask_lists(cfg, 1)
    with pytest.raises(trimconfig.ConfigError, match="2 entries for 3 modules"):
        trimconfig.per_module_nph(cfg, 3)


def test_the_example_configuration_is_valid():
    cfg = trimconfig.load_config(files("mythencal.trimming") / "example.toml")
    assert cfg["steps"] == list(STEPS) and cfg["nph"] is None and cfg["chanmask"] == {}
    assert [g["gain"] for g in cfg["gains"]] == ["defaultGain"] and cfg["gains"][0]["threshold_scan"] == (1400, 900, -5)
    assert (cfg["exptime"], cfg["findex"], cfg["nsigma"]) == (0.1, 103, 3)


@pytest.mark.parametrize(
    "change, message",
    [
        (("nsigma = 3", "nsgima = 3"), "unknown key"),
        (("findex = 5\n", ""), "missing key"),
        (("steps = ['threshold']", "steps = ['treshold']"), "unknown step"),
        (("steps = ['threshold']", "steps = []"), "at least one"),
        (('gain = "defaultGain"', 'gain = "mediumGain"'), "unknown gain"),
        (('settings = "standard"', 'settings = "std"'), "unknown settings"),
        (("900, -5]", "900, 5]"), "other sign of step"),
        (("900, -5]", "900, 0]"), "must not be 0"),
        (("[1400, 900, -5]", "[1400, 900]"), "three whole numbers"),
        (("energy = 8000", "energy = 8000\nmaxthr = 900"), "now one key of each"),
        (("nsigma = 3", 'nsigma = "three"'), "must be a number"),
        (("nsigma = 3", 'nph = ["many"]'), "nph entries"),
        (("plot = false", "plot = 1"), "true or false"),
        (("-5]", "-5]\nminthr = 1400"), "now one key of each"),
        (("-5]", "-5]\nspeed = 3"), "has the keys"),
        (("-5]", "-5]\nvrpreamp = 1100.5"), "defaultGain: vrpreamp must be a whole number from 0 to 4095"),
        (("-5]", "-5]\nvrshaper = 5000"), "vrshaper must be a whole number"),
        (("-5]", "-5]\n[chanmask]\n0 = [[5, 2000]]"), "outside"),
        (("-5]", "-5]\n[chanmask]\nfirst = [1]"), "not a module number"),
        (
            ("steps =", "[chanmask]\n0 = [1]\nsteps ="),
            r"\[chanmask\] holds the key\(s\) \['steps'\].*just before \[\[gains\]\]",
        ),
        (("energy = 8000", "energy = 8000 = 1"), "trim.toml"),
        (("nsigma = 3", "exptime_vtrim = 0"), "exptime_vtrim must be above 0"),
        (("nsigma = 3", 'exptime_verify = "short"'), "must be a number"),
        (("nsigma = 3", "exptime_threshold = 1"), "unknown key"),
        (("nsigma = 3", "trimbit_scan = [0, 62, 2]"), "give its step, trimbit_step, in place of trimbit_scan"),
        (("nsigma = 3", "trimbit_step = 0"), "trimbit_step must be from 1 to 8"),
        (("nsigma = 3", "trimbit_step = 16"), "trimbit_step must be from 1 to 8"),
        (("nsigma = 3", "trimbit_step = 2.5"), "trimbit_step must be a number"),
        (("nsigma = 3", "vtrim_scan = [800, 2400]"), "three whole numbers"),
        (("nsigma = 3", "vtrim_scan = [800, 3000, 40]"), "within 0 to 2800"),
        (("nsigma = 3", "verify_step = -5"), "verify_step must be above 0"),
        (("nsigma = 3", "vtrim = 3000"), "vtrim must be within 0 to 2800"),
        (("nsigma = 3", "vtrim = [1100.5]"), "vtrim entries must be whole numbers"),
        (("nsigma = 3", 'vtrim = [1100, "scan"]'), "vtrim entries must be whole numbers"),
    ],
)
def test_mistakes_are_reported(tmp_path, change, message):
    f = tmp_path / "trim.toml"
    text = BASE.format(fpath=tmp_path, steps=["threshold"], extra="nsigma = 3")
    assert change[0] in text
    f.write_text(text.replace(*change))
    with pytest.raises(trimconfig.ConfigError, match=message):
        trimconfig.load_config(f)


def test_every_key_is_in_the_documentation():
    """docs/configuration.md has a section for every key and names its default in the overview."""
    from pathlib import Path

    text = (Path(__file__).parent.parent / "docs" / "configuration.md").read_text()
    keys = [*trimconfig.REQUIRED, *trimconfig.DEFAULTS, *trimconfig.GAIN_KEYS, *trimconfig.GAIN_DACS]
    sections = re.findall(r"^#+ `\[*(\w+)\]*`$", text, flags=re.M)
    assert sorted(sections) == sorted(keys)
    for key in trimconfig.REQUIRED:
        if key != "gains":
            assert re.search(rf"^\| \[`{key}`\].*\| required \|", text, flags=re.M), key
    for key in ("highvoltage", "vicin", "nsigma", "nsigma_vtrim", "vtrim_scan", "trimbit_step"):
        default = trimconfig.DEFAULTS[key]
        shown = str(list(default)) if isinstance(default, tuple) else str(default)
        assert re.search(rf"^\| \[`{key}`\].*\| `{re.escape(shown)}` \|", text, flags=re.M), key
    for name in (*trimconfig.GAINS, *trimconfig.SETTINGS, *STEPS):
        assert f'`"{name}"`' in text, name


# ------------------------------------------------------------ mythencal trim
def test_all_steps_then_some_again(tmp_path, det):
    runs = quiet(cli.trim, str(write(tmp_path)))
    run = runs[0]
    folder = tmp_path / "data" / "standard" / "defaultGain"
    assert run.path == folder / f"{NAME}_5.h5"
    assert [run.status(s) for s in STEPS] == ["done"] * 5
    assert sorted(f.name for f in folder.iterdir()) == [f"{NAME}_5.h5", f"{NAME}_5.sn0100", f"{NAME}_5.sn0101"]
    cfg = run.config
    assert cfg["exptime"] == 0.1 and cfg["threshold_scan"] == (1400, 900, -5) and cfg["settings"] == "STANDARD"
    assert cfg["gaincaps"] == det[0].getGainCaps()[0] != 0
    assert "energy = 8000" in run.source[0] and run.source[1].endswith("trim.toml")
    d = det[0]
    assert d.counters == [0] and d.findex == 5 and d.fwrite == 0  # left as the script always left it
    before, after = run.read("threshold", "fit")["flex"], run.read("verify", "fit")["flex"]
    assert after[after > 0].std() < before[before > 0].std() / 2
    vth, vtrim = run.read("threshold", "vth"), run.read("vtrim", "vtrim")

    # the first two steps commented out: the others run again on the same run, on a new detector object
    threshold_data = run.read_scan("threshold")[1]
    runs = quiet(cli.trim, str(write(tmp_path, steps=STEPS[2:])))
    assert len(det) == 2 and runs[0].path == run.path
    assert [run.status(s) for s in STEPS] == ["done"] * 5
    np.testing.assert_array_equal(run.read_scan("threshold")[1], threshold_data)
    np.testing.assert_array_equal(run.read("threshold", "vth"), vth)
    np.testing.assert_array_equal(run.read("vtrim", "vtrim"), vtrim)
    np.testing.assert_array_equal(run.read("trimbits", "vth_used"), vth)
    np.testing.assert_array_equal(det[1]._trimbits[:, :, 0], run.read("trimbits", "trimbits"))
    assert det[1].exptime == 0.1 and det[1].getGainCaps()[0] == cfg["gaincaps"]


def test_step_alone_and_missing_step(tmp_path, det):
    with pytest.raises(SystemExit, match="'threshold' must be among the steps"):
        quiet(cli.trim, str(write(tmp_path, steps=["vtrim"])))
    quiet(cli.trim, str(write(tmp_path, steps=["threshold"])))
    with pytest.raises(SystemExit, match="'vtrim' has not been run"):
        quiet(cli.trim, str(write(tmp_path, steps=["trimbits"])))
    run = quiet(cli.trim, str(write(tmp_path, steps=["vtrim"])))[0]
    assert [run.status(s) for s in STEPS] == ["done", "done", "missing", "missing", "missing"]


def test_changed_settings_when_continuing(tmp_path, det, capsys):
    run = quiet(cli.trim, str(write(tmp_path)))[0]
    capsys.readouterr()
    # what the scans were recorded with cannot change under a run
    f = write(tmp_path, steps=["vtrim"])
    f.write_text(f.read_text().replace("exptime = 0.1", "exptime = 0.1\nvicin = 1400"))
    with pytest.raises(SystemExit, match="vicin is 1400 in the configuration, the run was taken with 1500"):
        cli.trim(str(f))
    f.write_text(f.read_text().replace("[1400, 900, -5]", "[1400, 950, -5]").replace("vicin = 1400", ""))
    with pytest.raises(SystemExit, match="threshold_scan is"):
        cli.trim(str(f))
    assert len(det) == 3 and all(d.counters == [0] for d in det)  # the detector is put back all the same
    capsys.readouterr()

    # the cuts of the analysis can: here without detector
    f = write(
        tmp_path, steps=["threshold"], extra="nsigma = 1\nanalyze_only = true", tail="\n[chanmask]\n0 = [[0, 4]]\n"
    )
    old = run.read("threshold", "vth")
    cli.trim(str(f))
    out = capsys.readouterr().out
    assert "NOTE nsigma changed from 3 to 1" in out and "NOTE chanmask changed" in out
    assert len(det) == 3  # no detector was made
    assert (run.read("threshold", "vth") < old).all()
    assert run.config["nsigma"] == 1 and run.chanmask == [[0, 1, 2, 3], []]
    assert (run.read("threshold", "fit")["flex"][0, :4] == 0).all()
    assert [run.status(s) for s in STEPS] == ["done", "stale", "stale", "stale", "stale"]

    # the scans that follow were taken at the old threshold
    f = write(tmp_path, steps=["vtrim"], extra="nsigma = 1\nanalyze_only = true", tail="\n[chanmask]\n0 = [[0, 4]]\n")
    with pytest.raises(SystemExit, match="acquire the scan again"):
        cli.trim(str(f))


def test_mask_failed_fits_from_the_configuration(tmp_path, det, capsys):
    assert trimconfig.load_config(write(tmp_path))["mask_failed_fits"] is False
    with pytest.raises(trimconfig.ConfigError, match="mask_failed_fits must be true or false"):
        trimconfig.load_config(write(tmp_path, extra="mask_failed_fits = 1"))

    cli.trim(str(write(tmp_path, steps=["threshold"], extra="mask_failed_fits = true")))
    run = acquire.TrimRun(tmp_path / "data" / "standard" / "defaultGain" / f"{NAME}_5.h5")
    out = capsys.readouterr().out
    assert run.config["mask_failed_fits"] is True and "mask_failed_fits:" in out
    failed = run.read("threshold", "failed")
    np.testing.assert_array_equal(failed, ~(run.read("threshold", "fit")["flex"] > 0))
    assert run.chanmask == [[int(c) for c in np.flatnonzero(m)] for m in failed]

    # switched off on the existing run: a note, and the threshold step drops the channels
    cli.trim(str(write(tmp_path, steps=["threshold"], extra="analyze_only = true")))
    assert "NOTE mask_failed_fits changed from True to False" in capsys.readouterr().out
    assert run.chanmask == [[], []] and run.config["mask_failed_fits"] is False


def test_analyze_only_and_force_from_the_command_line(tmp_path, det):
    """-a and -f switch on analyze_only and force of a file that has neither."""
    run = quiet(cli.trim, str(write(tmp_path)))[0]
    made = len(det)
    old = run.read("threshold", "vth")
    f = write(tmp_path, steps=["threshold"], extra="nsigma = 1")
    for flag in ("-a", "--analyze-only"):
        quiet(cli.main, ["trim", str(f), flag])
        assert len(det) == made  # no detector was made
        assert (run.read("threshold", "vth") < old).all() and run.status("vtrim") == "stale"

    # the vtrim scan was taken at the old threshold: only with force
    f = write(tmp_path, steps=["vtrim"], extra="nsigma = 1")
    with pytest.raises(SystemExit, match="acquire the scan again"):
        quiet(cli.main, ["trim", str(f), "-a"])
    for flags in (["-af"], ["-a", "-f"], ["--analyze-only", "--force"]):
        quiet(cli.main, ["trim", str(f), *flags])
        assert run.status("vtrim") == "done" and len(det) == made
    # a key that is on in the file stays on
    f = write(tmp_path, steps=["vtrim"], extra="nsigma = 1\nanalyze_only = true")
    with pytest.raises(SystemExit, match="acquire the scan again"):
        quiet(cli.main, ["trim", str(f)])
    quiet(cli.main, ["trim", str(f), "-f"])
    assert len(det) == made
    f = write(tmp_path, steps=["vtrim"], extra="nsigma = 1\nanalyze_only = true\nforce = true")
    quiet(cli.main, ["trim", str(f)])
    assert len(det) == made


def test_two_gain_modes(tmp_path, det):
    tail = '\n[[gains]]\ngain = "highestGain"\nsettings = "highgain"\nthreshold_scan = [1400, 900, -5]\n'
    runs = quiet(cli.trim, str(write(tmp_path, steps=["threshold"], tail=tail)))
    assert [r.path.parent.name for r in runs] == ["defaultGain", "highestGain"]
    assert runs[1].path.parent.parent.name == "highgain"
    assert runs[0].config["gaincaps"] != runs[1].config["gaincaps"]
    assert [r.config["settings"] for r in runs] == ["STANDARD", "HIGHGAIN"]
    assert runs[1].config["name"] == "highgain_highestGain_8000eV"


def test_dacs_of_the_settings_in_a_gains_block(tmp_path, det, capsys):
    """vrpreamp and vrshaper of a [[gains]] block are set after the settings, which set them too,
    in every step; a block without them has those of the settings."""
    tail = (
        'vrpreamp = 1234\n\n[[gains]]\ngain = "highestGain"\nsettings = "highgain"\nthreshold_scan = [1400, 900, -5]\n'
    )
    f = write(tmp_path, tail=tail)
    assert trimconfig.load_config(f)["gains"][0]["vrpreamp"] == 1234
    runs = cli.trim(str(f))
    assert "high voltage 200 V, vrpreamp 1234\n" in capsys.readouterr().out
    cfg = runs[0].config
    assert (cfg["vrpreamp"], cfg["vrshaper"]) == (1234, None)
    assert (runs[1].config["vrpreamp"], runs[1].config["vrshaper"]) == (None, None)
    for run, expected in zip(runs, [(1234, 1280), (1300, 1100)], strict=True):
        for dacs in (run.dacs, run.read("trimfile", "dacs")):  # at the start of the run, and in the trimbit files
            got = tuple(int(dacs[trimfile.dac_index(name), 0]) for name in ("vrpreamp", "vrshaper"))
            assert got == expected
    # the detector is left with the standard settings
    assert (det[0].dacs.vrpreamp[0], det[0].dacs.vrshaper[0]) == (1100, 1280)

    # a later step sets it again, and the value cannot change under the run
    quiet(cli.trim, str(write(tmp_path, steps=["verify"], tail=tail)))
    f = write(tmp_path, steps=["verify"], tail=tail.replace("1234", "1200"))
    with pytest.raises(SystemExit, match="vrpreamp is 1200 in the configuration, the run was taken with 1234"):
        cli.trim(str(f))
    f = write(tmp_path, steps=["verify"], tail=tail.replace("vrpreamp = 1234\n", "vrshaper = 1000\n"))
    with pytest.raises(
        SystemExit,
        match="vrpreamp is not given in the configuration, the run was taken with 1234;"
        " vrshaper is 1000 in the configuration, the run was taken with the value of the settings",
    ):
        cli.trim(str(f))


def test_wrong_arguments(tmp_path):
    with pytest.raises(SystemExit, match="Configuration: .*unknown key"):
        f = tmp_path / "bad.toml"
        f.write_text("speed = 1\n")
        cli.trim(str(f))
    with pytest.raises(SystemExit, match="Configuration"):
        cli.trim(str(tmp_path / "none.toml"))
    with pytest.raises(SystemExit):
        cli.main(["trim"])


def test_figures_of_the_steps_before_a_stop_are_shown(tmp_path, det, monkeypatch, capsys):
    import matplotlib.pyplot as plt

    quiet(cli.trim, str(write(tmp_path)))
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(len(plt.get_fignums())))
    # the threshold is analysed (and plotted) again with another cut, then the vtrim scan is refused
    f = write(tmp_path, steps=["threshold", "vtrim"], extra="nsigma = 1\nanalyze_only = true")
    f.write_text(f.read_text().replace("plot = false", "plot = true"))
    plt.close("all")
    with pytest.raises(SystemExit, match="acquire the scan again"):
        quiet(cli.trim, str(f))
    assert shown and shown[0] >= 1
    assert "Close the figures" in capsys.readouterr().err

    # Ctrl-C while waiting closes the figures and ends the same way
    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(plt, "show", interrupted)
    with pytest.raises(SystemExit, match="acquire the scan again"):
        quiet(cli.trim, str(f))
    assert not plt.get_fignums()


def test_step_1_prints_a_table_per_module(tmp_path, det, capsys):
    cli.trim(str(write(tmp_path, steps=["threshold"])))
    out = capsys.readouterr().out
    lines = out.splitlines()
    start = lines.index("Step 1 of 5, threshold: threshold scan with trimbits 0")
    assert lines[start + 1].startswith("  scan  vth1 1400 to 900 in 101 steps of 0.1 s, taken ")
    assert lines[start + 3].split() == [
        "module",
        "serial",
        "no",
        "fit",
        "masked",
        "median",
        "rms",
        "plateau",
        "target",
        "counts",
        "threshold",
    ]
    first, second = lines[start + 4].split(), lines[start + 5].split()
    assert [first[0], second[0]] == ["0", "1"] and len(first) == len(second) == 9
    for old in (
        "badchans",
        "MEAN",
        "Max",
        "done with fitting",
        "Automatic noise cut",
        "Could not fit",
        "MODULE",
        "starting trimming",
        "***",
        "overhead",
    ):
        assert old not in out, old

    # the details are there when asked for, and the header is printed once without a scan too
    cli.trim(str(write(tmp_path, steps=["threshold"], extra="analyze_only = true\nverbose = true")))
    out = capsys.readouterr().out
    assert out.count("Step 1 of 5") == 1 and out.count("Automatic noise cut") == 2 and "Could not fit" in out
    with pytest.raises(SystemExit, match="verbose must be true or false"):
        cli.trim(str(write(tmp_path, steps=["threshold"], extra="verbose = 1")))


def test_step_2_prints_a_table_per_module(tmp_path, det, capsys):
    run = quiet(cli.trim, str(write(tmp_path, steps=["threshold"])))[0]
    capsys.readouterr()
    cli.trim(str(write(tmp_path, steps=["vtrim"])))
    out = capsys.readouterr().out
    lines = out.splitlines()
    start = lines.index("Step 2 of 5, vtrim: vtrim scan with trimbits 63 at the target threshold")
    assert lines[start + 1].startswith("  scan  vtrim 0 to 2800 in 141 steps of 0.1 s, taken ")
    assert lines[start + 3].split() == [
        "module",
        "serial",
        "threshold",
        "masked",
        "never",
        "median",
        "rms",
        "below",
        "vtrim",
    ]
    vth, vtrim = run.read("threshold", "vth"), run.read("vtrim", "vtrim")
    for imod in (0, 1):
        row = lines[start + 4 + imod].split()
        assert len(row) == 9 and [int(row[0]), int(row[2]), int(row[8])] == [imod, vth[imod], vtrim[imod]]
    assert lines[start + 6] == ""
    for old in ("Median vtrim", "MODULE", "***"):
        assert old not in out, old


def test_step_3_prints_a_table_per_module(tmp_path, det, capsys):
    run = quiet(cli.trim, str(write(tmp_path, steps=["threshold", "vtrim"])))[0]
    capsys.readouterr()
    cli.trim(str(write(tmp_path, steps=["trimbits"])))
    out = capsys.readouterr().out
    lines = out.splitlines()
    start = lines.index("Step 3 of 5, trimbits: trimbit scan at the target threshold and vtrim")
    assert lines[start + 1].startswith("  scan  trimbits 0 to 63 in 64 steps of 0.1 s, taken ")
    assert lines[start + 3].split() == ["module", "serial", "vtrim", "masked", "median", "rms", "at", "0", "at", "63"]
    vtrim, trimbits = run.read("vtrim", "vtrim"), run.read("trimbits", "trimbits")
    for imod in (0, 1):
        row = lines[start + 4 + imod].split()
        assert [int(row[0]), int(row[2]), int(row[4])] == [imod, vtrim[imod], np.median(trimbits[imod])]
        assert [int(row[6]), int(row[7])] == [(trimbits[imod] == 0).sum(), (trimbits[imod] == 63).sum()]
    assert lines[start + 6] == ""
    for old in ("MEDIAN TRIMBIT", "MODULE", "***"):
        assert old not in out, old


def test_fit_trimbits_switches_the_fit_of_the_trimbit_scan(tmp_path, det, capsys):
    import matplotlib.pyplot as plt

    from mythencal.trimming import analysis

    run = quiet(cli.trim, str(write(tmp_path, steps=["threshold", "vtrim", "trimbits"])))[0]
    assert trimconfig.load_config(write(tmp_path))["fit_trimbits"] is True and run.config["fit_trimbits"] is True
    values, data, valid = run.read_scan("trimbits")
    counts, fit = run.read("threshold", "counts"), run.read("threshold", "fit")
    fitted = np.array([analysis.find_trimbits(data[i], counts[i], 0, 63, fit=fit[i]) for i in range(NMOD)])
    first = np.array([analysis.find_trimbits(data[i], counts[i], 0, 63) for i in range(NMOD)])
    assert (fitted != first).any()
    np.testing.assert_array_equal(run.read("trimbits", "trimbits"), fitted)
    # the fit of every channel is in the run file and in the viewer of the scan
    rec = run.read("trimbits", "fit")
    assert rec.dtype == analysis.TRIMBIT_FIT_DTYPE and rec.shape == fitted.shape
    done = rec["method"] == analysis.FIT_SCURVE
    assert done.mean() > 0.9 and (np.abs(rec["crossing"] - fitted)[done] <= 0.5).all()
    assert np.isnan(rec["crossing"][rec["method"] == 0]).all()
    viewer = analysis.plot_step(run, "trimbits")[0]
    ch = int(np.flatnonzero(done[1])[0]) + 1280  # a channel of module 1
    viewer.select(channel=ch)
    readout = viewer.readout
    assert readout["crossing"] == f"{rec[1, ch - 1280]['crossing']:.5g}" and readout["method"] == "1"
    assert "_channel" not in readout and "Chosen at counts" not in readout
    assert viewer.buttons["flex"].text.get_text() == "Fitted crossing"
    curve, trimbits = viewer._line_fit.get_data()  # the fit, over the trimbits it used
    assert trimbits[0] == rec[1, ch - 1280]["lo"] and abs(trimbits[-1] - rec[1, ch - 1280]["hi"]) < 0.3
    target = counts[1, ch - 1280]
    assert abs(np.interp(rec[1, ch - 1280]["crossing"], trimbits, curve) - target) < 0.01 * target
    plt.close("all")
    # switched off in the file: the rule without a fit, with a note that the setting changed
    capsys.readouterr()
    cli.trim(str(write(tmp_path, steps=["trimbits"], extra="fit_trimbits = false\nanalyze_only = true")))
    assert (
        "  NOTE fit_trimbits changed from True to False: it takes effect in the steps that are analysed again"
        in capsys.readouterr().out.splitlines()
    )
    assert run.config["fit_trimbits"] is False
    np.testing.assert_array_equal(run.read("trimbits", "trimbits"), first)
    assert (run.read("trimbits", "fit")["method"] == 0).all()
    viewer = analysis.plot_step(run, "trimbits")[0]
    assert viewer._fit is None and "Chosen at counts" in viewer.readout and "flex" not in viewer.buttons
    plt.close("all")
    with pytest.raises(SystemExit, match="fit_trimbits must be true or false"):
        cli.trim(str(write(tmp_path, steps=["trimbits"], extra="fit_trimbits = 1")))


def test_step_4_prints_the_files(tmp_path, det, capsys):
    run = quiet(cli.trim, str(write(tmp_path, steps=["threshold", "vtrim", "trimbits"])))[0]
    capsys.readouterr()
    cli.trim(str(write(tmp_path, steps=["trimfile"])))
    out = capsys.readouterr().out
    lines = out.splitlines()
    start = lines.index("Step 4 of 5, trimfile: write the trimbit files and load them")
    assert lines[start + 1] == f"  folder  {run.path.parent}" and lines[start + 2] == "  loaded into the detector"
    assert lines[start + 4].split() == ["module", "serial", "threshold", "vtrim", "written", "file"]
    vth, vtrim = run.read("threshold", "vth"), run.read("vtrim", "vtrim")
    for imod in (0, 1):
        assert lines[start + 5 + imod].split() == [
            str(imod),
            f"{100 + imod:04d}",
            str(vth[imod]),
            str(vtrim[imod]),
            "new",
            f"{run.path.stem}.sn{100 + imod:04d}",
        ]
    assert lines[start + 7] == ""
    for old in ("AFTER TRIMMING", "MODULE", "Wrote to", "***"):
        assert old not in out, old

    # without detector: the same files again
    cli.trim(str(write(tmp_path, steps=["trimfile"], extra="analyze_only = true")))
    lines = capsys.readouterr().out.splitlines()
    start = lines.index("Step 4 of 5, trimfile: write the trimbit files and load them")
    assert lines[start + 2] == "  not loaded: no detector" and lines.count(lines[start]) == 1
    assert [lines[start + 5 + imod].split()[4] for imod in (0, 1)] == ["unchanged", "unchanged"]


def test_step_5_prints_a_table_per_module(tmp_path, det, capsys):
    run = quiet(cli.trim, str(write(tmp_path, steps=["threshold", "vtrim", "trimbits", "trimfile"])))[0]
    capsys.readouterr()
    cli.trim(str(write(tmp_path, steps=["verify"])))
    out = capsys.readouterr().out
    lines = out.splitlines()
    start = lines.index("Step 5 of 5, verify: threshold scan with the trimbits loaded")
    assert lines[start + 1].startswith("  scan  vth1 1500 to 1000 in 101 steps of 0.1 s, taken ")
    assert lines[start + 3].split() == [
        "module",
        "serial",
        "no",
        "fit",
        "masked",
        "target",
        "median",
        "offset",
        "rms",
        "before",
        "rms",
        "after",
        "outliers",
    ]
    vth, before, after = run.read("threshold", "vth"), run.read("threshold", "fit"), run.read("verify", "fit")
    for imod in (0, 1):
        row = lines[start + 4 + imod].split()
        b, a = (f[imod]["flex"][f[imod]["flex"] > 0] for f in (before, after))
        assert row[:5] == [str(imod), f"{100 + imod:04d}", str((after[imod]["flex"] <= 0).sum()), "0", str(vth[imod])]
        assert row[5:9] == [
            f"{np.median(a):.1f}",
            f"{np.median(a) - vth[imod]:+.1f}",
            f"{np.std(b):.1f}",
            f"{np.std(a):.1f}",
        ]
    assert lines[start + 6] == ""
    for old in ("TRIMMED THRESHOLD", "THRESHOLD DISPERSION", "MODULE", "***", "badchans"):
        assert old not in out, old


def test_a_run_opens_and_closes_with_a_block(tmp_path, det, capsys):
    run = cli.trim(str(write(tmp_path, steps=["threshold", "vtrim"])))[0]
    lines = capsys.readouterr().out.splitlines()
    name = run.config["name"]
    assert lines[:5] == [
        f"Trimming {name}, index 5",
        f"  run file  {run.path} (new)",
        "  detector  2 modules, counter 0, exposure 0.1 s, high voltage 200 V",
        "  steps     threshold, vtrim",
        "",
    ]
    end = lines.index(f"Summary of {name}, index 5")
    assert lines[end + 2].split() == [
        "module",
        "serial",
        "threshold",
        "vtrim",
        "median",
        "trimbit",
        "rms",
        "before",
        "rms",
        "after",
    ]
    vth, vtrim, flex = run.read("threshold", "vth"), run.read("vtrim", "vtrim"), run.read("threshold", "fit")["flex"]
    for imod in (0, 1):
        assert lines[end + 3 + imod].split() == [
            str(imod),
            f"{100 + imod:04d}",
            str(vth[imod]),
            str(vtrim[imod]),
            "-",
            f"{np.std(flex[imod][flex[imod] > 0]):.1f}",
            "-",
        ]
    assert lines[end + 6] == (
        "  steps     threshold done, vtrim done, trimbits missing, trimfile missing, verify missing"
    )
    nwarn = sum(line.startswith("  WARNING") for line in lines)
    assert lines[end + 7] == (f"  warnings  {nwarn} in step 1 (threshold)" if nwarn else "  warnings  none")
    assert lines[-1] == lines[end + 7] and str(run.path) not in "\n".join(lines[5:])

    # continued, with the notes on what changed in the block; the warnings are counted anew
    f = write(tmp_path, steps=["vtrim"], extra="nsigma_vtrim = 2")
    cli.trim(str(f))
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == f"  run file  {run.path} (continued)" and lines[3] == "  steps     vtrim"
    assert lines[4] == "  NOTE nsigma_vtrim changed from 3 to 2: it takes effect in the steps that are analysed again"
    assert lines[5] == "" and lines[-1] == "  warnings  none"
    cli.trim(str(write(tmp_path, steps=["vtrim"], extra="nsigma_vtrim = 2\nanalyze_only = true")))
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == f"  run file  {run.path} (analysis only, no detector)" and lines[4] == ""


def test_fixed_vtrim(tmp_path, det, capsys):
    run = quiet(cli.trim, str(write(tmp_path)))[0]
    scanned = run.read("vtrim", "vtrim").tolist()
    assert run.config["vtrim"] == [None, None] and not run.read("vtrim", "fixed").any()
    given = scanned[0] - 100
    assert trimconfig.load_config(write(tmp_path, extra='vtrim = "auto"'))["vtrim"] is None

    # the vtrim is put in by its step: the later steps do not go on with another one
    with pytest.raises(
        SystemExit, match=f"module 0: {given} in the configuration, {scanned[0]} in the run.*Run the step vtrim again"
    ):
        cli.trim(str(write(tmp_path, steps=STEPS[2:], extra=f"vtrim = {given}")))
    with pytest.raises(trimconfig.ConfigError, match="vtrim has 3 entries for 2 modules"):
        cli.trim(str(write(tmp_path, steps=STEPS[1:], extra="vtrim = [1000, 1000, 1000]")))
    capsys.readouterr()

    # one module fixed: the scan is taken, the other module has the vtrim of the scan
    cli.trim(str(write(tmp_path, steps=STEPS[1:], extra=f'vtrim = [{given}, "auto"]')))
    out = capsys.readouterr().out
    assert "  vtrim  fixed in the configuration for module 0\n" in out and "  scan  vtrim 0 to 2800" in out
    assert run.config["vtrim"] == [given, None] and run.has_scan("vtrim")
    rescanned = run.read("vtrim", "vtrim").tolist()
    # the scan was taken again: the noise of its frames moves the vtrim of module 1 by a few DAC
    assert rescanned[0] == given and abs(rescanned[1] - scanned[1]) <= 5
    assert run.read("vtrim", "fixed").tolist() == [True, False]
    assert run.read("trimbits", "vtrim_used").tolist() == rescanned
    assert [run.status(s) for s in STEPS] == ["done"] * 5

    # every module fixed: no scan, and the one of before is gone
    cli.trim(str(write(tmp_path, steps=STEPS[1:], extra=f"vtrim = {given}")))
    out = capsys.readouterr().out
    lines = out.splitlines()
    start = lines.index("Step 2 of 5, vtrim: vtrim scan with trimbits 63 at the target threshold")
    assert lines[start + 1] == "  vtrim  fixed in the configuration for every module"
    assert [row.split()[4:] for row in lines[start + 4 : start + 6]] == [["-", "-", "-", "-", str(given)]] * 2
    assert "scan  vtrim 0 to" not in out
    assert not run.has_scan("vtrim") and not run.has("vtrim", "per_channel")
    assert run.read("vtrim", "vtrim").tolist() == [given, given] and run.read("vtrim", "fixed").all()
    assert run.read("trimbits", "vtrim_used").tolist() == [given, given]
    # the detector had it when the trimbit files were written
    assert run.read("trimfile", "dacs")[trimfile.dac_index("vtrim")].tolist() == [given, given]
    assert [run.status(s) for s in STEPS] == ["done"] * 5
    after = run.read("verify", "fit")["flex"]
    before = run.read("threshold", "fit")["flex"]
    assert after[after > 0].std() < before[before > 0].std() / 2

    # the same vtrim goes on without its step, and can be analysed without detector
    quiet(cli.trim, str(write(tmp_path, steps=STEPS[2:], extra=f"vtrim = {given}")))
    quiet(cli.trim, str(write(tmp_path, steps=["vtrim"], extra=f"vtrim = {given}\nanalyze_only = true")))
    assert run.read("vtrim", "vtrim").tolist() == [given, given]
    with pytest.raises(SystemExit, match="fixed in the configuration"):
        cli.main(["plot", str(run.path), "--vtrim"])
    # back to the scan: there is none to analyse
    with pytest.raises(SystemExit, match="no recorded scan"):
        cli.trim(str(write(tmp_path, steps=["vtrim"], extra="analyze_only = true")))


# ------------------------------------------------------------ mythencal plot
def test_plot_takes_the_configuration_file(tmp_path, det):
    f = write(tmp_path)
    run = quiet(cli.trim, str(f))[0]
    assert cli.plot_targets("some/run.h5", "fig.png") == [("some/run.h5", "fig.png")]
    assert cli.plot_targets(str(f), "fig.png") == [(run.path, "fig.png")]
    quiet(cli.main, ["plot", str(f), "--no-show", "--save", str(tmp_path / "fig.png")])
    assert (tmp_path / "fig.png").is_file() and (tmp_path / "fig_modules.png").is_file()
    with pytest.raises(SystemExit, match="no file"):
        cli.plot_targets(str(tmp_path / "missing.toml"))


# ------------------------------------------------- files that are not there
def test_missing_files_are_named_in_full(tmp_path, det, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match=f"no file {re.escape(str(tmp_path / 'nothing.toml'))}"):
        cli.trim("nothing.toml")
    with pytest.raises(SystemExit, match=f"cannot read {re.escape(str(tmp_path))}"):
        cli.trim(".")  # a folder
    with pytest.raises(
        SystemExit,
        match=f"no trimming run file {re.escape(str(tmp_path / 'sub' / 'run.h5'))}.*folder .* does not exist",
    ):
        cli.main(["plot", "sub/run.h5", "--no-show"])
    (tmp_path / "text.h5").write_text("not hdf5")
    with pytest.raises(SystemExit, match=f"cannot read {re.escape(str(tmp_path / 'text.h5'))}"):
        cli.main(["plot", "text.h5", "--no-show"])

    # the run file of a configuration: its full name and what is there instead
    quiet(cli.trim, str(write(tmp_path)))
    other = write(tmp_path, steps=["vtrim"]).read_text().replace("findex = 5", "findex = 6")
    assert "findex = 6" in other
    (tmp_path / "trim.toml").write_text(other)
    folder = tmp_path / "data" / "standard" / "defaultGain"
    expected = f"no trimming run file {re.escape(str(folder / f'{NAME}_6.h5'))}.*it has {NAME}_5.h5"
    with pytest.raises(SystemExit, match=expected):
        quiet(cli.trim, "trim.toml")
    with pytest.raises(SystemExit, match=expected):
        cli.main(["plot", "trim.toml", "--no-show"])

    (tmp_path / "trim.toml").write_text(other.replace("findex = 6", "findex = 5"))
    with pytest.raises(SystemExit, match=f"cannot write the figure {re.escape(str(tmp_path / 'nowhere' / 'fig.png'))}"):
        quiet(cli.main, ["plot", "trim.toml", "--no-show", "--save", "nowhere/fig.png"])


# ------------------------------------------------------------ scans of their own
SCANS = """exptime_vtrim = 0.02
exptime_trimbits = 0.05
exptime_verify = 0.04
vtrim_scan = [400, 2800, 40]
trimbit_step = 2
verify_step = 10"""


def test_scan_settings_of_the_configuration(tmp_path):
    cfg = trimconfig.load_config(write(tmp_path))
    assert [cfg[k] for k in ("exptime_vtrim", "exptime_trimbits", "exptime_verify")] == [0.1, 0.1, 0.1]
    assert cfg["vtrim_scan"] == (0, 2800, 20) and cfg["trimbit_step"] == 1 and cfg["verify_step"] is None
    assert trimconfig.scan_settings(cfg, cfg["gains"][0])["verify_step"] == 5
    cfg = trimconfig.load_config(write(tmp_path, extra=SCANS))
    assert trimconfig.scan_settings(cfg, cfg["gains"][0]) == dict(
        exptime_vtrim=0.02,
        exptime_trimbits=0.05,
        exptime_verify=0.04,
        vtrim_scan=(400, 2800, 40),
        trimbit_step=2,
        verify_step=10,
    )


def test_scans_with_their_own_exposure_and_steps(tmp_path, det, monkeypatch, capsys):
    """The counts of the simulated detector follow the exposure time: the
    trimming is the same with shorter, coarser scans after the threshold scan."""
    monkeypatch.setattr(FakeMythen3, "reference_exptime", 0.1)
    (tmp_path / "plain").mkdir()
    plain = quiet(cli.trim, str(write(tmp_path / "plain")))[0]
    capsys.readouterr()
    run = cli.trim(str(write(tmp_path, extra=SCANS)))[0]
    out = capsys.readouterr().out
    assert "exposure 0.1 s (vtrim 0.02 s, trimbits 0.05 s, verify 0.04 s), high voltage" in out
    assert "  scan  vtrim 400 to 2800 in 61 steps of 0.02 s, taken " in out
    assert "  scan  trimbits 0 to 62 in 32 steps of 0.05 s, taken " in out
    assert "  scan  vth1 1500 to 1000 in 51 steps of 0.04 s, taken " in out
    assert [line for line in out.splitlines() if "WARNING" in line and "target counts" not in line] == []

    # the detector was exposed as configured, scan by scan
    assert det[1].exposures == [0.1] * 101 + [0.02] * 61 + [0.05] * 32 + [0.04] * 51
    assert [run.scan_exptime(s) for s in ("threshold", "vtrim", "trimbits", "verify")] == [0.1, 0.02, 0.05, 0.04]
    assert run.target_scale("vtrim") == pytest.approx(0.2) and run.target_scale("trimbits") == pytest.approx(0.5)
    cfg = run.config
    assert cfg["vtrim_scan"] == (400, 2800, 40) and cfg["trimbit_step"] == 2 and cfg["verify_step"] == 10
    # the counts of the scans are those of their exposure: the plateau of the trimbit scan is half that of step 1
    plateau = np.median(run.read("threshold", "fit")["ampl"])
    assert 0.4 * plateau < np.median(run.read_scan("trimbits")[1][:, -1]) < 0.65 * plateau

    # the same detector (same seed) is trimmed the same way
    assert abs(int(run.read("vtrim", "vtrim")[0]) - int(plain.read("vtrim", "vtrim")[0])) <= 40
    same_vtrim = run.read("vtrim", "vtrim") == plain.read("vtrim", "vtrim")
    diff = (run.read("trimbits", "trimbits") - plain.read("trimbits", "trimbits"))[same_vtrim]
    if diff.size:
        assert np.median(np.abs(diff)) <= 1
    before, after = run.read("threshold", "fit")["flex"], run.read("verify", "fit")["flex"]
    for imod in range(NMOD):
        good = after[imod] > 0
        assert good.sum() > 1200
        assert after[imod][good].std() < 0.25 * before[imod][before[imod] > 0].std()
        assert abs(np.median(after[imod][good]) - run.read("threshold", "vth")[imod]) < 3


def test_scan_settings_change_with_their_step(tmp_path, det, monkeypatch, capsys):
    monkeypatch.setattr(FakeMythen3, "reference_exptime", 0.1)
    run = quiet(cli.trim, str(write(tmp_path)))[0]
    assert run.config["exptime_trimbits"] == 0.1 and run.config["verify_step"] == 5
    # a scan that is not taken again keeps its settings
    extra = "exptime_trimbits = 0.03\ntrimbit_step = 4"
    with pytest.raises(
        SystemExit,
        match=r"exptime_trimbits is 0.03 in the configuration, the trimbits scan was"
        r" taken with 0.1; trimbit_step is 4.*Run the step trimbits again",
    ):
        cli.trim(str(write(tmp_path, steps=["verify"], extra=extra)))
    with pytest.raises(SystemExit, match="Run the step trimbits again"):
        cli.trim(str(write(tmp_path, steps=["trimbits"], extra=extra + "\nanalyze_only = true")))
    assert run.config["exptime_trimbits"] == 0.1
    # with its step they change, and the threshold scan is kept
    threshold = run.read_scan("threshold")[1]
    quiet(cli.trim, str(write(tmp_path, steps=["trimbits", "trimfile", "verify"], extra=extra)))
    np.testing.assert_array_equal(run.read_scan("threshold")[1], threshold)
    assert run.config["exptime_trimbits"] == 0.03 and run.config["trimbit_step"] == 4
    assert run.scan_exptime("trimbits") == 0.03 and run.read_scan("trimbits")[0].tolist() == list(range(1, 62, 4))
    # every trimbit can be chosen all the same, also those between the scan points and beyond the last
    chosen = np.unique(run.read("trimbits", "trimbits"))
    assert (chosen % 4 != 1).any()
    assert [run.status(s) for s in STEPS] == ["done"] * 5
    after = run.read("verify", "fit")["flex"][0]
    assert after[after > 0].std() < 5
