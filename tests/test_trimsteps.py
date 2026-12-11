"""The trimming steps on a simulated detector (fakedetector.py): the whole
trimming, single steps run again, and the analysis without detector."""
import contextlib
import io
import shutil
import warnings

import numpy as np
import pytest

from fakedetector import FakeMythen3, wrap
from mythencal import cli, fit_scurve as fsc
from mythencal.trimming import acquire, analysis, plot, report, trimfile
from mythencal.trimming.run import TrimRun, StepError, STEPS

NMOD = 2


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def detector(folder, **kwargs):
    d = FakeMythen3(nmod=NMOD, **kwargs)
    d.fpath = str(folder)
    d.findex = 7
    d.setGainCaps(2176)
    return d, d.receivers()


@pytest.fixture(autouse=True)
def fast_scans(monkeypatch):
    monkeypatch.setattr(acquire, "DAC_SETTLE", 0)
    fsc.sign = True


@pytest.fixture(scope="module")
def trimmed(tmp_path_factory):
    """A complete trimming of the simulated detector: folder, detector, results."""
    folder = tmp_path_factory.mktemp("trim")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(acquire, "DAC_SETTLE", 0)
        d, rx = detector(folder)
        run = quiet(acquire.new_run, wrap(d), "fake", 1400, 900, -5, None, 3, [[] for _ in range(NMOD)])
        quiet(acquire.run_steps, wrap(d), rx, run, plot=False)
    # the target thresholds (3 counters, nmod), vtrim (nmod) and the trimbits (3*1280, nmod)
    result = (np.repeat(run.read("threshold", "vth")[None, :], 3, axis=0), run.read("vtrim", "vtrim"),
              np.repeat(run.read("trimbits", "trimbits"), 3, axis=1).T)
    return folder, d, result


def copy_of(trimmed, tmp_path):
    """The run file and trimbit files of the trimming in a folder of the test's own."""
    folder = trimmed[0]
    for f in folder.iterdir():
        shutil.copy(f, tmp_path / f.name)
    return TrimRun(tmp_path / "fake_7.h5")


def test_trim_runs_all_steps_and_trims(trimmed):
    folder, d, (vth, vtrim, trimbits) = trimmed
    run = TrimRun(folder / "fake_7.h5")
    assert [run.status(s) for s in STEPS] == ["done"] * 5
    assert vth.shape == (3, NMOD) and vtrim.shape == (NMOD,) and trimbits.shape == (3 * 1280, NMOD)
    assert (vth[0] == vth[1]).all() and (trimbits[0::3] == trimbits[1::3]).all()
    np.testing.assert_array_equal(vth[0], run.read("threshold", "vth"))

    before = run.read("threshold", "fit")["flex"]
    after = run.read("verify", "fit")["flex"]
    assert (before > 0).mean() > 0.99 and (after > 0).mean() > 0.99
    for imod in range(NMOD):
        b, a = before[imod][before[imod] > 0], after[imod][after[imod] > 0]
        assert 15 < b.std() < 25                         # the simulated spread
        assert a.std() < b.std() / 4                     # trimmed
        assert abs(np.median(a) - vth[0, imod]) < 5      # onto the target threshold
        assert abs(np.median(b) - np.median(d.flex[imod])) < 2

    # scans are in the run file, the receiver wrote nothing
    assert d.fwrite == 0
    assert sorted(f.name for f in folder.iterdir()) == ["fake_7.h5", "fake_7.sn0100", "fake_7.sn0101"]
    values, data, valid = run.read_scan("vtrim")
    assert data.shape == (NMOD, 141, 1280) and valid.all() and values[0] == 0 and values[-1] == 2800
    np.testing.assert_array_equal(run.read("vtrim", "vth_used"), vth[0])
    np.testing.assert_array_equal(run.read("verify", "trimbits_used"), run.read("trimbits", "trimbits"))

    # the detector is left trimmed: the three thresholds on target, the trimbits loaded
    for imod in range(NMOD):
        assert d.dacs.vth1[imod] == d.dacs.vth2[imod] == d.dacs.vth3[imod] == vth[0, imod]
        assert d.dacs.vtrim[imod] == vtrim[imod]
    np.testing.assert_array_equal(d._trimbits[:, :, 2], run.read("trimbits", "trimbits"))
    assert d.counters == [0, 1, 2]

    # the trimbit file holds the gain, the dacs of the detector and three times the trimbits
    gain, dacs, tb = trimfile.read_trimbits(folder / "fake_7.sn0101")
    assert gain == 2176
    assert dacs[trimfile.dac_index("vth2")] == vth[0, 1]
    assert dacs[trimfile.dac_index("vtrim")] == vtrim[1]
    np.testing.assert_array_equal(tb, trimbits[:, 1])


def test_config_is_recorded_from_the_detector(trimmed):
    run = TrimRun(trimmed[0] / "fake_7.h5")
    cfg = run.config
    assert cfg["name"] == "fake" and cfg["findex"] == 7 and cfg["gaincaps"] == 2176
    assert cfg["settings"] == "STANDARD" and cfg["highvoltage"] == 200 and cfg["vicin"] == 1000
    assert cfg["threshold_scan"] == (1400, 900, -5) and cfg["nsigma"] == 3 and cfg["nph"] == [None, None]
    assert cfg["write_raw"] is False
    assert run.dacs.shape == (16, NMOD) and list(run.serials) == [100, 101]


def test_analysis_from_the_file_reproduces_the_results(trimmed, tmp_path):
    run = copy_of(trimmed, tmp_path)
    ref = {(s, n): run.read(s, n) for s, n in (("threshold", "vth"), ("threshold", "counts"), ("threshold", "fit"),
                                                 ("vtrim", "vtrim"), ("trimbits", "trimbits"), ("verify", "fit"))}
    quiet(analysis.analyze, run)
    for (step, name), value in ref.items():
        np.testing.assert_array_equal(run.read(step, name), value)
    # the trimbit files did not change, so they are written again without complaint
    quiet(analysis.analyze_step, run, "trimfile")
    assert run.status("trimfile") == "done"


def test_failed_fits_are_masked_on_request(trimmed, tmp_path, capsys):
    import h5py
    run = copy_of(trimmed, tmp_path)
    dead = [5, 6, 7, 300]
    with h5py.File(run.path, "a") as f:
        data = f["threshold/data"][...]
        data[1][:, dead] = 0                                  # channels without counts: no S-curve to fit
        f["threshold/data"][...] = data
    run.set_chanmask([[0, 1], [300]])

    analysis.analyze_step(run, "threshold")                   # without the key they only count as not fitted
    assert "mask_failed_fits" not in capsys.readouterr().out
    assert not run.read("threshold", "failed").any() and run.chanmask == [[0, 1], [300]]
    assert (run.read("threshold", "fit")["flex"][1, dead] == 0).all()

    run.set_config(mask_failed_fits=True)
    analysis.analyze_step(run, "threshold")
    out = capsys.readouterr().out
    nofit = [[int(c) for c in np.flatnonzero(~(m > 0))] for m in run.read("threshold", "fit")["flex"]]
    assert set(dead) <= set(nofit[1])
    # the channels without a fit are masked, the mask of the configuration is as it was
    assert run.chanmask == nofit and run.config_chanmask == [[0, 1], [300]]
    added = [sorted(set(n) - set(c)) for n, c in zip(nofit, run.config_chanmask)]
    assert f"{sum(map(len, added))} channels whose fit failed were added to the mask" in out
    assert f"  1 = {report.chanmask_entry(added[1])}\n" in out
    table = [line.split() for line in out.splitlines() if line.split()[:1] in (["0"], ["1"]) and "=" not in line]
    assert [int(row[2]) for row in table] == [len(a) for a in added]       # the table still says they have no fit

    analysis.analyze_step(run, "threshold")                   # again: the same channels, they are fitted anew
    assert run.chanmask == nofit
    run.set_config(mask_failed_fits=False)
    analysis.analyze_step(run, "threshold")
    assert run.chanmask == [[0, 1], [300]]


def test_changed_cut_makes_later_scans_unusable(trimmed, tmp_path):
    run = copy_of(trimmed, tmp_path)
    old = run.read("threshold", "vth")
    run.set_config(nsigma=1)
    quiet(analysis.analyze_step, run, "threshold")
    assert (run.read("threshold", "vth") < old).all()
    assert [run.status(s) for s in STEPS] == ["done", "stale", "stale", "stale", "stale"]
    with pytest.raises(StepError, match="vtrim scan was taken with vth"):
        quiet(analysis.analyze_step, run, "vtrim")
    with pytest.raises(StepError, match="'vtrim' has results from before"):
        quiet(analysis.analyze_step, run, "trimbits")
    quiet(analysis.analyze_step, run, "vtrim", force=True)      # at one's own risk
    assert run.status("vtrim") == "done"


def test_steps_run_again_on_a_fresh_detector(trimmed, tmp_path):
    """A new process: nothing on the detector is as the trimming left it."""
    run = copy_of(trimmed, tmp_path)
    tb_first = run.read("trimbits", "trimbits")
    d, rx = detector(tmp_path, seed=0)              # the same detector, switched on again
    d.highvoltage, d.exptime = 0, 5.0
    quiet(acquire.run_steps, wrap(d), rx, run, ["trimbits"], plot=False)
    assert d.highvoltage == 200 and d.exptime == 0.0 and d.getGainCaps()[0] == 2176
    assert [run.status(s) for s in STEPS] == ["done", "done", "done", "stale", "stale"]
    tb = run.read("trimbits", "trimbits")
    assert np.abs(tb - tb_first).max() <= 6 and (tb == tb_first).mean() > 0.3   # same up to counting noise

    with pytest.raises(StepError, match="'trimfile' has results from before"):
        quiet(acquire.run_steps, wrap(d), rx, run, ["verify"], plot=False)
    quiet(acquire.run_steps, wrap(d), rx, run, ["trimfile", "verify"], plot=False)
    assert [run.status(s) for s in STEPS] == ["done"] * 5
    after = run.read("verify", "fit")["flex"]
    before = run.read("threshold", "fit")["flex"]
    assert after[after > 0].std() < before[before > 0].std() / 2
    np.testing.assert_array_equal(d._trimbits[:, :, 0], tb)

    # the verification alone, again on a detector that knows nothing
    d2, rx2 = detector(tmp_path, seed=0)
    quiet(acquire.run_steps, wrap(d2), rx2, run, ["verify"], plot=False)
    np.testing.assert_array_equal(d2._trimbits[:, :, 1], tb)
    again = run.read("verify", "fit")["flex"]
    assert abs(np.median(again[again > 0]) - np.median(after[after > 0])) < 2


def test_running_vtrim_again_invalidates_what_follows(trimmed, tmp_path):
    run = copy_of(trimmed, tmp_path)
    d, rx = detector(tmp_path, seed=0)
    quiet(acquire.run_steps, wrap(d), rx, run, ["vtrim"], plot=False)
    assert [run.status(s) for s in STEPS] == ["done", "done", "stale", "stale", "stale"]
    quiet(acquire.run_steps, wrap(d), rx, run, STEPS[2:], plot=False)
    assert [run.status(s) for s in STEPS] == ["done"] * 5


def test_steps_need_their_inputs(tmp_path):
    d, rx = detector(tmp_path)
    run = quiet(acquire.new_run, wrap(d), "fake", 1400, 900, -5, None, 3, [[], []])
    for step in ("vtrim", "trimbits", "trimfile", "verify"):
        with pytest.raises(StepError, match="'threshold' has not been run"):
            quiet(acquire.run_step, wrap(d), rx, run, step, plot=False)
    with pytest.raises(StepError, match="no recorded scan"):
        quiet(analysis.analyze_step, run, "threshold")
    with pytest.raises(ValueError, match="1 entries for 2 modules"):
        acquire.new_run(wrap(d), "fake", 1400, 900, -5, [1000], 3, [[], []])


def test_lost_frame_is_marked(tmp_path, capsys):
    d, rx = detector(tmp_path, lose=[(1, 40)])
    run = quiet(acquire.new_run, wrap(d), "fake", 1400, 900, -5, None, 3, [[], []])
    acquire.run_step(wrap(d), rx, run, "threshold", plot=False)
    out = capsys.readouterr().out
    assert "lost frame" in out and "module 1 step 40" in out
    values, data, valid = run.read_scan("threshold")
    assert not valid[1, 40] and valid.sum() == valid.size - 1 and (data[1, 40] == 0).all()
    assert "1 lost frame(s)" in run.summary()


class _SlowReceiver:
    """A receiver whose call number ``at`` times out. The frame it was to
    return comes with the next call (``late``) or never."""

    def __init__(self, rx, at, late):
        self.rx, self.at, self.late, self.calls = rx, at, late, 0

    def receive_one_frame(self, verbose=0):
        self.calls += 1
        if self.calls == self.at + 1:
            if not self.late:
                self.rx.receive_one_frame()
            return None, None
        return self.rx.receive_one_frame()


def test_frame_after_the_timeout_is_stored(tmp_path, capsys):
    d, rx = detector(tmp_path)
    rx[1] = _SlowReceiver(rx[1], 40, late=True)
    run = quiet(acquire.new_run, wrap(d), "fake", 1400, 900, -5, None, 3, [[], []])
    acquire.run_step(wrap(d), rx, run, "threshold", plot=False)
    out = capsys.readouterr().out
    assert "step 40 module 1: no frame within the timeout" in out and "lost and are zero" not in out
    values, data, valid = run.read_scan("threshold")
    assert valid.all() and (data[1, 40] > 0).any() and (data[1, -1] > 0).any()
    assert d._queue == [[], []]                       # the end-of-acquisition messages were taken too


def test_frame_that_never_comes_is_marked(tmp_path, capsys):
    d, rx = detector(tmp_path)
    rx[1] = _SlowReceiver(rx[1], 40, late=False)
    run = quiet(acquire.new_run, wrap(d), "fake", 1400, 900, -5, None, 3, [[], []])
    acquire.run_step(wrap(d), rx, run, "threshold", plot=False)
    out = capsys.readouterr().out
    assert "no frame within the timeout" in out and "module 1 step 40" in out
    values, data, valid = run.read_scan("threshold")
    assert not valid[1, 40] and valid.sum() == valid.size - 1 and (data[1, 40] == 0).all()
    assert d._queue == [[], []]


def test_trimbit_files_without_detector(trimmed, tmp_path):
    run = copy_of(trimmed, tmp_path)
    online = [(tmp_path / f"fake_7.sn{sn:04d}").read_bytes() for sn in (100, 101)]
    other = tmp_path / "offline"
    other.mkdir()
    written = []
    base = quiet(analysis.write_trim_files, run, folder=other, written=written)
    assert base == f"{other}/fake_7" and written == ["new", "new"]
    quiet(analysis.write_trim_files, run, folder=other, written=written)
    assert written == ["unchanged", "unchanged"]
    assert [(other / f"fake_7.sn{sn:04d}").read_bytes() for sn in (100, 101)] == online

    # other trimbits: an existing file is not replaced without being asked to
    tb = run.read("trimbits", "trimbits")
    run.write_results("trimbits", trimbits=np.clip(tb + 1, 0, 63))
    with pytest.raises(StepError, match="exists with other contents"):
        quiet(analysis.write_trim_files, run)
    assert (tmp_path / "fake_7.sn0100").read_bytes() == online[0]
    quiet(analysis.write_trim_files, run, force=True, written=written)
    assert (tmp_path / "fake_7.sn0100").read_bytes() != online[0] and written == ["replaced", "replaced"]


def test_raw_files_on_request(tmp_path):
    d, rx = detector(tmp_path)
    run = quiet(acquire.new_run, wrap(d), "fake", 1400, 900, -5, None, 3, [[], []], write_raw=True)
    quiet(acquire.run_step, wrap(d), rx, run, "threshold", plot=False)
    assert d.fwrite == 1 and d.fname == "fake_TB0_c0" and d.findex == 7


def test_trimbit_histograms_leave_out_the_masked_channels(trimmed, tmp_path):
    import h5py
    import matplotlib.pyplot as plt
    run = copy_of(trimmed, tmp_path)
    run.set_chanmask([list(range(100)), []])                  # of the configuration
    failed = np.zeros((NMOD, 1280), dtype=bool)
    failed[1, [7, 8]] = True                                  # of mask_failed_fits
    with h5py.File(run.path, "a") as f:
        f["threshold/failed"][...] = failed
    assert [len(c) for c in run.chanmask] == [100, 2]

    def heights(ax):
        """Channels in the histogram of each module."""
        return [int(round(p.get_data().values.sum())) for p in ax.patches if hasattr(p, "get_data")]

    # the figure of the trimbits step
    plt.close("all")
    with warnings.catch_warnings():
        # Agg warns that it cannot show the figure, except on Linux without a display
        warnings.simplefilter("ignore", UserWarning)
        quiet(analysis.plot_step, run, "trimbits")
    ax = plt.figure(plt.get_fignums()[-1]).axes[0]
    assert heights(ax)[:NMOD] == [1280 - 100, 1280 - 2]
    assert ax.get_xlim() == (-0.5, 63.5) and ax.xaxis.get_gridlines()[0].get_visible()
    edges = ax.patches[0].get_data().edges                    # the bins are centred on the trimbits
    assert edges[0] == -0.5 and edges[-1] == 63.5 and len(edges) == 65
    plt.close("all")

    # the overview of mythencal plot
    fig = quiet(plot.plot_run, run.path)[0]
    counts = [sum(p.get_height() for p in bars) for bars in fig.axes[3].containers]
    assert counts == [1280 - 100, 1280 - 2]
    bars = fig.axes[3].containers[0]
    assert bars[0].get_x() == -0.5 and bars[-1].get_x() + bars[-1].get_width() == 63.5 and len(bars) == 64
    assert fig.axes[3].get_xlim() == (-0.5, 63.5) and fig.axes[3].xaxis.get_gridlines()[0].get_visible()
    plt.close("all")


def test_plot_reads_the_run_file(trimmed, tmp_path):
    run = copy_of(trimmed, tmp_path)
    title, serials, before, after, vth, trimbits = plot.read_run_file(run.path)
    assert title == "fake  index 7" and serials == [100, 101]
    assert np.array_equal(before, run.read("threshold", "fit")["flex"])
    assert np.array_equal(after, run.read("verify", "fit")["flex"])
    assert vth == list(run.read("threshold", "vth"))
    assert np.array_equal(trimbits, run.read("trimbits", "trimbits"))

    out = tmp_path / "trimming.png"
    quiet(cli.main, ["plot", str(run.path), "--save", str(out), "--no-show", "--skip", "0"])
    assert out.exists() and (tmp_path / "trimming_modules.png").exists()

    # the vtrim figures instead, on request: all modules, and one for each named module
    vt = plot.read_vtrim(run.path)
    assert np.array_equal(vt["per_channel"], run.read("vtrim", "per_channel")) and vt["end"] == 0
    chan, cross, never, median, sigma = plot.vtrim_stats(vt, 1)
    assert len(chan) == plot.NCHAN and median - vt["nsigma"] * sigma <= vt["vtrim"][1] + 1
    out = tmp_path / "v.png"
    quiet(cli.main, ["plot", str(run.path), "--save", str(out), "--no-show", "--vtrim", "1"])
    assert sorted(f.name for f in tmp_path.glob("v*.png")) == ["v.png", "v_m01.png"]
    assert len(quiet(plot.plot_run, run.path, vtrim=[])) == 1
    with pytest.raises(SystemExit, match="no module"):
        plot.plot_run(run.path, vtrim=[5])

    # a run with the threshold step only: the other steps are left out
    d, rx = detector(tmp_path / "new")
    new = quiet(acquire.new_run, wrap(d), "fake", 1400, 900, -5, None, 3, [[], []])
    quiet(acquire.run_step, wrap(d), rx, new, "threshold", plot=False)
    title, serials, before, after, vth, trimbits = plot.read_run_file(new.path)
    assert before is not None and after is None and trimbits == [None, None]
    quiet(plot.plot_run, new.path)
    with pytest.raises(SystemExit, match="no vtrim results"):
        plot.plot_run(new.path, vtrim=[])
    with pytest.raises(SystemExit, match="no trimming run file"):
        plot.plot_run(tmp_path / "none.h5")
