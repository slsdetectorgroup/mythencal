"""The trimming run file: configuration, scans, results and the state of the steps."""
import numpy as np
import pytest

from mythencal.trimming.run import TrimRun, StepError, STEPS, scan_values


def new_run(tmp_path, nmod=2, **config):
    return TrimRun.create(tmp_path / "run.h5", dict(name="run", findex=3, **config), [11, 12][:nmod],
                          [[0, 5], []][:nmod], np.arange(32).reshape(16, 2)[:, :nmod])


def scan(nmod=2, nsteps=5):
    return np.arange(nsteps) * 10, np.arange(nmod * nsteps * 1280, dtype=np.uint32).reshape(nmod, nsteps, 1280)


def test_configuration_round_trip(tmp_path):
    run = new_run(tmp_path, exptime=0.2, nph=[3000, None], threshold_scan=(1500, 1000, -10))
    cfg = TrimRun(run.path).config
    assert cfg["name"] == "run" and cfg["findex"] == 3 and cfg["exptime"] == 0.2
    assert cfg["nph"] == [3000.0, None]
    assert cfg["threshold_scan"] == (1500, 1000, -10) and cfg["vtrim_scan"] == (0, 2800, 20)
    assert cfg["sign"] is True and cfg["write_raw"] is False and cfg["settings"] == "STANDARD"
    assert list(run.serials) == [11, 12] and run.nmod == 2
    assert run.chanmask == [[0, 5], []]
    assert run.dacs.shape == (16, 2)

    run.set_config(nph=1200, nsigma=4)
    assert run.config["nph"] == [1200.0, 1200.0] and run.config["nsigma"] == 4
    run.set_config(nph=None)
    assert run.config["nph"] == [None, None]
    with pytest.raises(ValueError, match="3 entries for 2 modules"):
        run.set_config(nph=[1, 2, 3])
    assert run.config["vtrim"] == [None, None]
    run.set_config(vtrim=[1100, None])
    assert run.config["vtrim"] == [1100, None] and isinstance(run.config["vtrim"][0], int)
    run.set_config(vtrim=900)
    assert run.config["vtrim"] == [900, 900]
    with pytest.raises(ValueError, match="vtrim has 1 entries for 2 modules"):
        run.set_config(vtrim=[900])
    with pytest.raises(KeyError, match="nsigmas"):
        run.set_config(nsigmas=4)
    with pytest.raises(ValueError, match="step"):
        run.set_config(vtrim_scan=(0, 2800, 0))


def test_create_does_not_replace_a_run_unasked(tmp_path):
    new_run(tmp_path)
    with pytest.raises(FileExistsError):
        new_run(tmp_path)
    with pytest.raises(FileNotFoundError):
        TrimRun(tmp_path / "other.h5")
    with pytest.raises(KeyError, match="exposure"):
        TrimRun.create(tmp_path / "x.h5", dict(exposure=1), [1])


def test_scan_values_include_the_stop():
    np.testing.assert_array_equal(scan_values(1400, 900, -5)[[0, -1]], [1400, 900])
    assert len(scan_values(0, 63, 1)) == 64 and len(scan_values(0, 2800, 20)) == 141


def test_scan_and_results_round_trip(tmp_path):
    run = new_run(tmp_path)
    values, data = scan()
    valid = np.ones((2, 5), dtype=bool)
    valid[1, 2] = False
    run.write_scan("vtrim", values, data, valid, vth=[1200, 1210])
    v, d, ok = run.read_scan("vtrim")
    np.testing.assert_array_equal(v, values)
    np.testing.assert_array_equal(d, data)
    assert d.dtype == np.uint32 and not ok[1, 2] and ok.sum() == 9
    np.testing.assert_array_equal(run.read("vtrim", "vth_used"), [1200, 1210])
    assert run.status("vtrim") == "acquired" and run.has_scan("vtrim") and not run.has_scan("threshold")

    fit = np.zeros((2, 1280), dtype=[("flex", "f8"), ("noise", "f8")])
    fit["flex"][0, :3] = 1200.5
    run.write_results("vtrim", vtrim=np.array([900, 950], dtype=np.int32), fit=fit,
                      files=np.array(["a.sn0011", "b.sn0012"]))
    assert run.status("vtrim") == "done"
    assert run.read("vtrim", "vtrim").dtype == np.int32
    assert run.read("vtrim", "fit")["flex"][0, 2] == 1200.5
    assert list(run.read("vtrim", "files")) == ["a.sn0011", "b.sn0012"]
    np.testing.assert_array_equal(run.read_scan("vtrim")[1], data)       # results leave the scan alone

    with pytest.raises(ValueError, match="belongs to the recorded scan"):
        run.write_results("vtrim", data=data)
    with pytest.raises(ValueError, match="must be"):
        run.write_scan("vtrim", values, data[:, :4])
    with pytest.raises(StepError, match="no recorded scan"):
        run.read_scan("threshold")
    with pytest.raises(StepError, match="no 'vth'"):
        run.read("vtrim", "vth")
    with pytest.raises(KeyError, match="unknown step"):
        run.status("trim")


def test_later_steps_go_stale(tmp_path):
    run = new_run(tmp_path)
    values, data = scan()
    assert [run.status(s) for s in STEPS] == ["missing"] * 5
    for step in STEPS:
        if step != "trimfile":
            run.write_scan(step, values, data)
        run.write_results(step, x=[1])
    assert [run.status(s) for s in STEPS] == ["done"] * 5
    run.require("verify", "x")

    run.write_results("vtrim", x=[2])                       # analysed again
    assert [run.status(s) for s in STEPS] == ["done", "done", "stale", "stale", "stale"]
    with pytest.raises(StepError, match="'trimbits' has results from before"):
        run.require("trimbits")

    run.write_scan("trimbits", values, data)                # acquired again: its old results are gone
    assert run.status("trimbits") == "acquired" and not run.has("trimbits", "x")
    with pytest.raises(StepError, match="has a scan but no results"):
        run.require("trimbits")
    run.write_results("trimbits", x=[3])
    assert [run.status(s) for s in STEPS] == ["done", "done", "done", "stale", "stale"]

    run.write_scan("threshold", values, data)               # the first step again
    assert [run.status(s) for s in STEPS] == ["acquired", "stale", "stale", "stale", "stale"]
    text = run.summary()
    assert "threshold  acquired" in text and "verify     stale" in text


def test_scans_follow_the_threshold_scan_unless_set(tmp_path):
    from mythencal.trimming.run import step_exptime, verify_scan
    run = TrimRun.create(tmp_path / "r.h5", dict(exptime=0.2, threshold_scan=(1400, 900, -5)), [1])
    cfg = run.config
    assert [step_exptime(cfg, s) for s in ("threshold", "vtrim", "trimbits", "verify")] == [0.2] * 4
    assert cfg["verify_step"] == 5 and verify_scan(cfg) == (1500, 1000, -5)
    from mythencal.trimming.run import trimbit_scan
    assert cfg["trimbit_step"] == 1 and trimbit_scan(cfg) == (0, 63, 1)
    # centred in 0..63: what a step leaves over is shared between the ends, the smaller half first
    assert [trimbit_scan(dict(trimbit_step=s)) for s in range(2, 9)] == [
        (0, 62, 2), (0, 63, 3), (1, 61, 4), (1, 61, 5), (1, 61, 6), (0, 63, 7), (3, 59, 8)]
    with pytest.raises(ValueError, match="trimbit_step must be a whole number from 1 to 8"):
        run.set_config(trimbit_step=16)
    # a run file from before the key had the range of the scan
    import h5py
    with h5py.File(run.path, "a") as f:
        del f["config"].attrs["trimbit_step"]
        f["config"].attrs["trimbit_scan"] = np.array([1, 63, 2])
    assert run.config["trimbit_step"] == 2 and "trimbit_scan" not in run.config
    data = np.zeros((1, 3, 1280))
    run.write_scan("threshold", [3, 2, 1], data)
    run.write_scan("vtrim", [1, 2, 3], data)
    assert run.scan_exptime("vtrim") == 0.2 and run.target_scale("vtrim") == 1

    run.set_config(exptime_vtrim=0.05, verify_step=15)
    assert step_exptime(run.config, "vtrim") == 0.05 and step_exptime(run.config, "trimbits") == 0.2
    assert verify_scan(run.config) == (1500, 1005, -15)            # ends on its last value
    assert run.scan_exptime("vtrim") == 0.2                        # the recorded scan keeps its own
    run.write_scan("vtrim", [1, 2, 3], data)
    assert run.scan_exptime("vtrim") == 0.05 and run.target_scale("vtrim") == pytest.approx(0.25)
    run.set_config(exptime_vtrim=None)
    assert run.config["exptime_vtrim"] == 0.2
    with pytest.raises(ValueError, match="above 0"):
        run.set_config(exptime_verify=0)
