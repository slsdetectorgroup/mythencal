"""The parts of the detector interface that the simulated trimming does not use."""

import importlib.abc
import sys
from importlib.resources import files

import pytest

from fakedetector import FakeMythen3, wrap
from mythencal import cli
from mythencal.trimming.config import GAINS
from mythencal.trimming.detector import GAIN_CAPS, Detector, SlsdetError


class _NoSlsdet(importlib.abc.MetaPathFinder):
    """Makes the import of slsdet fail as ``error`` says."""

    def __init__(self, error):
        self.error = error

    def find_spec(self, name, path, target=None):
        if name == "slsdet":
            raise self.error


@pytest.fixture
def no_slsdet(monkeypatch):
    """An environment without slsdet, whether or not it is installed."""
    monkeypatch.delitem(sys.modules, "slsdet", raising=False)
    monkeypatch.setattr(
        sys, "meta_path", [_NoSlsdet(ModuleNotFoundError("No module named 'slsdet'", name="slsdet"))] + sys.meta_path
    )


def test_a_detector_without_slsdet_says_what_is_missing(no_slsdet):
    with pytest.raises(SlsdetError, match="needs slsdet.*not installed with mythencal"):
        Detector()
    wrap(FakeMythen3(nmod=1))  # a detector that is passed in needs no slsdet


def test_slsdet_that_does_not_load_is_not_reported_as_missing(monkeypatch):
    monkeypatch.delitem(sys.modules, "slsdet", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_NoSlsdet(ImportError("built for another Python"))] + sys.meta_path)
    with pytest.raises(SlsdetError, match="installed but cannot be imported: built for another Python"):
        Detector()


def test_trim_without_slsdet_stops_with_a_message(no_slsdet, tmp_path):
    cfg = tmp_path / "trim.toml"
    cfg.write_text(files("mythencal.trimming").joinpath("example.toml").read_text())
    with pytest.raises(SystemExit, match="mythencal trim: talking to the detector needs slsdet"):
        cli.main(["trim", str(cfg)])


def test_zmq_endpoints_of_one_and_of_several_modules():
    d = FakeMythen3(nmod=1)
    d.zmqip, d.zmqport = "127.0.0.1", 30001
    assert wrap(d).zmq_endpoints() == ["tcp://127.0.0.1:30001"]
    d = FakeMythen3(nmod=2)
    d.zmqip, d.zmqport = "127.0.0.1", [30001, 30003]
    assert wrap(d).zmq_endpoints() == ["tcp://127.0.0.1:30001", "tcp://127.0.0.1:30003"]


def test_every_gain_mode_of_the_configuration_has_its_capacitors():
    det = wrap(FakeMythen3(nmod=1))
    assert set(GAIN_CAPS) == set(GAINS)
    assert det.gain_caps("defaultGain") == (1 << 11) | (1 << 7)
    assert det.gain_caps("superHighGain") == 0
    assert len({det.gain_caps(g) for g in GAINS}) == len(GAINS)


def test_state_reads_single_values_and_lists():
    d = FakeMythen3(nmod=2)
    d.highvoltage = [150, 150]
    d.settings = [d.settings, d.settings]
    state = wrap(d).state()
    assert state["highvoltage"] == 150 and state["settings"] == "STANDARD" and state["dr"] == 32
