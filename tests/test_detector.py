"""The parts of the detector interface that the simulated trimming does not use."""

from fakedetector import FakeMythen3, wrap
from mythencal.trimming.detector import GAIN_CAPS
from mythencal.trimming.config import GAINS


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
