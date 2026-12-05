import numpy as np

from mythencal import fit_scurve as fsc
from mythencal.trimming import report

NCHAN = 1280


def module(flex=1150.0, rms=20.0, ampl=3000.0, seed=0):
    rng = np.random.default_rng(seed)
    fit = np.zeros(NCHAN, dtype=fsc.FIT_DTYPE)
    fit["flex"] = rng.normal(flex, rms, NCHAN)
    fit["ampl"] = ampl
    return fit, np.full(NCHAN, ampl / 2)


def rows(fits, counts, vth, chanmask=None):
    chanmask = chanmask or [[] for _ in fits]
    return report.threshold_rows([100 + i for i in range(len(fits))], chanmask, vth, np.array(counts),
                                 np.array(fits))


def test_table_is_right_aligned():
    text = report.table(("module", "no fit"), [[0, 12], [10, 3]])
    assert text.splitlines() == ["  module  no fit", "       0      12", "      10       3"]


def test_threshold_rows_of_a_good_module():
    fit, counts = module()
    flex = fit["flex"]
    vth = int(np.median(flex) + 3 * np.std(flex))
    (row,), warnings = rows([fit], [counts], [vth])
    assert row == [0, "0100", 0, 0, f"{np.median(flex):.1f}", f"{np.std(flex):.1f}", "3000", "1500", vth]
    assert warnings == []


def test_threshold_warnings():
    good, counts = module()
    vth = int(np.median(good["flex"]) + 3 * np.std(good["flex"]))

    low, low_counts = module(ampl=1200.0)                       # too few counts
    nofit = good.copy()
    nofit["flex"][:200] = 0                                     # many channels without a fit
    masked = good.copy()
    masked["flex"][:200] = 0                                    # the same channels, left out on purpose
    empty = np.zeros(NCHAN, dtype=fsc.FIT_DTYPE)                # nothing fitted
    table, warnings = rows([good, low, nofit, masked, empty, good],
                           [counts, low_counts, counts, counts, counts, counts],
                           [vth, vth, vth, vth, 0, vth - 30],
                           chanmask=[[], [], [], list(range(200)), [], []])
    assert [r[2:4] for r in table] == [[0, 0], [0, 0], [200, 0], [0, 200], [NCHAN, 0], [0, 0]]
    assert table[4][4:] == ["-", "-", "-", "-", 0]
    assert len(warnings) == 3                                   # none for the threshold below median + 3 rms
    assert warnings[0] == "module 1: target counts 600 are below the recommended 1000"
    assert warnings[1] == "module 2: 200 of 1280 channels could not be fitted"
    assert warnings[2].startswith("module 4: no channel could be fitted")



def test_details_only_when_verbose(capsys):
    report.set_verbose(False)
    report.detail("timing")
    assert capsys.readouterr().out == "" and not fsc.verbose
    report.set_verbose(True)
    try:
        report.detail("timing")
        assert capsys.readouterr().out == "timing\n" and fsc.verbose
    finally:
        report.set_verbose(False)
