import io

import numpy as np
import pytest
from rich.console import Console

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
    assert text.plain.splitlines() == ["  module  no fit", "       0      12", "      10       3"]


def test_table_with_left_aligned_columns():
    text = report.table(("module", "written", "file"), [[0, "new", "a.sn0001"], [1, "unchanged", "b.sn0002"]],
                        left=("written", "file"))
    assert text.plain.splitlines() == ["  module  written    file", "       0  new        a.sn0001",
                                 "       1  unchanged  b.sn0002"]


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



def test_masked_fits_names_the_channels():
    assert report.chanmask_entry([12, 3, 10, 11, 700]) == "[3, [10, 13], 700]"
    assert report.chanmask_entry([]) == "[]"
    failed = np.zeros((3, NCHAN), dtype=bool)
    assert "no channel was added to the mask" in report.masked_fits(failed).plain
    failed[0, [17, 640, 641, 642]] = True
    failed[2, 1279] = True
    lines = report.masked_fits(failed).plain.splitlines()
    assert lines[0] == "  mask_failed_fits: 5 channels whose fit failed were added to the mask; as lines of [chanmask]:"
    assert lines[1:] == ["  0 = [17, [640, 643]]", "  2 = [1279]"]
    # the lines are those of the configuration file
    import tomllib
    from mythencal.trimming import config as trimconfig
    cfg = trimconfig.check_config(dict(energy=8000, exptime=0.1, findex=1, fpath="", steps=["threshold"],
                                       gains=[dict(gain="defaultGain", settings="standard",
                                                   threshold_scan=[1400, 900, -5])],
                                       chanmask=tomllib.loads("\n".join(lines[1:]))))
    assert trimconfig.chanmask_lists(cfg, 3) == [[int(c) for c in np.flatnonzero(m)] for m in failed]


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


def vtrim_module(chosen=1000, nnever=0, nbelow=0, nmasked=0, end=0.0):
    """Channels that reach their target at 1500, but ``nnever`` at the end
    of the scan, ``nbelow`` below the chosen vtrim and ``nmasked`` masked."""
    cross = np.full(NCHAN, 1500.0)
    cross[:nnever] = end
    cross[nnever:nnever + nbelow] = chosen - 100
    masked = np.zeros(NCHAN, dtype=bool)
    masked[NCHAN - nmasked:] = True
    return cross, masked, chosen


def vtrim_rows(*modules, counts=None):
    cross, masked, chosen = (np.array(v) for v in zip(*modules))
    vt = dict(per_channel=cross, masked=masked, vtrim=chosen, nsigma=3.0, end=0.0)
    counts = np.full(cross.shape, 1500.0) if counts is None else counts
    return report.vtrim_rows([100 + i for i in range(len(modules))], [1200 + i for i in range(len(modules))],
                             counts, vt)


def test_vtrim_rows():
    table, warnings = vtrim_rows(vtrim_module(), vtrim_module(nnever=10, nbelow=20, nmasked=30))
    assert table[0] == [0, "0100", 1200, 0, 0, "1500", "0", 0, 1000]
    cross = np.r_[np.full(20, 900.0), np.full(NCHAN - 60, 1500.0)]     # not masked and reaching the target
    assert table[1] == [1, "0101", 1201, 30, 10, "1500", f"{np.std(cross):.0f}", 20, 1000]
    assert warnings == []


def test_vtrim_warnings():
    counts = np.full((3, NCHAN), 1500.0)
    counts[2] = np.nan                                           # step 1 fitted nothing in this module
    table, warnings = vtrim_rows(vtrim_module(nnever=100), vtrim_module(nbelow=100), vtrim_module(chosen=800),
                                 counts=counts)
    assert warnings == ["module 0: 100 of 1280 channels never reach their target counts in the scan",
                        "module 1: 100 of 1280 channels reach their target counts below the chosen vtrim 1000",
                        "module 2: no channel to choose the vtrim from, it is the default 800"]
    assert table[2] == [2, "0102", 1202, 0, "-", "-", "-", "-", 800]


def test_trimbits_rows_and_warnings():
    rng = np.random.default_rng(0)
    good = np.clip(rng.normal(31, 8, NCHAN).round(), 1, 62).astype(int)
    good[:3], good[3:8] = 0, 63
    railed = good.copy()
    railed[:100] = 63                                            # many channels at the end of the range
    low = np.clip(good - 20, 1, 62)                              # the vtrim puts the module near trimbit 0
    masked = railed.copy()                                       # the railed channels are left out on purpose
    table, warnings = report.trimbits_rows([100, 101, 102, 103], [[], [], [], list(range(100))],
                                           [1000, 1001, 1002, 1003], np.array([good, railed, low, masked]))
    assert table[0] == [0, "0100", 1000, 0, f"{np.median(good):.0f}", f"{np.std(good):.1f}", 3, 5]
    assert table[1][6:] == [0, 100] and table[2][6:] == [0, 0]
    assert table[3] == [3, "0103", 1003, 100, f"{np.median(good[100:]):.0f}", f"{np.std(good[100:]):.1f}", 0, 0]
    assert warnings == ["module 1: 100 of 1280 channels are at trimbit 63",
                        f"module 2: median trimbit {np.median(low):.0f} is near the end of the range, the vtrim"
                        " 1002 does not suit the module"]
    table, warnings = report.trimbits_rows([100], [list(range(NCHAN))], [1000], np.array([good]))
    assert table == [[0, "0100", 1000, NCHAN, "-", "-", "-", "-"]] and warnings == []


def fitted(flex, rms, seed):
    fit = np.zeros(NCHAN, dtype=fsc.FIT_DTYPE)
    fit["flex"] = np.random.default_rng(seed).normal(flex, rms, NCHAN)
    return fit


def test_verify_rows_of_a_good_module():
    before, after = fitted(1150, 20, 0), fitted(1210.4, 1, 1)
    after["flex"][:2] = 1250                                     # two channels the trimming did not bring in
    (row,), warnings = report.verify_rows([100], [[]], [1210], np.array([before]), np.array([after]))
    b, a = before["flex"], after["flex"]
    assert row == [0, "0100", 0, 0, 1210, f"{np.median(a):.1f}", f"{np.median(a) - 1210:+.1f}", f"{np.std(b):.1f}",
                   f"{np.std(a):.1f}", 2]
    assert warnings == []
    # without the fit of step 1 there is nothing to compare with
    (row,), warnings = report.verify_rows([100], [[]], [1210], None, np.array([after]))
    assert row[7] == "-" and warnings == []


def test_verify_warnings():
    before = fitted(1150, 20, 0)
    wide, off, nofit = fitted(1210, 15, 1), fitted(1230, 1, 2), fitted(1210, 1, 3)
    nofit["flex"][:200] = 0
    masked = nofit.copy()                                        # the same channels, left out on purpose
    far = fitted(1210, 1, 4)
    far["flex"][:100] = 1300
    empty = np.zeros(NCHAN, dtype=fsc.FIT_DTYPE)
    after = [wide, off, nofit, masked, far, empty]
    table, warnings = report.verify_rows(range(100, 106), [[], [], [], list(range(200)), [], []], [1210] * 6,
                                         np.array([before] * 6), np.array(after))
    assert [r[2:4] for r in table] == [[0, 0], [0, 0], [200, 0], [0, 200], [0, 0], [NCHAN, 0]]
    assert table[5][5:] == ["-", "-", f"{np.std(before['flex']):.1f}", "-", "-"]
    assert len(warnings) == 6
    assert warnings[0].startswith("module 0: rms ") and "after trimming is not much below" in warnings[0]
    assert warnings[1].startswith("module 1: the trimmed threshold 1230") and warnings[1].endswith("the target 1210")
    assert warnings[2] == "module 2: 200 of 1280 channels could not be fitted"
    assert warnings[3].startswith("module 4: rms ")              # the far channels widen it
    assert warnings[4] == "module 4: 100 of 1280 channels are far from the trimmed threshold"
    assert warnings[5] == "module 5: no channel could be fitted with the trimbits loaded"


# ------------------------------------------------------------ highlighting
def styled(text):
    """The pieces of a rich Text that have a style, as {piece: style}."""
    return {text.plain[span.start:span.end]: str(span.style) for span in text.spans if str(span.style)}


def printed(*parts, terminal=False):
    out = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(report, "console", Console(file=out, highlight=False, markup=False, emoji=False, width=40,
                                              force_terminal=terminal,
                                              color_system="truecolor" if terminal else None))
        report.out(*parts)
    return out.getvalue()


def test_a_warning_knows_its_cell_which_stands_out_in_the_table():
    good, counts = module()
    low, low_counts = module(ampl=1200.0)
    table, warnings = rows([good, low], [counts, low_counts], [1210, 1210])
    assert [(w, w.row, w.column) for w in warnings] == [
        ("module 1: target counts 600 are below the recommended 1000", 1, "target counts")]
    text = report.table(report.THRESHOLD_COLUMNS, table, flagged={(1, "target counts")})
    header, first, second = text.plain.splitlines()
    assert first.split()[7] == "1500" and second.split()[7] == "600"
    cells = styled(text)
    assert cells.pop("          600") == report.WARN                # the cell, padded to the width of its column
    assert set(cells.values()) == {"dim"} and " ".join(cells).split() == header.split()


def test_a_missing_value_is_dim():
    text = report.table(("module", "median"), [[0, "-"], [1, 12]])
    assert styled(text) == {"module": "dim", "median": "dim", "     -": "dim"}


def test_the_report_is_plain_text_off_a_terminal_and_coloured_on_one():
    line = report._warning_line("module 1: [x] of :1: channels are at trimbit 63, " + "a long line" * 5)
    plain = printed(line)
    assert plain == line.plain + "\n" and "[x] of :1:" in plain          # not wrapped at 40, no markup read
    assert "\x1b[" not in plain
    coloured = printed(line, terminal=True)
    assert "\x1b[" in coloured and "WARNING" in coloured and coloured.count("\n") == 1


def test_track_gives_the_values_without_a_bar_off_a_terminal(capsys):
    assert list(report.track(range(5), "scan vth1")) == [0, 1, 2, 3, 4]
    assert list(report.track(range(5), "scan vth1", show=False)) == [0, 1, 2, 3, 4]
    assert capsys.readouterr().out == ""
