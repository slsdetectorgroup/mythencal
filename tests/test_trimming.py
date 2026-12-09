"""find_target_vtrim and find_trimbits: the vectorised versions must give
the results of the original per-channel loops, which are kept here as the
reference."""
import io
import contextlib
from pathlib import Path

import numpy as np
import pytest

from mythencal import fit_scurve as fsc
from mythencal.trimming import analysis as trimming

DATA = Path(__file__).parent / "data"


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def loop_find_target_vtrim(data, smin, smax, counts, chanmask, nSigma=5):
    """The original implementation (loops), but for the channels that never
    reach their target: they are left out of the median, rms and minimum."""
    sstep = (smax - smin) / (data.shape[0] - 1)
    vtrim = np.arange(smin, smax + sstep, sstep)
    inds = np.arange(0, vtrim.shape[0])
    if sstep > 0 and fsc.sign:
        inds = np.flip(inds, 0)
    if sstep < 0 and fsc.sign is False:
        inds = np.flip(inds, 0)
    flex = np.ndarray(data.shape[1], dtype=np.float64)
    for ich in np.arange(0, data.shape[1]):
        flex[ich] = 0
        val = data[:, ich]
        for itrim in inds:
            flex[ich] = vtrim[itrim]
            if val[itrim] > counts[ich]:
                break
    vtrim0 = 800 if fsc.sign else 1500
    for ich in chanmask:
        counts[ich] = 0
    vv = flex[np.where((counts > 0) & (flex != vtrim[inds[-1]]))]
    if len(vv) > 0:
        meanf = np.median(vv)
        sigmaf = np.sqrt(np.var(vv))
        vtrim0 = meanf - nSigma * sigmaf
    try:
        vtrim0 = max(vtrim0, min(vv))
    except Exception:
        pass
    if len(counts[counts == 0]) > 0:
        counts[counts == 0] = np.median(counts[counts > 0])
    return vtrim0


def loop_find_trimbits(data, counts, smin=0, smax=63):
    sstep = (smax - smin) / (data.shape[0] - 1)
    trims = np.arange(smin, smax + sstep, sstep)
    inds = np.arange(0, trims.shape[0])
    if fsc.sign is False:
        inds = np.flip(inds, 0)
    tb = np.empty(data.shape[1], dtype=np.int32)
    for ich in np.arange(0, data.shape[1]):
        tb[ich] = 0
        val = data[:, ich]
        for itrim in inds:
            tb[ich] = trims[itrim]
            if val[itrim] > counts[ich] - np.sqrt(counts[ich]):
                if itrim < trims.shape[0] - 1:
                    if val[itrim + 1] > counts[ich] - np.sqrt(counts[ich]):
                        break
                else:
                    break
        tb[ich] = min(max(tb[ich], 0), 63)
    return tb


@pytest.fixture(autouse=True)
def reset_sign():
    fsc.sign = True
    fsc.fit_baseline = True
    yield
    fsc.sign = True
    fsc.fit_baseline = True


def synthetic_scan(nrow, nch, seed):
    """Noisy S-curves with a few pathological channels: never crossing,
    crossing only at the last step, crossing at the first step, flat."""
    rng = np.random.default_rng(seed)
    x = np.arange(nrow)[:, None]
    mid = rng.uniform(0.2, 0.8, nch) * nrow
    data = rng.poisson(1500 / (1 + np.exp(-(x - mid) / 3.0)) + 20).astype(np.int32)
    counts = np.full(nch, 750, dtype=np.int32)
    data[:, 0] = 10                      # never crosses
    data[:, 1] = 10; data[-1, 1] = 5000  # crosses at the last index only
    data[:, 2] = 5000                    # crosses immediately
    data[:, 3] = 760                     # hovers just above the target
    counts[4] = 0                        # zero target
    return data, counts


@pytest.mark.parametrize("sign", [True, False])
@pytest.mark.parametrize("smin,smax", [(0, 2800), (2800, 0)])
def test_find_target_vtrim_matches_loop(sign, smin, smax):
    fsc.sign = sign
    data, counts = synthetic_scan(141, 50, 1)
    c_loop, c_new = counts.copy(), counts.copy()
    ref = loop_find_target_vtrim(data, smin, smax, c_loop, [7, 8], 3)
    new = quiet(trimming.find_target_vtrim, data, smin, smax, c_new, [7, 8], 3)
    assert new == ref
    np.testing.assert_array_equal(c_new, c_loop)   # masked channels zeroed, then filled with the median


@pytest.mark.parametrize("sign", [True, False])
def test_find_trimbits_matches_loop(sign):
    fsc.sign = sign
    data, counts = synthetic_scan(64, 50, 2)
    ref = loop_find_trimbits(data, counts, 0, 63)
    new = quiet(trimming.find_trimbits, data, counts, 0, 63)
    np.testing.assert_array_equal(new, ref)
    assert new.dtype == np.int32 and new.min() >= 0 and new.max() <= 63


def test_real_scans_match_stored_loop_results():
    ref = np.load(DATA / "mythen3_trim_scans.npz")
    counts = ref["counts"].copy()
    vtrim0 = quiet(trimming.find_target_vtrim, ref["vt_scan"], 0, 2800, counts, list(ref["chanmask"]), 3)
    # the stored 661 counted the 28 channels that never reach their target: without them the cut
    # (median 1460 - 3 * 159) is below the lowest channel, which the vtrim is then put at
    assert float(ref["vtrim0"]) == pytest.approx(660.99, abs=0.01) and vtrim0 == 1100
    np.testing.assert_array_equal(counts, ref["counts_after_vtrim"])
    tb = quiet(trimming.find_trimbits, ref["tb_scan"], counts, 0, 63)
    np.testing.assert_array_equal(tb, ref["tb"])


def test_find_target_threshold_returns_inflection_points():
    ref = np.load(DATA / "mythen3_thrscan_lmfit.npz")
    fsc.fit_baseline = False         # the model of the lmfit reference
    thr0, counts, fit = quiet(trimming.find_target_threshold, ref["data"], 1400, 900, 3000, 1500, [3], 3)
    flex = fit["flex"]
    assert fit.dtype == fsc.FIT_DTYPE
    assert flex.shape == (1280,) and flex[3] == 0 and (flex[ref["flex"] > 0] > 0).sum() >= 1245
    assert (fit["hi"][flex > 0] == 1400).all() and (fit["lo"][flex > 0] >= 900).all()
    assert 1200 < thr0 < 1300


def test_find_target_threshold_without_expected_plateau():
    ref = np.load(DATA / "mythen3_thrscan_lmfit.npz")
    thr0, counts, fit = quiet(trimming.find_target_threshold, ref["data"], 1400, 900, None, 1500, [3], 3)
    flex = fit["flex"]
    assert flex[3] == 0 and (flex > 0).sum() >= 1240
    assert fsc.last_auto_info is not None
    assert 1200 < thr0 < 1300
    assert (counts > 0).all()


# ------------------------------------------------------------ trimbits from a fit of the scan
def trimbit_scan(sign, nch=200, ampl=1500.0, seed=4):
    """Trimbit scans of channels with known S-curves: the trimbit moves the
    threshold by 2.5 DAC, so the channel is on target at ``true`` (which
    need not be a whole trimbit). Returns data, target counts, the S-curve
    records and ``true``."""
    fsc.sign = sign
    rng = np.random.default_rng(seed)
    rec = np.zeros(nch, dtype=fsc.FIT_DTYPE)
    rec["flex"], rec["noise"] = rng.uniform(1150, 1220, nch), rng.uniform(35, 45, nch)
    rec["ampl"], rec["cs"] = ampl * rng.uniform(0.8, 1.2, nch), 0.003
    rec["p0"] = 0.05 * ampl
    rec["counts"] = 0.5 * rec["ampl"] + rec["p0"]
    true = rng.uniform(8, 55, nch)
    data = np.empty((64, nch))
    for ich in range(nch):                               # the counts rise with the trimbit, or fall for the other sign
        data[:, ich] = fsc.evaluate(rec["flex"][ich] - 2.5 * (np.arange(64) - true[ich]), rec[ich])
    return rng.poisson(data).astype(np.int32), rec["counts"].copy(), rec, true


@pytest.mark.parametrize("sign", [True, False])
@pytest.mark.parametrize("ampl", [12000.0, 1500.0, 400.0])
def test_fitted_trimbits_are_nearer_to_the_target(sign, ampl):
    data, counts, rec, true = trimbit_scan(sign, ampl=ampl)
    fitted = trimming.find_trimbits(data, counts, 0, 63, fit=rec)
    first = trimming.find_trimbits(data, counts, 0, 63)
    assert fitted.dtype == np.int32 and fitted.min() >= 0 and fitted.max() <= 63
    off, off_first = fitted - true, first - true
    assert abs(off.mean()) < 0.1 and off.std() < off_first.std()
    assert off.std() < {12000.0: 0.33, 1500.0: 0.40, 400.0: 0.60}[ampl]      # 0.29 is the rounding alone
    assert (np.abs(off) > 1.5).sum() == 0


def test_fitted_trimbits_of_channels_without_a_fit_or_a_crossing():
    data, counts, rec, true = trimbit_scan(True, ampl=3000.0)
    rec[:20]["flex"] = 0                                 # no S-curve: a straight line through the counts
    data[:, 20] = 0                                      # never reaches its target
    data[:, 21] = 2 * counts[21]                         # above it from the start
    data[:, 22] = counts[22]                             # flat on the target: no slope to fit
    tb = trimming.find_trimbits(data, counts, 0, 63, fit=rec)
    assert (np.abs(tb[:20] - true[:20]) <= 1.5).all() and abs((tb[:20] - true[:20]).mean()) < 0.5
    assert tb[20] == 63 and tb[21] == 0 and 0 <= tb[22] <= 63
    np.testing.assert_array_equal(tb[23:], trimming.find_trimbits(data[:, 23:], counts[23:], 0, 63, fit=rec[23:]))


@pytest.mark.parametrize("sign", [True, False])
@pytest.mark.parametrize("start", [0, 1])
def test_trimbits_beyond_the_ends_of_a_coarse_scan(sign, start):
    """A scan of every second trimbit stops one short of an end of the range
    0..63: the trimbit there can be chosen all the same."""
    data, counts, rec, true = trimbit_scan(sign, ampl=12000.0)
    # channels on target just beyond either end of the range, and at the two ends
    for ich, where in enumerate((62.9, 63.4, 0.1, -0.4, 61.2, 1.8)):
        data[:, ich] = fsc.evaluate(rec["flex"][ich] - 2.5 * (np.arange(64) - where), rec[ich])
        true[ich] = where
    data[:, 6] = 0                                       # never reaches its target
    data[:, 7] = 3 * counts[7]                           # above it from the start
    never, always = (63, 0) if sign else (0, 63)         # the scan is walked from 63 down for the other sign
    full = trimming.find_trimbits(data, counts, 0, 63, fit=rec)
    scan = np.arange(start, 64, 2)
    coarse = trimming.find_trimbits(data[scan], counts, scan[0], scan[-1], fit=rec)
    assert coarse.min() == 0 and coarse.max() == 63
    np.testing.assert_array_equal(coarse[:8], [63, 63, 0, 0, 61, 2, never, always])
    np.testing.assert_array_equal(coarse[:8], full[:8])
    assert (np.abs(coarse - full) <= 1).all() and (coarse == full).mean() > 0.8
    # without the fit only the scanned trimbits can be chosen, but for the channels that never get there
    first = trimming.find_trimbits(data[scan], counts, scan[0], scan[-1])
    assert first[6] == never and first[7] == (scan[0] if sign else scan[-1])
    assert np.isin(first[first != never], scan).all()
    # a scan that stops further from the end of the range is not followed more than a step
    short = np.arange(0, 41, 2)
    tb = trimming.find_trimbits(data[short], counts, 0, 40, fit=rec)
    assert tb.min() >= 0 and tb.max() <= 42 and (tb[6], tb[7]) == ((42, 0) if sign else (0, 42))


def test_fit_window_follows_the_step_of_the_scan():
    """The windows are widths in trimbits, with a minimum number of points."""
    points = lambda window, minimum: [trimming._window_points(window, step, minimum) for step in range(1, 9)]
    assert points(trimming.TRIMBIT_FIT_WINDOW, trimming.TRIMBIT_FIT_MIN_POINTS) == [7, 4, 3, 3, 3, 3, 3, 3]
    assert points(trimming.TRIMBIT_LINE_WINDOW, trimming.TRIMBIT_LINE_MIN_POINTS) == [4, 2, 2, 1, 1, 1, 1, 1]
    assert trimming._window_points(7, -2, 3) == 4          # a scan walked from 63 down


@pytest.mark.parametrize("sign", [True, False])
@pytest.mark.parametrize("step", [1, 2, 3, 4, 8])
def test_fitted_range_is_no_wider_than_the_window(sign, step):
    data, counts, rec, true = trimbit_scan(sign, ampl=12000.0)
    rec[:20]["flex"] = 0                                 # no S-curve: a straight line through the counts
    scan = np.arange(0, 64, step)
    tb, fit = trimming.find_trimbits(data[scan], counts, scan[0], scan[-1], fit=rec, return_fit=True)
    assert (fit["method"][:20] == trimming.FIT_LINE).all() and (fit["method"][20:] == trimming.FIT_SCURVE).all()
    width = fit["hi"] - fit["lo"]
    assert (width[20:] <= 2 * max(7 + step - 1, 3 * step)).all()
    assert (width[:20] <= 2 * max(4 + step - 1, step)).all()
    assert (np.abs(tb[20:] - true[20:]) <= 1.5).all()


@pytest.mark.parametrize("step", [4, 8])
def test_window_in_trimbits_follows_the_bend_of_the_counts(step, monkeypatch):
    """A channel without S-curve gets a straight line through its counts,
    which bend: with the window of a scan of every trimbit, in points, a
    coarse scan is fitted over more trimbits and the line misses the target."""
    data, counts, rec, true = trimbit_scan(True, ampl=12000.0)
    rec["flex"] = 0
    scan = np.arange(0, 64, step)
    fitted = trimming.find_trimbits(data[scan], counts, scan[0], scan[-1], fit=rec)
    monkeypatch.setattr(trimming, "_window_points", lambda window, step, minimum: window)      # 4 points
    wide = trimming.find_trimbits(data[scan], counts, scan[0], scan[-1], fit=rec)
    off, off_wide = np.abs(fitted - true), np.abs(wide - true)
    assert off.mean() < 0.7 * off_wide.mean() and off.max() < off_wide.max()


def test_real_scan_in_coarse_steps_gives_the_trimbits_of_the_full_scan():
    """Module sn0078: the trimbits from every 2nd to every 8th point of its
    scan are those from all points, within one trimbit."""
    from mythencal.trimming.run import trimbit_scan as scan_range
    thr, ref = np.load(DATA / "mythen3_thrscan_lmfit.npz"), np.load(DATA / "mythen3_trim_scans.npz")
    fsc.sign, fsc.fit_baseline = True, True
    _, _, rec = quiet(trimming.find_target_threshold, thr["data"], 1400, 900, None, 1500, list(ref["chanmask"]), 3)
    counts = ref["counts_after_vtrim"].astype(float)
    full = trimming.find_trimbits(ref["tb_scan"], counts, 0, 63, fit=rec)
    inside = (rec["flex"] > 0) & (full > 2) & (full < 61)
    assert inside.sum() > 1200
    for step in range(2, 9):
        start, stop, _ = scan_range(dict(trimbit_step=step))
        tb, fit = trimming.find_trimbits(ref["tb_scan"][start:stop + 1:step], counts, start, stop, fit=rec,
                                         return_fit=True)
        assert (fit["method"][inside] == trimming.FIT_SCURVE).all()       # two points on the edge are enough
        assert (np.abs(tb - full)[inside] <= 1).all() and (tb == full)[inside].mean() > 0.75
