import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseButton, MouseEvent
import pytest

from mythencal import plot_scan as psc

SMIN, SMAX, SSTEP = 800, 1300, 10
NROW = (SMAX - SMIN) // SSTEP + 1
NCOL = 2 * 1280


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    thr = np.arange(SMIN, SMAX + SSTEP, SSTEP, dtype=float)
    mid = rng.normal(1050, 30, NCOL)
    d = 5000 * 0.5 * (1 - np.tanh((thr[:, None] - mid[None, :]) / 20.0))
    return rng.poisson(d).astype(np.int32)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def click(viewer, ax, xd, yd):
    cv = viewer.fig.canvas
    x, y = ax.transData.transform((xd, yd))
    cv.callbacks.process("button_press_event",
                         MouseEvent("button_press_event", cv, x, y, button=MouseButton.LEFT))


def scroll(viewer, ax, xd, yd, step):
    cv = viewer.fig.canvas
    x, y = ax.transData.transform((xd, yd))
    cv.callbacks.process("scroll_event", MouseEvent("scroll_event", cv, x, y, step=step))


def press(viewer, button):
    """Click a button of the side bar."""
    cv = viewer.fig.canvas
    x, y = viewer.fig.dpi_scale_trans.transform(button.patch.get_bbox().get_points().mean(axis=0))
    for name in ("motion_notify_event", "button_press_event", "button_release_event"):
        cv.callbacks.process(name, MouseEvent(name, cv, x, y, button=MouseButton.LEFT))


def key(viewer, k):
    cv = viewer.fig.canvas
    cv.callbacks.process("key_press_event", KeyEvent("key_press_event", cv, k))


def test_axes_follow_the_scan(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    assert v.thr[0] == SMIN and v.thr[-1] == SMAX and len(v.thr) == NROW
    assert v.ax.get_xlim() == (-0.5, NCOL - 0.5)
    assert v.ax.get_ylim() == (SMIN - SSTEP / 2, SMAX + SSTEP / 2)
    assert v.axc.get_xlim() == (0, v.vmax) and v.axt.get_ylim() == (0, v.vmax)
    assert v.im.get_clim() == (0, v.vmax)


def test_viewer_keeps_its_own_copy(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    v.update_row(0, np.zeros(NCOL), draw=False)
    assert data[0].any()


def test_click_on_image_selects_channel_and_step(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    click(v, v.ax, 1234.4, 1104)
    assert (v.channel, v.row) == (1234, 30)
    assert v.thr[v.row] == 1100
    assert v.readout == {"Channel": "1234", "Module / channel": "0 / 1234", "Threshold": "1100",
                         "Counts": str(data[30, 1234])}
    np.testing.assert_array_equal(v._line_c.get_xdata(), data[:, 1234])
    ys = v._line_t.get_ydata()   # envelope: the panel is narrower than 2560 channels
    assert ys.min() == data[30].min() and ys.max() == data[30].max()
    v.ax.set_xlim(1200, 1300)
    np.testing.assert_array_equal(v._line_t.get_ydata(), data[30])


def test_click_on_side_panels_changes_one_coordinate(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    ch, row = v.channel, v.row
    click(v, v.axt, 77, 100)
    assert (v.channel, v.row) == (77, row)
    click(v, v.axc, 100, 996)
    assert (v.channel, v.row) == (77, 20)


def test_click_is_ignored_while_toolbar_zooms(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    ch, row = v.channel, v.row
    v.fig.canvas.widgetlock(object())
    click(v, v.ax, 10, 900)
    assert (v.channel, v.row) == (ch, row)


def test_arrow_keys_move_and_clip(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    v.select(channel=5, row=3, draw=False)
    key(v, "right")
    key(v, "shift+up")
    assert (v.channel, v.row) == (6, 13)
    for _ in range(3):
        key(v, "shift+left")
    key(v, "down")
    assert (v.channel, v.row) == (0, 12)
    v.select(channel=NCOL - 1, row=NROW - 1, draw=False)
    key(v, "right")
    key(v, "up")
    assert (v.channel, v.row) == (NCOL - 1, NROW - 1)


def test_viewer_keys_are_removed_from_default_bindings(data):
    psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    assert "left" not in matplotlib.rcParams["keymap.back"]
    assert "right" not in matplotlib.rcParams["keymap.forward"]
    assert "l" not in matplotlib.rcParams["keymap.yscale"]
    assert "c" in matplotlib.rcParams["keymap.back"]


def test_log_scale_applies_everywhere(data):
    from matplotlib.colors import Normalize, SymLogNorm
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP, vmax=3000)
    button = v.buttons["log"]
    assert not v.log and not button.active
    press(v, button)
    assert button.active
    assert v.log and isinstance(v.im.norm, SymLogNorm)
    assert v.axc.get_xscale() == "symlog" and v.axt.get_yscale() == "symlog"
    assert v.axc.get_xlim() == (0, 3000) and v.axt.get_ylim() == (0, 3000)
    assert v.im.get_clim() == (0, 3000)
    scroll(v, v.ax, 100, 1000, +1)   # colour limits still follow
    assert v.im.get_clim() == (0, pytest.approx(2000))
    key(v, "l")                      # toggle back, the button follows
    assert not v.log and isinstance(v.im.norm, Normalize) and not button.active
    assert v.axc.get_xscale() == "linear"
    assert psc.ThrScanViewer(data, SMIN, SMAX, SSTEP, log=True).buttons["log"].active


def test_scroll_on_image_changes_colour_limits_and_panels(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP, vmax=3000)
    scroll(v, v.ax, 100, 1000, +1)
    assert v.vmax == pytest.approx(2000)
    assert v.im.get_clim() == (0, v.vmax)
    assert v.axc.get_xlim() == (0, v.vmax) and v.axt.get_ylim() == (0, v.vmax)
    scroll(v, v.cax, 0.5, 0.5, -1)
    assert v.vmax == pytest.approx(3000)


def test_scroll_on_panels_zooms_shared_axes(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    scroll(v, v.axt, 1000, 100, +1)
    lo, hi = v.ax.get_xlim()
    assert -0.5 < lo < 1000 < hi < NCOL - 0.5
    assert v.axt.get_xlim() == (lo, hi)
    scroll(v, v.axc, 100, 1000, +1)
    lo, hi = v.ax.get_ylim()
    assert SMIN < lo < 1000 < hi < SMAX
    assert v.axc.get_ylim() == (lo, hi)
    for _ in range(10):
        scroll(v, v.axt, 1000, 100, -1)
    assert v.ax.get_xlim() == (-0.5, NCOL - 0.5)


def test_fit_panels_and_reset(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP, vmax=100)
    v.select(row=0, draw=False)
    key(v, "a")
    assert v.axt.get_ylim()[1] > 4000
    key(v, "A")
    assert v.axt.get_ylim() == (0, 100)


def test_descending_scan_is_shown_ascending(data):
    v = psc.ThrScanViewer(data, SMAX, SMIN, -SSTEP)
    assert v.thr[0] == SMIN and v.thr[-1] == SMAX
    np.testing.assert_array_equal(v.data[-1], data[0])
    v.update_row(0, np.full(NCOL, 7), draw=False)
    assert (v.data[-1] == 7).all() and not (v.data[0] == 7).any()
    v.select(threshold=SMAX, draw=False)
    assert v.row == NROW - 1


def test_float_step(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, (SMAX - SMIN) / (NROW - 1))
    assert v.thr[-1] == pytest.approx(SMAX)


def test_wide_scan_curve_is_reduced_to_an_envelope():
    rng = np.random.default_rng(1)
    wide = rng.integers(0, 5000, (5, 40000)).astype(np.int32)
    wide[2, 12345] = 60000
    v = psc.ThrScanViewer(wide, 0, 4, 1)
    v.select(row=2, draw=False)
    xs, ys = v._line_t.get_data()
    assert len(xs) < 4000
    assert ys.max() == 60000 and ys.min() == wide[2].min()
    v.ax.set_xlim(12000, 12700)
    xs, ys = v._line_t.get_data()
    np.testing.assert_array_equal(ys, wide[2])


def test_update_row_and_set_data(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    v.select(channel=3, row=4, draw=False)
    v.update_row(4, np.full(NCOL, 42), draw=False)
    assert v.readout["Counts"] == "42"
    assert v.im.get_array()[4, 0] == 42
    v.set_data(np.zeros_like(data))
    assert not v.im.get_array().any()
    with pytest.raises(ValueError):
        v.set_data(np.zeros((2, 2)))


def test_bad_input():
    with pytest.raises(ValueError):
        psc.ThrScanViewer(np.zeros(10), 0, 9, 1)
    with pytest.raises(ValueError):
        psc.ThrScanViewer(np.zeros((3, 4)), 0, 2, 0)


def test_wrappers_keep_their_signatures(data):
    v = psc.plot_thrscan(data, SMIN, SMAX, SSTEP)
    assert isinstance(v, psc.ThrScanViewer)


def test_histogram_helper():
    h = psc.histogram([0.5, 1.5, 1.7, 10.0], 0, 4, 1)
    np.testing.assert_array_equal(h.values(), [1, 2, 0, 0])
    np.testing.assert_array_equal(h.axes[0].edges, [0, 1, 2, 3, 4])
    h = psc.histogram([3.0], 0, 7, 2)                       # range rounded up to whole bins
    np.testing.assert_array_equal(h.axes[0].edges, [0, 2, 4, 6, 8])
    fig, ax = plt.subplots()
    patch = psc.plot_histogram(ax, h, label="x")
    assert ax.get_legend_handles_labels()[1] == ["x"] and patch.get_data().values.sum() == 1


def test_fit_curve_in_channel_panel(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    assert v._line_c.get_marker() == "o" and v._line_c.get_linestyle() == "None"
    assert list(v.readout) == ["Channel", "Module / channel", "Threshold", "Counts"]      # no fit: no fit rows
    params = np.zeros(NCOL, dtype=[("flex", "f8"), ("noise", "f8"), ("lo", "f8"), ("hi", "f8")])
    params[5] = (1050.0, 30.0, 900.0, 1200.0)
    model = lambda th, p: 1000.0 * (th >= p["flex"])
    v.set_fit(params, model)
    v.select(channel=5, draw=False)
    counts, thr = v._line_fit.get_data()
    assert thr[0] == 900 and thr[-1] == 1200 and len(thr) == 121       # step/4 grid over the fitted range only
    np.testing.assert_array_equal(counts, model(thr, params[5]))
    v.select(channel=6, draw=False)
    assert len(v._line_fit.get_xdata()) == 0
    with pytest.raises(ValueError):
        v.set_fit(params[:10], model)
    with pytest.raises(ValueError):
        v.set_fit(np.zeros(NCOL, dtype=[("flex", "f8")]), model)


def test_channels_without_fit_are_marked_and_stepped_through(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    key(v, "n")                                             # no fit attached: nothing happens
    assert v.channel == NCOL // 2
    params = np.zeros(NCOL, dtype=[("flex", "f8"), ("lo", "f8"), ("hi", "f8")])
    params["flex"], params["lo"], params["hi"] = 1050.0, 900.0, 1200.0
    nofit = [3, 4, 700, 1280 + 9]
    params["flex"][nofit + [2000]] = 0
    masked = np.zeros(NCOL, dtype=bool)
    masked[2000] = True                                     # left out on purpose: not a failed fit
    model = lambda th, p: 1000.0 * (th >= p["flex"])
    v.set_fit(params, model, masked=masked)
    ticks = sorted(seg[0][0] for seg in v._ticks.get_segments())
    assert ticks == nofit and all(seg[1][1] == 1.0 for seg in v._ticks.get_segments())
    # the masked channel has a tick of its own, in another colour
    assert [seg[0][0] for seg in v._mask_ticks.get_segments()] == [2000]
    assert not np.allclose(v._mask_ticks.get_colors(), v._ticks.get_colors())

    # n and N go one channel without a fit at a time, around the ends
    v.select(channel=0, draw=False)
    visited = []
    for _ in range(5):
        key(v, "n")
        visited.append(v.channel)
    assert visited == nofit + [3]
    key(v, "N")
    assert v.channel == nofit[-1]
    assert v.readout["flex"] == "no fit" and v.steppers["nofit"].text.get_text() == "No fit (4)"
    v.select(channel=2000, draw=False)
    assert v.readout["flex"] == "masked"

    # m and M: the same channel of the next and previous module, around the ends
    v.select(channel=100, row=7, draw=False)
    key(v, "m")
    assert v.channel == 1380 and v.row == 7
    key(v, "m")
    assert v.channel == 100
    key(v, "M")
    assert v.channel == 1380

    # a jump out of a zoomed view takes the view along, at the same width
    v.ax.set_xlim(0, 200)
    v.select(channel=4, draw=False)
    key(v, "n")
    lo, hi = v.ax.get_xlim()
    assert v.channel == 700 and lo <= 700 <= hi and hi - lo == 200
    key(v, "n")
    lo, hi = v.ax.get_xlim()
    assert v.channel == 1289 and lo <= 1289 <= hi and hi - lo == 200

    # attaching other results replaces the marks
    params["flex"][3] = 1000.0
    v.set_fit(params, model)
    assert sorted(seg[0][0] for seg in v._ticks.get_segments()) == [4, 700, 1289, 2000]
    assert len(v._mask_ticks.get_segments()) == 0


def test_snap_to_fit(data):
    plain = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    key(plain, "F")                      # nothing to snap to without a fit
    assert "snap" not in plain.buttons and plain.snap_to_fit() is False

    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    params = np.zeros(NCOL, dtype=[("flex", "f8"), ("lo", "f8"), ("hi", "f8")])
    params["flex"], params["lo"], params["hi"] = 1050.0, 1000.0, 1100.0
    params["flex"][3] = 0
    v.set_fit(params, lambda th, p: 200.0 + 3.0 * (np.asarray(th) - 1000.0))       # 200 to 500 counts
    assert list(v.buttons)[-1] == "snap" and v.buttons["snap"].text.get_text() == "Snap to fit"
    full = v.ax.get_ylim(), v.axc.get_xlim()

    v.select(channel=3, draw=False)      # a channel without a fit: nothing happens
    press(v, v.buttons["snap"])
    assert (v.ax.get_ylim(), v.axc.get_xlim()) == full and v.axt.get_ylim() == full[1]

    v.select(channel=5, draw=False)
    press(v, v.buttons["snap"])
    # the scan range of the fit with a margin, on the channel panel and (shared) on the image
    assert v.axc.get_ylim() == v.ax.get_ylim() == pytest.approx((992, 1108))
    # the counts of the curve and of the points in that range, with a margin
    inside = (v.thr >= 1000) & (v.thr <= 1100)
    lo = min(200.0, v.data[inside, 5].min())
    hi = max(500.0, v.data[inside, 5].max())
    x0, x1 = v.axc.get_xlim()
    assert x0 == pytest.approx(lo - 0.08 * (hi - lo)) and x1 == pytest.approx(hi + 0.08 * (hi - lo))
    assert v.axt.get_ylim() == (x0, x1)                   # the step panel has the same counts
    # and so have the colours, from zero at the lowest
    assert v.im.get_clim() == (max(x0, 0.0), x1) == (v.vmin, v.vmax) and v.cbar.mappable is v.im
    # snapping again, on another channel, keeps the way back to the limits from before the first
    v.select(channel=6, draw=False)
    press(v, v.buttons["snap"])
    press(v, v.buttons["reset"])
    assert v.im.get_clim() == full[1] == v.axc.get_xlim() == v.axt.get_ylim()
    key(v, "A")                                           # nothing more to go back to
    assert v.im.get_clim() == full[1]
    v.select(channel=5, draw=False)
    press(v, v.buttons["snap"])
    x0, x1 = v.axc.get_xlim()
    assert v.ax.get_xlim() == (-0.5, NCOL - 0.5)          # the channels are not touched
    assert not v.buttons["snap"].active                   # it acts, it is not a switch

    # the key does the same, on a log scale too; the fit range is kept inside the scan
    v.set_log(True)
    params["lo"], params["hi"] = SMIN, 1100.0
    v.set_fit(params, lambda th, p: 200.0 + 3.0 * np.abs(np.asarray(th) - 1000.0))
    key(v, "F")
    assert v.ax.get_ylim()[0] == v._yfull[0] and v.ax.get_ylim()[1] > 1100
    x0, x1 = v.axc.get_xlim()
    assert 0 < x0 < v.data[v.thr <= 1100, 5].min() + 1 and x1 > 200 and v.axt.get_ylim() == (x0, x1)
    assert len([b for b in v._buttons if b is v.buttons["snap"]]) == 1


# ------------------------------------------------ side bar, layout
FIT_DTYPE = [("flex", "f8"), ("noise", "f8"), ("cs", "f8"), ("lo", "f8"), ("hi", "f8")]


def fitted_viewer(data):
    """A viewer with a flat model of 1000 counts fitted from 900 to 1200 on
    every channel but three; channel 7 is far off in flex."""
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    params = np.zeros(NCOL, dtype=FIT_DTYPE)
    rng = np.random.default_rng(1)
    params["flex"], params["noise"] = rng.normal(1050, 5, NCOL), rng.normal(30, 1, NCOL)
    params["cs"], params["lo"], params["hi"] = 0.00025, 900.0, 1200.0
    params["flex"][7] = 5000.0
    params["flex"][[3, 4, 2000]] = 0
    v.set_fit(params, lambda th, p: np.full(len(th), 1000.0))
    return v, params


def test_readout_has_every_parameter_of_the_fit(data):
    v, params = fitted_viewer(data)
    params["flex"][5], params["noise"][5] = 1050.25, 30.0
    v.select(channel=1285, row=2, draw=False)
    assert list(v.readout) == ["Channel", "Module / channel", "Threshold", "Counts", "flex", "noise", "cs", "range"]
    assert v.readout["Module / channel"] == "1 / 5"
    v.select(channel=5, draw=False)
    fit = {name: v.readout[name] for name in ("flex", "noise", "cs", "range")}
    assert fit == {"flex": "1050.2", "noise": "30", "cs": "0.00025", "range": "900 – 1200"}
    assert v._heads["Fit"].get_visible()

    v.select(channel=3, draw=False)                       # no fit: said once, in red, the rest empty
    fit = [v.readout[name] for name in ("flex", "noise", "cs", "range")]
    assert fit == ["no fit", "–", "–", "–"]
    assert v._fit_rows[0].value.get_color() == psc._RED != v._fit_rows[1].value.get_color()
    v.select(channel=5, draw=False)
    assert v._fit_rows[0].value.get_color() == psc._TEXT

    other = np.zeros(NCOL, dtype=[("flex", "f8"), ("lo", "f8"), ("hi", "f8")])     # other fields: other rows
    v.set_fit(other, lambda th, p: np.zeros(len(th)))
    assert list(v.readout)[4:] == ["flex", "range"]
    assert all(row.value in v._blit.artists for row in v._fit_rows)


def test_buttons_do_what_the_keys_do(data):
    v, params = fitted_viewer(data)
    v.select(channel=100, row=0, draw=False)
    press(v, v.buttons["fit"])
    assert v.axt.get_ylim()[1] > 4000
    press(v, v.buttons["reset"])
    assert v.axt.get_ylim() == (0, v.vmax)
    nofit, module = v.steppers["nofit"], v.steppers["module"]
    press(v, nofit.forward)
    assert v.channel == 2000
    press(v, nofit.back)
    assert v.channel == 4
    press(v, module.forward)
    assert v.channel == 1284 and module.text.get_text() == "Module 1"
    press(v, module.back)
    assert v.channel == 4 and module.text.get_text() == "Module 0"

    # the button under the mouse is lit; without channels to step through there is nothing to press
    cv = v.fig.canvas
    x, y = v.fig.dpi_scale_trans.transform(v.buttons["fit"].patch.get_bbox().get_points().mean(axis=0))
    cv.callbacks.process("motion_notify_event", MouseEvent("motion_notify_event", cv, x, y))
    assert v.buttons["fit"].hover and not v.buttons["log"].hover
    cv.callbacks.process("motion_notify_event", MouseEvent("motion_notify_event", cv, 1, 1))
    assert not v.buttons["fit"].hover
    plain = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    assert not plain.steppers["nofit"].back.enabled
    press(plain, plain.steppers["nofit"].forward)
    assert plain.channel == NCOL // 2


def test_drag_moves_the_selection(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    cv = v.fig.canvas

    def mouse(name, xd, yd, **kw):
        x, y = v.ax.transData.transform((xd, yd))
        cv.callbacks.process(name, MouseEvent(name, cv, x, y, **kw))

    mouse("motion_notify_event", 300, 1000)               # not pressed: the selection stays
    assert v.channel == NCOL // 2
    mouse("button_press_event", 100, 900, button=MouseButton.LEFT)
    mouse("motion_notify_event", 300, 1000)
    assert (v.channel, v.thr[v.row]) == (300, 1000)
    mouse("button_release_event", 300, 1000, button=MouseButton.LEFT)
    mouse("motion_notify_event", 500, 1100)
    assert v.channel == 300


def test_events_wait_for_one_frame(data):
    """Handling an event does not draw: the frame comes when the pending
    events are done. A call from a script draws at once."""
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    frames = []
    v._blit._render = lambda chrome: frames.append(chrome)
    for _ in range(30):
        key(v, "right")
    assert v.channel == NCOL // 2 + 30 and frames == [] and v._blit._pending == "live"
    v._blit._render_pending()
    assert frames == [False] and v._blit._pending is None
    v.select(channel=7)
    assert frames == [False, False]


def test_fit_leaves_the_panels_as_they_are(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    height = v.ax.get_position().height
    v, params = fitted_viewer(data)
    v.set_fit(params, lambda th, p: np.zeros(len(th)))            # attached again
    assert len(v.fig.axes) == 4 and v.ax.get_position().height == pytest.approx(height)
    # the ticks of the channels without a fit and those of the masked channels, once each
    assert len(v.ax.collections) == 2


def test_layout_follows_the_figure_size(data):
    v, params = fitted_viewer(data)

    def inches(ax):
        W, H = v.fig.get_size_inches()
        box = ax.get_position()
        return box.x0 * W, box.y0 * H, box.width * W, box.height * H

    def side():
        """Lowest of the rows and buttons of the side bar, top of the colour bar; inches."""
        low = min([row.value.get_position()[1] for row in v._rows + v._fit_rows]
                  + [b.patch.get_y() for b in v._buttons])
        x, y, w, h = inches(v.cax)
        return low, y + h

    wide = inches(v.ax)
    assert inches(v.axc)[0] > psc.SIDE_WIDTH and wide[0] == pytest.approx(sum(inches(v.axc)[::2]))
    low, bar = side()
    assert low > bar                                              # the side bar ends above its colour bar
    v.fig.set_size_inches(8, 6)
    v._layout()
    small = inches(v.ax)
    assert small[2] < wide[2] and small[3] < wide[3]
    assert inches(v.axc)[0] == pytest.approx(psc.SIDE_WIDTH + 1.0)   # the side bar keeps its width
    assert sum(small[::2]) == pytest.approx(8 - 0.8)                 # and the image goes to the right margin
    low, bar = side()
    assert low > bar                                              # rows closer together, still above the bar


def test_long_title_stays_in_the_side_bar(data):
    name = "Cu_standard_highgain_8048eV_150V_exptime0.5s_a_very_long_run_name  index 3"
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP, title=f"Step 1 of 5, threshold: threshold scan with trimbits 0\n{name}\n"
                                                         + "x" * 80)
    v.fig.canvas.draw()
    right = v._side.get_window_extent().x1
    for text in (v._title, v._subtitle):
        assert text.get_window_extent().x1 < right
    assert v._title.get_text() == "Step 1 of 5, threshold:\nthreshold scan with trimbits 0"
    lines = v._subtitle.get_text().split("\n")
    assert len(lines) > 3 and "".join(lines).replace(" ", "") == (name + "x" * 80).replace(" ", "")   # nothing lost
    assert lines[0].endswith("_")                                 # a file name breaks after a separator
    assert min(row.value.get_position()[1] for row in v._rows) < v._subtitle.get_window_extent().y0 / v.fig.dpi


def test_chosen_values(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP, ylabel="Trimbit")
    chosen = np.full(NCOL, 1000.0)
    chosen[7] = 1100
    target = np.full(NCOL, 2500.0)
    target[7] = 2000
    v.set_chosen(chosen, target=target, cut=target - np.sqrt(target))
    v.select(channel=7, row=0, draw=False)
    r = v._row_of(1100)
    assert v.readout["Target counts"] == "2000" and v.readout["Chosen trimbit"] == "1100"
    assert v.readout["Chosen at counts"] == psc._number(2000 - np.sqrt(2000))
    assert list(v._chosen_h.get_ydata()) == [1100, 1100]
    assert list(v._chosen_v) == ["cut"]          # the target counts are in the readout only
    assert list(v._chosen_v["cut"].get_xdata()) == [2000 - np.sqrt(2000)] * 2
    assert [list(d) for d in v._chosen_point.get_data()] == [[data[r, 7]], [1100]]
    assert [list(d) for d in v._chosen_ring.get_data()] == [[7], [1100]]
    np.testing.assert_array_equal(v._chosen_trace.get_ydata(), chosen)
    v.select(channel=8, draw=False)
    assert v.readout["Target counts"] == "2500" and list(v._chosen_ring.get_ydata()) == [1000]

    # the values on the image are off until the key or the button asks for them
    assert not v.show_chosen and not v.buttons["chosen"].active
    assert not v._chosen_trace.get_visible() and not v._chosen_ring.get_visible()
    assert v._chosen_h.get_visible()
    key(v, "t")
    assert v._chosen_trace.get_visible() and v._chosen_ring.get_visible() and v.buttons["chosen"].active
    press(v, v.buttons["chosen"])
    assert not v._chosen_trace.get_visible() and not v.show_chosen

    # again with other values and without the counts: nothing is left behind
    nlines = len(v.ax.lines), len(v.axc.lines)
    v.set_chosen(chosen + 10)
    assert (len(v.ax.lines), len(v.axc.lines)) == (nlines[0], nlines[1] - 1)
    assert list(v.readout)[-1] == "Chosen trimbit" and "Target counts" not in v.readout
    assert len([b for b in v._buttons if b is v.buttons["chosen"]]) == 1
    with pytest.raises(ValueError, match="channels"):
        v.set_chosen(chosen[:5])
    plain = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    key(plain, "t")                      # nothing to show
    assert "chosen" not in plain.buttons


def test_inflection_points_on_the_image(data):
    plain = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP)
    key(plain, "i")                      # nothing to show without a fit
    assert "flex" not in plain.buttons
    v, params = fitted_viewer(data)
    trace = v._flex_trace
    assert not v.show_flex and not trace.get_visible() and not v.buttons["flex"].active
    y = trace.get_ydata()
    assert np.isnan(y[[3, 4, 2000]]).all() and y[5] == params["flex"][5]
    press(v, v.buttons["flex"])
    assert v.show_flex and trace.get_visible() and v.buttons["flex"].active
    key(v, "i")
    assert not trace.get_visible() and not v.buttons["flex"].active

    # another fit: one trace and one button, shown as the last was
    v.set_show_flex(True)
    nlines = len(v.ax.lines)
    v.set_fit(params, lambda th, p: np.zeros(len(th)))
    assert len(v.ax.lines) == nlines and v._flex_trace.get_visible()
    assert len([b for b in v._buttons if b is v.buttons["flex"]]) == 1


def test_reached_values_and_module_levels(data):
    v = psc.ThrScanViewer(data, SMIN, SMAX, SSTEP, ylabel="Vtrim (DAC)")
    values = np.full(NCOL, 1100.0)
    values[[5, 6, 1300]] = 950                       # below the level of their module
    values[[8, 2000]] = SMAX                         # never reach their target
    never = values == SMAX
    masked = np.zeros(NCOL, dtype=bool)
    masked[[9, 6]] = True
    target = np.full(NCOL, 2500.0)
    v.set_reached(values, [1000, 1050], target=target, never=never, masked=masked)
    ok, below, bars = v._reached_marks
    assert list(below.get_xdata()) == [5, 1300] and list(bars.get_xdata()) == [8, 2000]
    assert len(ok.get_xdata()) == NCOL - 6           # the masked channels are not drawn
    assert [seg[0][0] for seg in v._mask_ticks.get_segments()] == list(np.flatnonzero(masked))   # but marked
    segments = v._level_lines.get_segments()
    assert [list(s[:, 0]) for s in segments] == [[-0.5, 1279.5], [1279.5, 2559.5]]
    assert [s[0, 1] for s in segments] == [1000, 1050]

    v.select(channel=5, row=0, draw=False)
    r = v._row_of(950)
    assert v.readout["Target counts"] == "2500" and v.readout["Reaches target at"] == "950"
    assert v.readout["Module vtrim"] == "1000"
    assert v.readout["Below module vtrim"] == "1 channels" and v.readout["Never reach target"] == "1 channels"
    assert list(v._level_h.get_ydata()) == [1000, 1000]
    assert list(v._reached_v.get_xdata()) == [2500, 2500]
    assert [list(d) for d in v._reached_point.get_data()] == [[data[r, 5]], [950]]
    assert [list(d) for d in v._reached_ring.get_data()] == [[5], [950]]
    v.select(channel=2000, draw=False)
    assert v.readout["Reaches target at"] == "never" and v.readout["Module vtrim"] == "1050"
    v.select(channel=9, draw=False)
    assert v.readout["Reaches target at"] == "masked" and len(v._reached_ring.get_xdata()) == 0

    # the keys and the buttons hide the two on the image, one by one
    assert v.buttons["reached"].active and v.buttons["levels"].active
    key(v, "t")
    assert not any(m.get_visible() for m in v._reached_marks) and not v._reached_ring.get_visible()
    assert v._level_lines.get_visible() and v._reached_point.get_visible() and not v.buttons["reached"].active
    key(v, "T")
    assert not v._level_lines.get_visible() and not v.buttons["levels"].active
    press(v, v.buttons["reached"])
    press(v, v.buttons["levels"])
    assert v.show_reached and v.show_levels and ok.get_visible() and v._level_lines.get_visible()

    # again: nothing is left behind
    count = len(v.ax.lines), len(v.ax.collections), len(v.axc.lines), len(v._buttons)
    v.set_reached(values, [1000, 1050])
    assert (len(v.ax.lines), len(v.ax.collections), len(v.axc.lines), len(v._buttons)) == count
    assert "Target counts" not in v.readout and not v._reached_v.get_visible()
    with pytest.raises(ValueError, match="blocks"):
        v.set_reached(values, [1000])
    with pytest.raises(ValueError, match="channels"):
        v.set_reached(values[:5], [1000, 1050])
