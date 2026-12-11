"""Interactive viewer for Mythen3 threshold scans.

A scan is a 2D array with one row per scan step (threshold, vtrim, trimbit
value, ...) and one column per channel. Channels come in blocks of 1280, one
block per counter and module.

    v = plot_thrscan(data, smin, smax, sstep)

The side bar on the left has the readout of the selected channel and step,
the buttons (each with its key) and the colour bar. Mouse and keyboard:

    click or drag     select the channel and step under the cursor (any panel)
    arrow keys        move the selection by one channel or one step
    shift + arrows    move by ten
    m / M             the same channel of the next / previous module
    n / N             the next / previous channel without a fit (after set_fit)
    scroll on image   change the upper colour limit (up: more contrast)
    scroll on panel   zoom the channel or threshold range about the cursor
    a / A             fit the side panels to the selected curves / back to the colour limits
    l                 counts on a log scale (image, side panels and colour bar)
    t                 show or hide the chosen values on the image (after set_chosen),
                      or where the channels reach their target (after set_reached)
    T                 show or hide the value chosen for each module (after set_reached)
    i                 show or hide the inflection points on the image (after set_fit)
    F                 snap the channel panel to the fit of the selected channel (after set_fit)
    toolbar           pan and zoom as usual, all panels follow

After ``set_fit`` the channel panel also draws the fitted curve of the
selected channel over the threshold range the fit used, the side bar lists
every parameter of its fit, and the channels without a fit have a red tick
on the top edge of the image; the masked channels have a cyan one. The F key and the button "Snap to fit" zoom
the channel panel to the fitted curve of the selected channel: the range of
the scan the fit used and the counts in it, with a margin (the image follows
in the scan range, its colours and the step panel in the counts; the home
button of the toolbar goes back in the scan range, "Reset range" in the
counts). The i key and
a button of the side bar draw
the inflection point (flex) of every fitted channel on the image as a white
trace. The fit of another kind of scan can name another field for that, as
the fit of a trimbit scan does with the trimbit at which it crosses the
target.

After ``set_chosen`` (the trimbit of every channel in a trimbit scan) the t
key and a button of the side bar draw the chosen scan value of every channel
on the image as a white trace, with a ring on the one of the selected
channel. The channel panel has a line at the chosen value with a ring on the
point measured there, and a dotted line at the counts the choice was made at.

After ``set_reached`` (the vtrim scan) the image has the scan value at which
every channel reaches its target as white dots, in red where that is below
the value chosen for its module or where the channel never reaches it, and
the value chosen for each module as a line across it. The channel panel has
both for the selected channel and a dotted line at its target counts.

The panels are laid out in inches and follow the size of the window.

The arrow keys and l, k, L are taken away from matplotlib's default key
bindings when the first viewer is created (c, v and backspace still step
through the zoom history).

The viewer can be filled while a scan is running::

    v = ThrScanViewer(np.zeros((nsteps, nchan)), smin, smax, sstep)
    for i, row in enumerate(acquire()):
        v.update_row(i, row)
"""

import re
from contextlib import contextmanager

import numpy as np
import boost_histogram as bh
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backend_bases import MouseButton
from matplotlib.backend_tools import Cursors
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

BLOCK = 1280  # channels per counter and module
SIDE_WIDTH = 2.6                             # inches, the side bar
FIGSIZE = (11.5, 8)

# colours of the figure
_BG, _PANEL, _TEXT, _MUTED, _FAINT, _EDGE = "#f4f5f7", "#ffffff", "#1b2230", "#6c7686", "#b4bbc6", "#d3d8e0"
_ACCENT, _ON_ACCENT, _HOVER, _BUTTON_EDGE, _TRACK = "#2563eb", "#ffffff", "#e4ecfd", "#c8cfda", "#e9ecf1"
_RED = "#e5484d"
_MASKED = "#22d3ee"      # the ticks of the masked channels; those of the channels without a fit are red
_CURSOR = dict(color=_RED, lw=0.9, alpha=0.9)
_CURVE = dict(color=_ACCENT, lw=0.9)
_POINTS = dict(color=_ACCENT, linestyle="none", marker="o", markersize=2.6, markeredgewidth=0)
_FIT = dict(color="#f08c00", lw=1.4)
SNAP_MARGIN = 0.08       # margin around the fit that "Snap to fit" leaves, as a fraction of its range
_CHOSEN = "#f08c00"
_TRACE = dict(color="white", alpha=0.5, linestyle="none", marker="o", markersize=1.6,     # the image shows through
              markeredgewidth=0)
_RING = dict(linestyle="none", marker="o", markersize=9, markerfacecolor="none", markeredgecolor=_CHOSEN,
             markeredgewidth=1.6)
_ROUND = "round,pad=0,rounding_size=0.07"


def _font():
    """A plain sans serif the machine has."""
    have = set(font_manager.get_font_names())
    return next((name for name in ("Inter", "Arial", "Liberation Sans") if name in have), "DejaVu Sans")


class _Blit:
    """Redraw the animated artists on top of the cached figure, in two
    layers: the chrome (the buttons, which change on a click or under the
    mouse) and over it the live artists, which follow the selection.

    Putting a frame on the screen is what takes the time (40 to 60 ms with
    Tk), so inside ``events()`` an update only notes that the figure changed
    and one frame is drawn when the pending events are handled: a held arrow
    key skips frames instead of running behind."""

    def __init__(self, canvas, chrome, artists):
        self.canvas = canvas
        self.chrome = list(chrome)
        self.artists = list(artists)
        self._bg = self._bg_chrome = None
        self._defer = 0
        self._pending = None            # None, "live" or "chrome"
        self._timer = canvas.new_timer(interval=1)
        self._timer.single_shot = True
        self._timer.add_callback(self._render_pending)
        for a in self.chrome + self.artists:
            a.set_animated(True)
        canvas.mpl_connect("draw_event", self._on_draw)

    def _draw(self, artists):
        fig = self.canvas.figure
        for a in artists:
            fig.draw_artist(a)

    def _compose(self):
        self._draw(self.chrome)
        self._bg_chrome = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
        self._draw(self.artists)

    def _on_draw(self, event):
        # A full draw just finished without the animated artists. Cache the
        # result and paint them on top so they show in the final image.
        self._bg = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
        self._compose()

    @contextmanager
    def events(self):
        """While a GUI event is handled: updates wait for the next frame."""
        self._defer += 1
        try:
            yield
        finally:
            self._defer -= 1

    def update(self, chrome=False):
        """Show the animated artists as they are now; ``chrome`` if those of
        the lower layer changed too."""
        if self._bg is None or not self.canvas.supports_blit:
            self.canvas.draw_idle()
        elif self._defer:
            if self._pending is None:
                self._timer.start()
            self._pending = "chrome" if chrome or self._pending == "chrome" else "live"
        else:
            self._render(chrome)
            self.canvas.flush_events()

    def _render_pending(self):
        pending, self._pending = self._pending, None
        if pending is not None and self._bg is not None:
            self._render(pending == "chrome")

    def _render(self, chrome):
        canvas = self.canvas
        if chrome:
            canvas.restore_region(self._bg)
            self._compose()
        else:
            canvas.restore_region(self._bg_chrome)
            self._draw(self.artists)
        canvas.blit(canvas.figure.bbox)


class _Button:
    """A rounded button drawn on the figure, placed in inches from the lower
    left corner. ``flat`` buttons have a face only when active or under the
    mouse; ``hint`` is the key that does the same, shown on the right."""

    def __init__(self, viewer, label, action, hint=None, flat=False, size=9):
        fig = viewer.fig
        self.viewer, self.action, self.flat = viewer, action, flat
        self.active = self.hover = False
        self.enabled = True
        self.patch = FancyBboxPatch((0, 0), 1, 1, boxstyle=_ROUND, transform=fig.dpi_scale_trans, lw=0.8)
        fig.add_artist(self.patch)
        text = dict(transform=fig.dpi_scale_trans, va="center_baseline", fontfamily=viewer.font)
        self.text = fig.text(0, 0, label, fontsize=size, ha="center" if flat else "left", **text)
        self.hint = fig.text(0, 0, hint, fontsize=7, ha="right", **text) if hint else None
        self.artists = [a for a in (self.patch, self.text, self.hint) if a is not None]
        self.restyle()

    def place(self, x, y, w, h):
        self.patch.set_bounds(x, y, w, h)
        self.text.set_position((x + w / 2 if self.flat else x + 0.14, y + h / 2))
        if self.hint:
            self.hint.set_position((x + w - 0.14, y + h / 2))

    def hit(self, event):
        return self.enabled and self.patch.contains(event)[0]

    def restyle(self):
        face, edge = ("none", "none") if self.flat else (_PANEL, _BUTTON_EDGE)
        text, hint = _TEXT, _MUTED
        if not self.enabled:
            text = hint = _FAINT
        elif self.active:
            face = edge = _ACCENT
            text = hint = _ON_ACCENT
        elif self.hover:
            face = _HOVER
        self.patch.set(facecolor=face, edgecolor=edge)
        self.text.set_color(text)
        if self.hint:
            self.hint.set_color(hint)


class _Stepper:
    """‹ text › : a button either side of a text that says where one is."""

    def __init__(self, viewer, back, forward):
        fig = viewer.fig
        self.track = FancyBboxPatch((0, 0), 1, 1, boxstyle=_ROUND, transform=fig.dpi_scale_trans, lw=0.8,
                                    facecolor=_TRACK, edgecolor=_BUTTON_EDGE)
        fig.add_artist(self.track)
        self.back = _Button(viewer, "‹", back, flat=True, size=13)
        self.forward = _Button(viewer, "›", forward, flat=True, size=13)
        self.buttons = [self.back, self.forward]
        self.text = fig.text(0, 0, "", transform=fig.dpi_scale_trans, ha="center", va="center_baseline",
                             fontsize=9, fontfamily=viewer.font)

    def place(self, x, y, w, h):
        self.track.set_bounds(x, y, w, h)
        self.back.place(x, y, h, h)
        self.forward.place(x + w - h, y, h, h)
        self.text.set_position((x + w / 2, y + h / 2))

    def set(self, text, enabled=True):
        self.text.set_text(text)
        self.text.set_color(_TEXT if enabled else _FAINT)
        for b in self.buttons:
            b.enabled = enabled
            b.restyle()


class _Row:
    """A line of the readout: the name on the left, the value on the right."""

    def __init__(self, viewer, name):
        fig = viewer.fig
        text = dict(transform=fig.dpi_scale_trans, va="center_baseline", fontfamily=viewer.font)
        self.name = name
        self.label = fig.text(0, 0, name, color=_MUTED, fontsize=8.5, **text)
        self.value = fig.text(0, 0, "", color=_TEXT, fontsize=9.5, fontweight="bold", ha="right", **text)

    def place(self, x0, x1, y):
        self.label.set_position((x0, y))
        self.value.set_position((x1, y))

    def remove(self):
        self.label.remove()
        self.value.remove()


def _number(value):
    """A count or a fit parameter as text."""
    value = float(value)
    return str(int(value)) if value.is_integer() and abs(value) < 1e15 else f"{value:.5g}"


def _ascending(data, thr):
    """Return data and thresholds ordered by increasing threshold."""
    if len(thr) > 1 and thr[1] < thr[0]:
        return data[::-1], thr[::-1], True
    return data, thr, False


_TAKEN_KEYS = (("left", "keymap.back"), ("right", "keymap.forward"),
               ("l", "keymap.yscale"), ("k", "keymap.xscale"), ("L", "keymap.xscale"))


def _free_keys():
    """Unbind the keys the viewer uses from matplotlib's defaults."""
    for key, name in _TAKEN_KEYS:
        keys = matplotlib.rcParams[name]
        if key in keys:
            matplotlib.rcParams[name] = [k for k in keys if k != key]


class ThrScanViewer:
    """Scan image with a per-channel and a per-step panel.

    Parameters
    ----------
    data : (nsteps, nchannels) array
        One row per scan step. The viewer keeps its own copy.
    smin, smax, sstep : number
        Scan range as passed to ``scan``. The step values are derived from
        ``smin``, ``sstep`` and the number of rows, so ``smax`` only documents
        the call. A negative ``sstep`` is shown with the axis ascending.
    vmax : number, optional
        Upper colour limit. Default: the 99th percentile of the data.
    cmap : str
        Colour map, a sequential one. Default ``viridis``.
    block : int
        Channels per block; thin separators are drawn between blocks.
    ylabel : str
        Name of the scanned quantity for the axis and readout.
    title : str, optional
        Title, at the top of the side bar; lines after the first are set
        smaller.
    log : bool
        Start with counts on a log scale.
    """

    def __init__(self, data, smin, smax, sstep, *, vmax=None, cmap="viridis",
                 block=BLOCK, figsize=FIGSIZE, ylabel="Threshold", title=None,
                 log=False):
        data = np.asarray(data)
        if data.ndim != 2:
            raise ValueError(f"expected a 2D array (steps, channels), got shape {data.shape}")
        if sstep == 0:
            raise ValueError("sstep must be non-zero")
        nrow, ncol = data.shape
        thr = float(smin) + float(sstep) * np.arange(nrow)
        data, thr, self._flip = _ascending(data, thr)
        self.data = np.array(data)
        self.thr = thr
        self.step = abs(float(sstep))
        self.nrow, self.ncol = nrow, ncol
        self.chans = np.arange(ncol)
        self.ylabel = ylabel
        self.block = int(block)
        self.channel = ncol // 2
        self.row = nrow // 2
        self.vmin = 0.0
        self._clim_home = None       # colour limits from before "Snap to fit", which "Reset range" goes back to
        self.vmax = float(vmax) if vmax is not None else self._default_vmax()
        self.log = False
        self._fit = None
        self._fit_model = None
        self._masked = np.zeros(ncol, dtype=bool)
        self._nofit = np.array([], dtype=int)      # channels without a fit, in order
        self._ticks = None
        self._mask_ticks = None                    # ticks of the masked channels
        self._flex_trace = None                    # the inflection points on the image
        self.show_flex = False
        self._fit_rows = []                        # readout of the fit of the selected channel
        self._chosen = None                        # scan value chosen for every channel
        self._chosen_target = self._chosen_cut = None
        self._chosen_trace = None                  # the chosen values on the image
        self._chosen_lines = []                    # what follows the selected channel
        self._chosen_rows = []
        self.show_chosen = False
        self._reached = None                       # scan value at which every channel reaches its target
        self._reached_static, self._reached_lines, self._reached_rows = [], [], []
        self.show_reached = self.show_levels = True
        self._hover = None                         # the button under the mouse
        self._dragging = False
        if self.vmax <= self.vmin:
            raise ValueError("vmax must be positive")

        _free_keys()
        self._build(cmap, block, figsize, title)
        if log:
            self.set_log(True)
        self._refresh_selection()
        self.fig.canvas.draw()

    # ------------------------------------------------------------ building
    def _default_vmax(self):
        if self.data.size == 0:
            return 1.0
        v = float(np.percentile(self.data, 99))
        if v <= 0:
            v = float(self.data.max())
        return max(v, 1.0)

    def _style(self, ax):
        ax.set_facecolor(_PANEL)
        for spine in ax.spines.values():
            spine.set(color=_EDGE, linewidth=0.8)
        ax.tick_params(which="both", colors=_MUTED, labelsize=8, length=3, width=0.6, labelfontfamily=self.font)
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set(color=_MUTED, fontsize=8.5, fontfamily=self.font)

    def _build(self, cmap, block, figsize, title):
        self.font = _font()
        fig = self.fig = plt.figure(figsize=figsize, facecolor=_BG)
        ax = self.ax = fig.add_axes([0.5, 0.4, 0.4, 0.4])                 # all placed by _layout
        axc = self.axc = fig.add_axes([0.3, 0.4, 0.2, 0.4], sharey=ax)    # counts vs step, one channel
        axt = self.axt = fig.add_axes([0.5, 0.1, 0.4, 0.3], sharex=ax)    # counts vs channel, one step
        cax = self.cax = fig.add_axes([0.05, 0.1, 0.2, 0.02])

        half = self.step / 2
        self._xfull = (-0.5, self.ncol - 0.5)
        self._yfull = (self.thr[0] - half, self.thr[-1] + half)
        self.im = ax.imshow(self.data, aspect="auto", origin="lower", cmap=cmap,
                            extent=self._xfull + self._yfull,
                            vmin=self.vmin, vmax=self.vmax)
        for b in range(block, self.ncol, block):
            ax.axvline(b - 0.5, color="w", lw=0.5, alpha=0.4)
        for a in (ax, axc, axt):
            self._style(a)
        ax.tick_params(labelbottom=False, labelleft=False, length=0)
        for a in (axc, axt):
            a.grid(True, color=_EDGE, lw=0.5, alpha=0.6)
        axc.set_xlabel("Counts")
        axc.set_ylabel(self.ylabel)
        axt.yaxis.tick_right()
        axt.yaxis.set_label_position("right")
        axt.set_xlabel("Channel")
        axt.set_ylabel("Counts")

        self.cbar = fig.colorbar(self.im, cax=cax, orientation="horizontal")
        self.cbar.set_label("Counts")
        self.cbar.outline.set(edgecolor=_EDGE, linewidth=0.8)
        self._style(cax)
        cax.tick_params(labelsize=7.5)

        y0 = self.thr[self.row]
        (self._line_c,) = axc.plot([], [], **_POINTS)
        (self._line_fit,) = axc.plot([], [], **_FIT)
        (self._line_t,) = axt.plot([], [], **_CURVE)
        self._vline = ax.axvline(self.channel, **_CURSOR)
        self._hline = ax.axhline(y0, **_CURSOR)
        self._mark_c = axc.axhline(y0, **_CURSOR)
        self._mark_t = axt.axvline(self.channel, **_CURSOR)
        self._lines = [self._line_c, self._line_fit, self._line_t, self._vline, self._hline,
                       self._mark_c, self._mark_t]

        ax.set_xlim(*self._xfull)
        ax.set_ylim(*self._yfull)
        axc.xaxis.set_major_locator(MaxNLocator(4))
        axc.set_xlim(self.vmin, self.vmax)
        axt.set_ylim(self.vmin, self.vmax)

        self._build_side(title)
        self._blit = _Blit(fig.canvas, [a for b in self._buttons for a in b.artists], self._live())
        self._layout()
        canvas = fig.canvas
        canvas.mpl_connect("resize_event", lambda event: self._layout())
        canvas.mpl_connect("button_press_event", self._on_click)
        canvas.mpl_connect("button_release_event", self._on_release)
        canvas.mpl_connect("motion_notify_event", self._on_motion)
        canvas.mpl_connect("figure_leave_event", lambda event: self._set_hover(None))
        canvas.mpl_connect("scroll_event", self._on_scroll)
        canvas.mpl_connect("key_press_event", self._on_key)
        # The channel curve is reduced to the visible pixels, so rebuild it
        # when the view or the panel size changes.
        ax.callbacks.connect("xlim_changed", lambda ax: self._refresh_selection())
        canvas.mpl_connect("resize_event", lambda event: self._refresh_selection())
        axc.callbacks.connect("xlim_changed", lambda ax: self._align_count_ticks())

    def _build_side(self, title):
        """The side bar: title, readout, buttons; the colour bar is its foot."""
        fig = self.fig
        text = dict(transform=fig.dpi_scale_trans, fontfamily=self.font)
        self._side = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.1",
                                    transform=fig.dpi_scale_trans, facecolor=_PANEL, edgecolor=_EDGE, lw=0.8,
                                    zorder=-1)                             # under the colour bar
        fig.add_artist(self._side)
        first, _, rest = (title or "").partition("\n")
        self._title = fig.text(0, 0, first, color=_TEXT, fontsize=10.5, fontweight="bold", va="top",
                               linespacing=1.3, **text)
        self._subtitle = fig.text(0, 0, rest, color=_MUTED, fontsize=8.5, va="top", linespacing=1.3, **text)
        for t in (self._title, self._subtitle):
            self._wrap(t, SIDE_WIDTH - 0.4)
        self._heads = {name: fig.text(0, 0, name.upper(), color=_MUTED, fontsize=6.5, fontweight="bold",
                                      va="center_baseline", **text)
                       for name in ("Selection", "Fit", "Chosen", "View", "Jump to")}
        for name in ("Fit", "Chosen"):
            self._heads[name].set_visible(False)
        self._rows = [_Row(self, name) for name in ("Channel", "Module / channel", self.ylabel, "Counts")]
        self.buttons = {"log": _Button(self, "Log scale", lambda: self.set_log(not self.log), hint="L"),
                        "fit": _Button(self, "Fit panels to curves", self.fit_panels, hint="A"),
                        "reset": _Button(self, "Reset range", self.reset_range, hint="Shift A")}
        self.steppers = {"nofit": _Stepper(self, lambda: self._step_nofit(-1), lambda: self._step_nofit(1)),
                         "module": _Stepper(self, lambda: self._step_module(-1), lambda: self._step_module(1))}
        self.steppers["nofit"].set("No fit", False)
        self._buttons = list(self.buttons.values()) + [b for s in self.steppers.values() for b in s.buttons]

    def _wrap(self, text, width):
        """Break the lines of a Text that are wider than ``width`` inches:
        at a space where there is one, else after _ - / or . as in a file
        name, else where the line is full."""
        renderer = getattr(self.fig.canvas, "get_renderer", self.fig._get_renderer)()

        def fits(s):
            text.set_text(s)
            return text.get_window_extent(renderer).width <= width * self.fig.dpi

        lines = []
        for paragraph in text.get_text().split("\n"):
            line = ""
            for piece in re.findall(r"\s+|[^\s_\-/.]+[_\-/.]*|[_\-/.]+", paragraph):
                if fits((line + piece).rstrip()):
                    line += piece
                    continue
                if line.strip():
                    lines.append(line.rstrip())
                line = piece.lstrip()
                while len(line) > 1 and not fits(line):          # a piece longer than a line
                    n = next(n for n in range(len(line) - 1, 0, -1) if n == 1 or fits(line[:n]))
                    lines.append(line[:n])
                    line = line[n:]
            lines.append(line.rstrip())
        text.set_text("\n".join(lines))

    def _live(self):
        """The artists that change with the selection."""
        return (self._lines + self._chosen_lines + self._reached_lines
                + [row.value for row in self._rows + self._fit_rows + self._chosen_rows + self._reached_rows]
                + [s.text for s in self.steppers.values()])

    # ------------------------------------------------------------ layout
    def _place(self, ax, x, y, w, h):
        W, H = self.fig.get_size_inches()
        ax.set_position([x / W, y / H, max(w, 0.2) / W, max(h, 0.2) / H])

    def _layout(self):
        """Everything in its place for the size of the figure, in inches."""
        W, H = self.fig.get_size_inches()
        m = 0.15
        self._side.set_bounds(m, m, SIDE_WIDTH, H - 2 * m)
        x0, x1 = m + 0.2, m + SIDE_WIDTH - 0.2
        y = H - m - 0.22
        for text in (self._title, self._subtitle):
            text.set_position((x0, y))
            if text.get_text():
                y -= 0.2 * (text.get_text().count("\n") + 1) + 0.08
        foot = m + 1.3                                 # the colour bar with its ticks and label
        # the rows move together when the window is too low for them
        k = float(np.clip((y - foot) / self._flow(x0, x1, 0.0, 1.0, place=False), 0.55, 1.0))
        self._flow(x0, x1, y, k)
        self._place(self.cax, x0, m + 0.6, x1 - x0, 0.12)

        # the panels: the side ones keep a share within limits, the image has the rest
        px0, px1, py0, py1 = m + SIDE_WIDTH + 0.85, W - 0.8, 0.55, H - 0.25
        wl = float(np.clip(0.27 * (px1 - px0), 1.4, 3.2))
        hb = float(np.clip(0.27 * (py1 - py0), 1.1, 2.4))
        ix0, iy0, iy1 = px0 + wl, py0 + hb, py1
        self._place(self.ax, ix0, iy0, px1 - ix0, iy1 - iy0)
        self._place(self.axc, px0, iy0, wl, iy1 - iy0)
        self._place(self.axt, ix0, py0, px1 - ix0, hb)
        self._align_count_ticks()

    def _flow(self, x0, x1, y, k, place=True):
        """Put the rows of the side bar below ``y``, ``k`` times their
        natural distance apart; returns the height they take."""
        top = y

        def head(name, before):
            nonlocal y
            y -= before * k
            if place:
                self._heads[name].set_position((x0, y))
            y -= 0.26 * k

        def rows(items):
            nonlocal y
            for row in items:
                if place:
                    row.place(x0, x1, y)
                y -= 0.225 * k

        def boxes(items):
            nonlocal y
            y += 0.09 * k
            for item in items:
                y -= 0.34 * k
                if place:
                    item.place(x0, y, x1 - x0, 0.3 * k)

        head("Selection", 0.3)
        rows(self._rows)
        if self._fit_rows:
            head("Fit", 0.12)
            rows(self._fit_rows)
        if self._chosen_rows or self._reached_rows:
            head("Chosen", 0.12)
            rows(self._chosen_rows + self._reached_rows)
        head("View", 0.12)
        boxes(self.buttons.values())
        head("Jump to", 0.3)
        boxes(self.steppers.values())
        return top - y

    def _align_count_ticks(self):
        """The tick label at the right end of the counts axis ends at its
        tick: centred it would run under the bottom panel."""
        axis = self.axc.xaxis
        tr = axis.get_transform()
        a, b = tr.transform(np.asarray(self.axc.get_xlim(), dtype=float))
        locs = axis.get_majorticklocs()
        for tick, loc in zip(axis.get_major_ticks(len(locs)), tr.transform(np.asarray(locs, dtype=float))):
            tick.label1.set_ha("right" if (loc - a) / (b - a) > 0.93 else "center")

    # ------------------------------------------------------------ public API
    def show(self):
        """Show the window and let the GUI paint it before returning."""
        self.fig.show()
        self.fig.canvas.start_event_loop(0.05)

    def select(self, channel=None, row=None, threshold=None, draw=True):
        """Move the crosshair. ``threshold`` is a value on the scan axis."""
        if threshold is not None:
            row = self._row_of(threshold)
        if channel is not None:
            self.channel = int(np.clip(channel, 0, self.ncol - 1))
        if row is not None:
            self.row = int(np.clip(row, 0, self.nrow - 1))
        self._refresh_selection()
        if draw:
            self._blit.update()

    @property
    def readout(self):
        """What the side bar says about the selection, {name: text}: the
        channel and step, and after ``set_fit`` the fit of the channel."""
        return {row.name: row.value.get_text()
                for row in self._rows + self._fit_rows + self._chosen_rows + self._reached_rows}

    def set_chosen(self, values, target=None, cut=None):
        """Attach the scan value chosen for every channel, such as the
        trimbit in a trimbit scan.

        ``values`` has one value on the scan axis per channel. They are
        drawn on the image as a white trace, with a ring on the one of the
        selected channel, once the t key or a button of the side bar asks
        for them (``show_chosen``). The channel panel gets a line at the
        chosen value of the selected channel and a ring on the point
        measured at it.

        ``target`` and ``cut`` are counts per channel: the counts aimed at
        and the counts the choice was made at. The channel panel draws the
        latter as a dotted line. The side bar lists the three numbers of the
        selected channel."""
        values = np.asarray(values, dtype=float)
        given = {"target": target, "cut": cut}
        given = {k: np.asarray(v, dtype=float) for k, v in given.items() if v is not None}
        for name, v in [("chosen values", values)] + list(given.items()):
            if v.shape != (self.ncol,):
                raise ValueError(f"{name} for {v.shape} channels, viewer has {self.ncol}")
        for a in self._chosen_lines + ([self._chosen_trace] if self._chosen_trace else []):
            a.remove()
        for row in self._chosen_rows:
            row.remove()
        self._chosen, self._chosen_target, self._chosen_cut = values, given.get("target"), given.get("cut")
        ax, axc = self.ax, self.axc
        (self._chosen_trace,) = ax.plot(self.chans, values, **_TRACE)
        (self._chosen_ring,) = ax.plot([], [], **_RING)
        self._chosen_h = axc.axhline(0, color=_CHOSEN, lw=1.1)
        (self._chosen_point,) = axc.plot([], [], **_RING)
        self._chosen_v = {name: axc.axvline(0, color=_TEXT, lw=0.9, linestyle=":")
                          for name in ("cut",) if name in given}
        self._chosen_lines = [self._chosen_h, *self._chosen_v.values(), self._chosen_point, self._chosen_ring]
        what = self.ylabel.split(" (")[0].lower()
        names = {"target": "Target counts", "cut": "Chosen at counts"}
        self._chosen_rows = [_Row(self, names[k]) for k in given] + [_Row(self, f"Chosen {what}")]
        self._heads["Chosen"].set_visible(True)
        self._add_button("chosen", f"Chosen {what}", lambda: self.set_show_chosen(not self.show_chosen), "T")
        self._blit.artists = self._live()
        for a in self._blit.artists:
            a.set_animated(True)
        self._layout()
        self.set_show_chosen(self.show_chosen)

    def _add_button(self, name, label, action, hint, active=False):
        """A button of the View group that comes with ``set_fit``,
        ``set_chosen`` or ``set_reached``; once, however often that is
        called."""
        if name in self.buttons:
            return
        button = _Button(self, label, action, hint=hint)
        button.active = active
        button.restyle()
        self.buttons[name] = button
        self._buttons.append(button)
        self._blit.chrome += button.artists
        for a in button.artists:
            a.set_animated(True)

    def _mark_masked(self, masked):
        """A small tick on the top edge of the image for every masked
        channel, like those of the channels without a fit, in another colour."""
        if self._mask_ticks is not None:
            self._mask_ticks.remove()
        self._mask_ticks = self.ax.vlines(np.flatnonzero(masked), 0.965, 1.0, transform=self.ax.get_xaxis_transform(),
                                          color=_MASKED, lw=0.8)

    def set_reached(self, values, levels, target=None, never=None, masked=None):
        """Attach the scan value at which every channel reaches its target
        and the value chosen for every block of channels (module), such as
        the vtrim in a vtrim scan.

        ``values`` has one value on the scan axis per channel, ``levels``
        one per block. ``never`` (one bool per channel) are channels that do
        not reach their target in the scan, ``masked`` channels left out on
        purpose: their value is not drawn, they get a cyan tick on the top
        edge of the image. ``target`` are the counts per channel
        that are to be reached.

        On the image the values are white dots; those below the level of
        their block and those of the ``never`` channels are red, the latter
        as a bar. The levels are a line across each block. The t and T keys
        and two buttons of the side bar hide and show the values and the
        levels. The channel panel has a ring on the point measured at the
        value of the selected channel, a line at the level of its block and
        a dotted line at its target counts. The side bar
        lists these, and how many channels of the block are below its level
        and how many never reach their target."""
        values = np.array(values, dtype=float)
        levels = np.asarray(levels, dtype=float)
        nblock = -(-self.ncol // self.block)
        flags = {"never": never, "masked": masked}
        flags = {k: np.zeros(self.ncol, dtype=bool) if v is None else np.asarray(v, dtype=bool)
                 for k, v in flags.items()}
        target = None if target is None else np.asarray(target, dtype=float)
        for name, v in [("values", values), *flags.items()] + ([("target", target)] if target is not None else []):
            if v.shape != (self.ncol,):
                raise ValueError(f"{name} for {v.shape} channels, viewer has {self.ncol}")
        if levels.shape != (nblock,):
            raise ValueError(f"levels for {levels.shape} blocks, viewer has {nblock}")
        for a in self._reached_static + self._reached_lines:
            a.remove()
        for row in self._reached_rows:
            row.remove()
        never, masked = flags["never"] & ~flags["masked"], flags["masked"]
        values[masked] = np.nan
        self._mark_masked(masked)
        block = self.chans // self.block
        below = (values < levels[block]) & ~never & ~masked
        ok = ~below & ~never & ~masked
        self._reached, self._levels, self._reached_target = values, levels, target
        self._reached_never = never
        self._reached_counts = [(int(below[block == b].sum()), int(never[block == b].sum())) for b in range(nblock)]

        ax, axc = self.ax, self.axc
        red = dict(color=_RED, linestyle="none", markeredgewidth=0)
        self._reached_marks = [
            ax.plot(self.chans[ok], values[ok], **_TRACE)[0],
            ax.plot(self.chans[below], values[below], marker="o", markersize=3.6, **red)[0],
            ax.plot(self.chans[never], values[never], marker="|", markersize=9, **{**red, "markeredgewidth": 1.4})[0]]
        edges = np.minimum(np.arange(nblock + 1) * self.block, self.ncol) - 0.5
        self._level_lines = ax.hlines(levels, edges[:-1], edges[1:], color=_CHOSEN, lw=1.8)
        self._reached_static = self._reached_marks + [self._level_lines]
        (self._reached_ring,) = ax.plot([], [], **_RING)
        self._level_h = axc.axhline(0, color=_CHOSEN, lw=1.4)
        (self._reached_point,) = axc.plot([], [], **_RING)
        self._reached_v = axc.axvline(0, color=_TEXT, lw=0.9, linestyle=":", visible=target is not None)
        self._reached_lines = [self._level_h, self._reached_v, self._reached_point, self._reached_ring]
        what = self.ylabel.split(" (")[0]
        names = (["Target counts"] if target is not None else []) + [
            "Reaches target at", f"Module {what.lower()}", f"Below module {what.lower()}", "Never reach target"]
        self._reached_rows = [_Row(self, name) for name in names]
        self._heads["Chosen"].set_visible(True)
        self._add_button("reached", f"{what} per channel", lambda: self.set_show_reached(not self.show_reached),
                         "T")
        self._add_button("levels", f"Module {what.lower()}", lambda: self.set_show_levels(not self.show_levels),
                         "Shift T")
        self._blit.artists = self._live()
        for a in self._blit.artists:
            a.set_animated(True)
        self._layout()
        self.set_show_reached(self.show_reached, draw=False)
        self.set_show_levels(self.show_levels)

    def set_show_reached(self, on=True, draw=True):
        """Show or hide on the image the values at which the channels reach
        their target; the channel panel and the readout keep them."""
        self.show_reached = bool(on)
        if self._reached is None:
            return
        for a in self._reached_marks + [self._reached_ring]:
            a.set_visible(self.show_reached)
        self.buttons["reached"].active = self.show_reached
        self.buttons["reached"].restyle()
        if draw:
            self._refresh_selection()
            self.fig.canvas.draw()      # the marks are part of the cached background

    def set_show_levels(self, on=True):
        """Show or hide on the image the value chosen for every block."""
        self.show_levels = bool(on)
        if self._reached is None:
            return
        self._level_lines.set_visible(self.show_levels)
        self.buttons["levels"].active = self.show_levels
        self.buttons["levels"].restyle()
        self._refresh_selection()
        self.fig.canvas.draw()

    def set_show_chosen(self, on=True):
        """Show or hide the chosen values on the image; the channel panel
        and the readout keep them."""
        self.show_chosen = bool(on)
        if self._chosen is None:
            return
        self._chosen_trace.set_visible(self.show_chosen)
        self._chosen_ring.set_visible(self.show_chosen)
        self.buttons["chosen"].active = self.show_chosen
        self.buttons["chosen"].restyle()
        self._refresh_selection()
        self.fig.canvas.draw()          # the trace is part of the cached background

    def set_fit(self, params, model, masked=None, position="flex", fitted=None, label="Inflection point"):
        """Attach per-channel fit results.

        ``params`` is a structured array with one record per channel and at
        least the fields ``flex`` (0 means no fit), ``lo`` and ``hi`` (the
        range of the scan the fit used). ``model(values, params[ch])``
        returns the fitted counts at the scan values.

        The channel panel draws the fitted curve of the selected channel and
        the side bar lists every field of its record (``lo`` and ``hi`` as
        the range; a field whose name starts with an underscore is left
        out). A button of the side bar and the i key draw ``flex`` of
        every fitted channel on the image; ``show_flex`` says whether they
        are shown. The channels without a fit get a red tick on the top
        edge of the image and are the stops of the n / N keys. ``masked``
        (one bool per channel) are channels left out on purpose: they get a
        cyan tick and are not among the stops.

        For a fit that finds something else than an inflection point,
        ``position`` names the field drawn on the image in place of
        ``flex``, ``label`` is what its button says and ``fitted`` (one bool
        per channel) says which channels have a fit."""
        params = np.asarray(params)
        if params.shape != (self.ncol,):
            raise ValueError(f"fit parameters for {params.shape} channels, viewer has {self.ncol}")
        names = params.dtype.names or ()
        for name in (position, "lo", "hi"):
            if name not in names:
                raise ValueError(f"fit parameters need a field '{name}'")
        masked = np.zeros(self.ncol, dtype=bool) if masked is None else np.asarray(masked, dtype=bool)
        if masked.shape != (self.ncol,):
            raise ValueError(f"mask for {masked.shape} channels, viewer has {self.ncol}")
        fitted = params[position] > 0 if fitted is None else np.asarray(fitted, dtype=bool)
        if fitted.shape != (self.ncol,):
            raise ValueError(f"fitted for {fitted.shape} channels, viewer has {self.ncol}")
        self._fit, self._fit_model, self._masked, self._fitted = params, model, masked, fitted
        self._nofit = np.flatnonzero(~fitted & ~self._masked)
        if self._ticks is not None:
            self._ticks.remove()
        self._ticks = self.ax.vlines(self._nofit, 0.965, 1.0, transform=self.ax.get_xaxis_transform(),
                                     color="red", lw=0.8)
        self._mark_masked(self._masked)
        self.steppers["nofit"].set(f"No fit ({len(self._nofit)})", len(self._nofit) > 0)
        if self._flex_trace is not None:
            self._flex_trace.remove()
        (self._flex_trace,) = self.ax.plot(self.chans, np.where(fitted, params[position], np.nan),
                                           visible=self.show_flex, **_TRACE)
        self._add_button("flex", label, lambda: self.set_show_flex(not self.show_flex), "I",
                         active=self.show_flex)
        self._add_button("snap", "Snap to fit", self.snap_to_fit, "Shift F")
        self._build_fit_rows()
        self._blit.artists = self._live()
        for a in self._blit.artists:
            a.set_animated(True)
        self._layout()
        self._refresh_selection()
        self.fig.canvas.draw()          # the ticks are part of the cached background

    def set_show_flex(self, on=True):
        """Show or hide the inflection point of every fitted channel on the
        image."""
        self.show_flex = bool(on)
        if self._fit is None:
            return
        self._flex_trace.set_visible(self.show_flex)
        self.buttons["flex"].active = self.show_flex
        self.buttons["flex"].restyle()
        self.fig.canvas.draw()          # the trace is part of the cached background

    def _build_fit_rows(self):
        """A row of the readout for every field of the fit; the two ends of
        the fitted range share the last one."""
        for row in self._fit_rows:
            row.remove()
        self._fit_rows = [_Row(self, name) for name in self._fit.dtype.names
                          if name not in ("lo", "hi") and not name.startswith("_")]
        self._fit_rows.append(_Row(self, "range"))
        self._heads["Fit"].set_visible(True)

    def set_clim(self, vmin=None, vmax=None):
        """Set the colour limits; the side panels use the same count range."""
        if vmin is not None:
            self.vmin = float(vmin)
        if vmax is not None:
            self.vmax = float(vmax)
        self.vmax = max(self.vmax, self.vmin + 1.0)
        self.im.set_clim(self.vmin, self.vmax)
        self.axc.set_xlim(self.vmin, self.vmax)
        self.axt.set_ylim(self.vmin, self.vmax)
        self.fig.canvas.draw_idle()

    def reset_range(self):
        """The side panels back to the colour limits; after ``snap_to_fit``
        the colour limits back to what they were before it, too."""
        home, self._clim_home = self._clim_home, None
        self.set_clim(*(home or ()))

    def set_log(self, on=True):
        """Counts on a symlog scale (linear below one count) everywhere."""
        self.log = bool(on)
        if self.log:
            self.im.set_norm(SymLogNorm(linthresh=1, vmin=self.vmin, vmax=self.vmax))
            self.axc.set_xscale("symlog", linthresh=1)
            self.axt.set_yscale("symlog", linthresh=1)
        else:
            self.im.set_norm(Normalize(vmin=self.vmin, vmax=self.vmax))
            self.axc.set_xscale("linear")
            self.axc.xaxis.set_major_locator(MaxNLocator(4))
            self.axt.set_yscale("linear")
        self.axc.set_xlim(self.vmin, self.vmax)
        self.axt.set_ylim(self.vmin, self.vmax)
        self.buttons["log"].active = self.log
        self.buttons["log"].restyle()
        self.fig.canvas.draw_idle()

    def fit_panels(self):
        """Scale the side panels to the selected curves."""
        top = max(self.data[:, self.channel].max(), self.data[self.row].max(), 1) * 1.05
        self.axc.set_xlim(self.vmin, top)
        self.axt.set_ylim(self.vmin, top)
        self.fig.canvas.draw_idle()

    def update_row(self, i, values, draw=True):
        """Replace scan step ``i`` (index in acquisition order) and redraw."""
        r = self.nrow - 1 - i if self._flip else i
        self.data[r] = values
        self._data_changed(draw)

    def set_data(self, data):
        """Replace the whole scan with an array of the same shape."""
        data = np.asarray(data)
        if data.shape != self.data.shape:
            raise ValueError(f"shape {data.shape} does not match {self.data.shape}")
        self.data[...] = data[::-1] if self._flip else data
        self._data_changed(True)

    # ------------------------------------------------------------ internals
    def _data_changed(self, draw):
        self.im.set_data(self.data)
        self._refresh_selection()
        if draw:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()

    def _row_of(self, y):
        return int(np.clip(round((y - self.thr[0]) / self.step), 0, self.nrow - 1))

    def snap_to_fit(self):
        """Zoom the channel panel to the fit of the selected channel: the
        scan range the fit used and the counts of the fitted curve and of
        the points in that range, each with a margin of ``SNAP_MARGIN``
        times its extent. The image shares the scan axis and follows; its
        colour limits and the step panel get the same range of counts, the
        colours from zero at the lowest. ``reset_range`` goes back to the
        colour limits from before.
        Returns False, and changes nothing, for a channel without a fit."""
        if self._fit is None or not self._fitted[self.channel]:
            return False
        p = self._fit[self.channel]
        lo, hi = sorted((float(p["lo"]), float(p["hi"])))
        grid = np.arange(lo, hi + self.step / 8, self.step / 4)
        inside = (self.thr >= lo) & (self.thr <= hi)
        counts = np.concatenate([np.asarray(self._fit_model(grid, p), dtype=float).ravel(),
                                 self.data[inside, self.channel].astype(float)])
        counts = counts[np.isfinite(counts)]
        if not len(counts):
            return False
        pad = max(SNAP_MARGIN * (hi - lo), self.step / 2)
        self.ax.set_ylim(max(lo - pad, self._yfull[0]), min(hi + pad, self._yfull[1]))
        cmin, cmax = float(counts.min()), float(counts.max())
        if self.log and cmin > 0:                       # the same margin on either side of a log axis
            factor = (cmax / cmin) ** SNAP_MARGIN * 1.05
            limits = cmin / factor, cmax * factor
        else:
            pad = SNAP_MARGIN * max(cmax - cmin, 1.0)
            limits = cmin - pad, cmax + pad
        if self._clim_home is None:
            self._clim_home = (self.vmin, self.vmax)
        # the colours and the step panel on the same counts; the margin below zero is for the panels only
        self.set_clim(max(limits[0], 0.0), limits[1])
        self.axc.set_xlim(*limits)
        self.axt.set_ylim(*limits)
        self.fig.canvas.draw_idle()
        return True

    def _channel_curve(self):
        """Counts vs channel at the selected step, reduced to a min/max
        envelope with two points per screen pixel when the visible range has
        more channels than that. Drawing 50k zigzag segments costs over
        100 ms; the envelope looks the same and draws in under 1 ms."""
        y = self.data[self.row]
        lo, hi = self.ax.get_xlim()
        i0 = max(int(np.floor(lo)), 0)
        i1 = min(int(np.ceil(hi)) + 1, self.ncol)
        npix = max(int(self.ax.bbox.width), 1)
        if i1 - i0 <= 2 * npix:
            return self.chans, y
        edges = np.linspace(i0, i1, npix + 1).astype(int)
        seg = y[i0:i1]
        ymin = np.minimum.reduceat(seg, edges[:-1] - i0)
        ymax = np.maximum.reduceat(seg, edges[:-1] - i0)
        xs = np.repeat((edges[:-1] + edges[1:] - 1) / 2, 2)
        ys = np.empty(2 * npix, dtype=seg.dtype)
        ys[0::2] = ymin
        ys[1::2] = ymax
        return xs, ys

    def _refresh_selection(self):
        ch, r = self.channel, self.row
        y = self.thr[r]
        self._line_c.set_data(self.data[:, ch], self.thr)
        self._line_t.set_data(*self._channel_curve())
        self._vline.set_xdata([ch, ch])
        self._mark_t.set_xdata([ch, ch])
        self._hline.set_ydata([y, y])
        self._mark_c.set_ydata([y, y])
        module = ch // self.block
        for row, text in zip(self._rows, (f"{ch}", f"{module} / {ch % self.block}", f"{y:g}",
                                          _number(self.data[r, ch]))):
            row.value.set_text(text)
        self.steppers["module"].set(f"Module {module}", self.ncol > self.block)
        if self._fit is not None:
            self._refresh_fit(self._fit[ch], self._masked[ch], self._fitted[ch])
        if self._chosen is not None:
            self._refresh_chosen(ch)
        if self._reached is not None:
            self._refresh_reached(ch)

    def _refresh_reached(self, ch):
        """Where the selected channel reaches its target and the level of
        its block: the lines in the channel panel, the ring on the image and
        the readout."""
        value, b = self._reached[ch], ch // self.block
        level = self._levels[b]
        texts = []
        if self._reached_target is not None:
            self._reached_v.set_xdata([self._reached_target[ch]] * 2)
            texts.append(_number(self._reached_target[ch]))
        self._level_h.set_ydata([level, level])
        if np.isfinite(value):
            r = self._row_of(value)
            self._reached_point.set_data([self.data[r, ch]], [self.thr[r]])
            self._reached_ring.set_data([ch], [value])
            texts.append("never" if self._reached_never[ch] else _number(value))
        else:
            for ring in (self._reached_point, self._reached_ring):
                ring.set_data([], [])
            texts.append("masked")
        below, never = self._reached_counts[b]
        texts += [_number(level), f"{below} channels", f"{never} channels"]
        for row, text in zip(self._reached_rows, texts):
            row.value.set_text(text)

    def _refresh_chosen(self, ch):
        """The chosen value of the selected channel: its lines in the
        channel panel, the ring on the image and the readout."""
        value = self._chosen[ch]
        counts = {"target": self._chosen_target, "cut": self._chosen_cut}
        for name, line in self._chosen_v.items():
            line.set_xdata([counts[name][ch]] * 2)
        texts = [_number(c[ch]) for c in counts.values() if c is not None]
        if np.isfinite(value):
            r = self._row_of(value)
            self._chosen_h.set_ydata([value, value])
            self._chosen_point.set_data([self.data[r, ch]], [self.thr[r]])
            self._chosen_ring.set_data([ch], [value])
        else:
            self._chosen_h.set_ydata([np.nan, np.nan])
            for ring in (self._chosen_point, self._chosen_ring):
                ring.set_data([], [])
        for row, text in zip(self._chosen_rows, texts + [_number(value) if np.isfinite(value) else "–"]):
            row.value.set_text(text)

    def _refresh_fit(self, p, masked, fitted):
        """The fitted curve and the fit rows of the readout for the record
        ``p`` of the selected channel; without a fit the first row says so."""
        if fitted:
            grid = np.arange(p["lo"], p["hi"] + self.step / 8, self.step / 4)
            self._line_fit.set_data(self._fit_model(grid, p), grid)
        else:
            self._line_fit.set_data([], [])
        for i, row in enumerate(self._fit_rows):
            if fitted:
                text = f"{_number(p['lo'])} – {_number(p['hi'])}" if row.name == "range" else _number(p[row.name])
            else:
                text = ("masked" if masked else "no fit") if i == 0 else "–"
            row.value.set_text(text)
            row.value.set_color(_TEXT if fitted or i else _RED)

    # ------------------------------------------------------------ mouse and keys
    def _set_hover(self, button):
        """Light up the button under the mouse."""
        if button is self._hover:
            return
        for b, on in ((self._hover, False), (button, True)):
            if b is not None:
                b.hover = on
                b.restyle()
        self._hover = button
        self.fig.canvas.set_cursor(Cursors.HAND if button is not None else Cursors.POINTER)
        self._blit.update(chrome=True)

    def _select_at(self, event):
        """Select what is under the mouse, if it is another channel or step."""
        channel = row = None
        if event.inaxes in (self.ax, self.axt):
            channel = int(np.clip(round(event.xdata), 0, self.ncol - 1))
        if event.inaxes in (self.ax, self.axc):
            row = self._row_of(event.ydata)
        if channel in (None, self.channel) and row in (None, self.row):
            return
        self.select(channel=channel, row=row)

    def _on_click(self, event):
        if event.button != MouseButton.LEFT:
            return
        with self._blit.events():
            button = next((b for b in self._buttons if b.hit(event)), None)
            if button is not None:
                button.action()
                self._blit.update(chrome=True)
            elif event.inaxes is not None and not self.fig.canvas.widgetlock.locked():   # no toolbar pan or zoom
                self._dragging = True
                self._select_at(event)

    def _on_release(self, event):
        self._dragging = False

    def _on_motion(self, event):
        with self._blit.events():
            if not self._dragging:
                self._set_hover(next((b for b in self._buttons if b.hit(event)), None))
            elif event.inaxes is not None:
                self._select_at(event)

    def _on_scroll(self, event):
        if event.inaxes is None or event.step == 0:
            return
        zoom_in = event.step > 0
        if event.inaxes in (self.ax, self.cax):
            self.set_clim(vmax=self.vmax / 1.5 if zoom_in else self.vmax * 1.5)
        elif event.inaxes is self.axt:
            self.ax.set_xlim(*self._zoomed(self.ax.get_xlim(), event.xdata, zoom_in, self._xfull))
            self.fig.canvas.draw_idle()
        elif event.inaxes is self.axc:
            self.ax.set_ylim(*self._zoomed(self.ax.get_ylim(), event.ydata, zoom_in, self._yfull))
            self.fig.canvas.draw_idle()

    @staticmethod
    def _zoomed(lim, center, zoom_in, full):
        f = 1 / 1.5 if zoom_in else 1.5
        lo = max(center - (center - lim[0]) * f, full[0])
        hi = min(center + (lim[1] - center) * f, full[1])
        return lo, hi

    def _jump(self, channel):
        """Select a channel that may be outside the view: the view moves
        with it, keeping its width."""
        lo, hi = self.ax.get_xlim()
        if lo <= channel <= hi:
            self.select(channel=channel)
            return
        width = hi - lo
        lo = min(max(channel - width / 2, self._xfull[0]), self._xfull[1] - width)
        self.select(channel=channel, draw=False)
        self.ax.set_xlim(lo, lo + width)
        self.fig.canvas.draw_idle()

    def _next_nofit(self, direction):
        """The next (1) or previous (-1) channel without a fit, around the
        ends; None if every channel has one."""
        if len(self._nofit) == 0:
            return None
        if direction > 0:
            i = np.searchsorted(self._nofit, self.channel, side="right")
        else:
            i = np.searchsorted(self._nofit, self.channel, side="left") - 1
        return int(self._nofit[i % len(self._nofit)])

    def _step_nofit(self, direction):
        channel = self._next_nofit(direction)
        if channel is not None:
            self._jump(channel)

    def _step_module(self, direction):
        """The same channel of the next (1) or previous (-1) module."""
        self._jump((self.channel + direction * self.block) % self.ncol)

    def _on_key(self, event):
        with self._blit.events():
            self._key(event.key or "")

    def _key(self, key):
        if key in ("n", "N"):
            self._step_nofit(1 if key == "n" else -1)
            return
        if key in ("m", "M"):
            self._step_module(1 if key == "m" else -1)
            return
        n = 10 if key.startswith("shift+") else 1
        key = key.removeprefix("shift+")
        if key == "left":
            self.select(channel=self.channel - n)
        elif key == "right":
            self.select(channel=self.channel + n)
        elif key == "up":
            self.select(row=self.row + n)
        elif key == "down":
            self.select(row=self.row - n)
        elif key == "a":
            self.fit_panels()
        elif key == "A":
            self.reset_range()
        elif key == "l":
            self.set_log(not self.log)
        elif key == "i" and self._fit is not None:
            self.set_show_flex(not self.show_flex)
        elif key == "F" and self._fit is not None:
            self.snap_to_fit()
        elif key == "t" and self._chosen is not None:
            self.set_show_chosen(not self.show_chosen)
        elif key == "t" and self._reached is not None:
            self.set_show_reached(not self.show_reached)
        elif key == "T" and self._reached is not None:
            self.set_show_levels(not self.show_levels)


def plot_thrscan(adata, smin, smax, sstep, **kwargs):
    """Open an interactive viewer for a scan; returns the ThrScanViewer."""
    viewer = ThrScanViewer(adata, smin, smax, sstep, **kwargs)
    viewer.show()
    return viewer


def histogram(values, lo, hi, width):
    """boost-histogram of ``values`` with regular bins of ``width`` from
    ``lo`` up to ``hi`` (rounded up to whole bins)."""
    nbins = max(int(np.ceil((hi - lo) / width - 1e-9)), 1)
    h = bh.Histogram(bh.axis.Regular(nbins, lo, lo + nbins * width))
    h.fill(np.asarray(values, dtype=float).ravel())
    return h


def plot_histogram(ax, h, color="C0", label=None, alpha=0.5):
    """Draw a 1D boost-histogram as filled steps; returns the StepPatch."""
    return ax.stairs(h.values(), h.axes[0].edges, fill=True, facecolor=color,
                     edgecolor=color, alpha=alpha, linewidth=1, label=label)
