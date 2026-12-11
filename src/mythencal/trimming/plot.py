"""Two figures that summarise the run file of a trimming (see run).

Figure 1, overview:

    threshold per channel        fitted S-curve inflection point of every
                                 channel before and after trimming, with the
                                 threshold each module was trimmed to
    threshold spread per module  channel-to-channel spread of that threshold
                                 inside each module, before and after
    trimbits per channel         the trimbit (0..63) chosen for every channel
    trimbit distribution         how many channels got each trimbit value

Figure 2, threshold dispersion:

    threshold per channel        as in figure 1
    one histogram per module     distribution of the fitted threshold over the
                                 channels of that module, before and after
                                 trimming, on the same axes for all modules

A step that has not been run is left out of the figures.

With ``mythencal plot --vtrim`` these figures are made instead, on how the
vtrim of each module was chosen in step 2:

    vtrim per channel            the vtrim at which each channel reaches its
                                 target counts with trimbits 63, all modules
                                 side by side, with the median of each module
                                 and the vtrim chosen for it; below, how many
                                 channels of each module never reach their
                                 target inside the scan (they are left out of
                                 the median and of the choice)
    one figure per named module  the same for one module with the spread
                                 (median +- sigma), the cut median - nsigma
                                 sigma that the choice is made from, and the
                                 distribution over the channels
"""

from pathlib import Path

import numpy as np

from .run import NCHAN, TrimRun, missing_run_file


def read_run_file(path):
    """Title, serials, fitted thresholds before and after trimming (None if
    that step has no results), target threshold per module and trimbits per
    module (lists with None) of a trimming run file."""
    run = TrimRun(path)
    cfg = run.config
    serials = [int(sn) for sn in run.serials]
    nmod = len(serials)

    def result(step, dataset):
        if not run.has(step, dataset):
            return None
        if run.status(step) == "stale":
            print(f"NOTE the results of step '{step}' are from before an earlier step was run again")
        return run.read(step, dataset)

    fits = [result(step, "fit") for step in ("threshold", "verify")]
    before, after = [None if fit is None else np.nan_to_num(fit["flex"]) for fit in fits]
    vth, trimbits = result("threshold", "vth"), result("trimbits", "trimbits")
    vth = [None] * nmod if vth is None else [int(v) for v in vth]
    trimbits = [None] * nmod if trimbits is None else [tb.astype(int) for tb in trimbits]
    return f"{cfg['name']}  index {cfg['findex']}", serials, before, after, vth, trimbits


def read_vtrim(path):
    """What step 2 found, or None if it has no results: a dict with the vtrim
    at which every channel reaches its target ``per_channel`` (nmod, 1280),
    the chosen ``vtrim`` (nmod), ``masked`` (nmod, 1280, True for channels
    left out), ``fixed`` (nmod, True where the vtrim is the one of the
    configuration), ``nsigma`` and ``end``, the end of the scan that a
    channel is put at when it never reaches its target. None too when every
    module has a fixed vtrim and there was no scan."""
    run = TrimRun(path)
    if not (run.has("vtrim", "per_channel") and run.has("vtrim", "vtrim")):
        return None
    if run.status("vtrim") == "stale":
        print("NOTE the results of step 'vtrim' are from before an earlier step was run again")
    cfg = run.config
    per_channel = run.read("vtrim", "per_channel")
    masked = np.zeros(per_channel.shape, dtype=bool)
    for imod, channels in enumerate(run.chanmask):
        masked[imod, channels] = True
    values = run.read("vtrim", "values")
    # the scan is walked from the baseline towards this end (see find_target_vtrim)
    end = float(values.min() if cfg["sign"] else values.max())
    fixed = run.read("vtrim", "fixed") if run.has("vtrim", "fixed") else np.zeros(len(per_channel), dtype=bool)
    return dict(
        per_channel=per_channel,
        vtrim=run.read("vtrim", "vtrim"),
        masked=masked,
        fixed=fixed,
        nsigma=float(cfg["nsigma_vtrim"]),
        end=end,
    )


def spread(v):
    """Half the 16th to 84th percentile range: the rms of a gaussian, not
    pulled by a few outlying channels."""
    return float(np.percentile(v, 84) - np.percentile(v, 16)) / 2 if len(v) else 0.0


def module_lines(ax, modules):
    """Separators between the shown modules. A module keeps its place on the
    channel axis (module * 1280) when others are skipped."""
    for m in modules:
        for edge in (m, m + 1):
            ax.axvline(edge * NCHAN - 0.5, color="0.5", lw=0.4, alpha=0.6)
    ax.set_xlim(min(modules) * NCHAN - 200, (max(modules) + 1) * NCHAN + 200)


def threshold_sets(before, after):
    return [
        (v, label, color) for v, label, color in ((before, "before", "C0"), (after, "after", "C3")) if v is not None
    ]


def plot_threshold_per_channel(ax, before, after, vth, modules, sigma=False):
    """Fitted threshold of every channel, the modules side by side. With
    ``sigma`` the spread of the threshold inside each module (see ``spread``)
    is written at the foot of the module, before above after, and the
    selected vth (the target threshold) at its top, in room made for them
    under and above the points, and the legend is above the axes."""
    sets = threshold_sets(before, after)
    chan = np.concatenate([m * NCHAN + np.arange(NCHAN) for m in modules])
    for v, label, color in sets:
        flat = v[modules].ravel()
        ax.plot(chan[flat > 0], flat[flat > 0], ".", markersize=1, color=color, label=label)
    if after is not None:
        for imod in modules:
            if vth[imod] is not None:
                ax.hlines(
                    vth[imod],
                    imod * NCHAN,
                    (imod + 1) * NCHAN,
                    color="k",
                    lw=0.8,
                    label="target threshold" if imod == modules[0] else None,
                )
    module_lines(ax, modules)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Fitted threshold (DAC)")
    ax.set_title("Threshold per channel: before (step 1) and after trimming (step 5)")
    if sigma:
        size, line = (11, 15) if len(modules) <= 12 else (7, 10)
        lo, hi = ax.get_ylim()
        # room for the two lines of values, and for the vth above the points
        ax.set_ylim(lo - 0.14 * (hi - lo), hi + 0.08 * (hi - lo))
        box = dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1)
        for imod in modules:
            if vth[imod] is not None:
                ax.annotate(
                    f"vth {vth[imod]}",
                    ((imod + 0.5) * NCHAN, 1),
                    xycoords=ax.get_xaxis_transform(),
                    xytext=(0, -5),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    color="k",
                    fontsize=size,
                    bbox=box,
                )
            for row, (v, _label, color) in enumerate(reversed(sets)):
                fitted = v[imod][v[imod] > 0]
                ax.annotate(
                    f"σ {spread(fitted):.1f}" if len(fitted) else "σ –",
                    ((imod + 0.5) * NCHAN, 0),
                    xycoords=ax.get_xaxis_transform(),
                    xytext=(0, 5 + row * line),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color=color,
                    fontsize=size,
                    bbox=box,
                )
    if sets and sigma:
        ax.legend(markerscale=8, loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False)
    elif sets:
        ax.legend(markerscale=8, loc="lower left", ncol=3)


def unmasked(values, channels):
    """``values`` of one module without those of the masked ``channels``."""
    return np.delete(np.asarray(values), np.asarray(list(channels), dtype=int))


def plot(before, after, vth, trimbits, serials, title, modules, chanmask=None):
    """Figure 1: thresholds, their spread per module and the trimbits.
    ``chanmask`` has the masked channels of every module: they are left out
    of the distribution of the trimbits."""
    import matplotlib.pyplot as plt

    nmod = len(modules)
    names = [f"{i}\n{serials[i]:04d}" for i in modules]
    sets = threshold_sets(before, after)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    plot_threshold_per_channel(axes[0, 0], before, after, vth, modules)

    ax = axes[0, 1]
    mods = np.arange(nmod)
    width = 0.8 / max(len(sets), 1)
    for i, (v, label, color) in enumerate(sets):
        ax.bar(
            mods + (i - (len(sets) - 1) / 2) * width,
            [spread(v[i][v[i] > 0]) for i in modules],
            width,
            color=color,
            alpha=0.7,
            label=label,
        )
    ax.set_xticks(mods, names, fontsize=8)
    ax.set_xlabel("Module / serial number")
    ax.set_ylabel("Threshold spread (DAC, half 16-84% range)")
    ax.set_title("Threshold spread per module: before (step 1) and after (step 5)")
    if sets:
        ax.legend()

    ax = axes[1, 0]
    for imod in modules:
        if trimbits[imod] is not None:
            ax.plot(imod * NCHAN + np.arange(NCHAN), trimbits[imod], ".", markersize=1, color="C0")
    module_lines(ax, modules)
    ax.set_ylim(-1, 64)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Trimbit")
    ax.set_title("Trimbit per channel (step 3)")

    ax = axes[1, 1]
    have = [imod for imod in modules if trimbits[imod] is not None]
    if have:
        cmap = plt.get_cmap("tab20")  # 20 distinct colours, repeats beyond that
        chanmask = [[] for _ in trimbits] if chanmask is None else chanmask
        ax.hist(
            [unmasked(trimbits[i], chanmask[i]) for i in have],
            bins=np.arange(-0.5, 64),
            stacked=True,  # centred on the trimbits
            color=[cmap(i % 20) for i in have],
            label=[f"{i} ({serials[i]:04d})" for i in have],
        )
        ax.legend(title="Module", fontsize=7, ncol=2)
    ax.set_xlim(-0.5, 63.5)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("Trimbit")
    ax.set_ylabel("Channels")
    ax.set_title("Trimbit distribution (step 3), without the masked channels")

    fig.suptitle(f"Trimming overview: {title}")
    fig.canvas.manager.set_window_title("Trimming overview")
    return fig


def plot_modules(before, after, vth, serials, title, modules, bin_width=2):
    """Figure 2: threshold per channel on top, below it one histogram of the
    fitted threshold per module, before and after trimming. The histograms
    share both axes so the modules can be compared directly."""
    import matplotlib.pyplot as plt

    nmod = len(modules)
    sets = threshold_sets(before, after)
    ncol = min(nmod, 6 if nmod > 4 else nmod)
    nrow = int(np.ceil(nmod / ncol))
    fig = plt.figure(figsize=(max(2.6 * ncol, 10), 4.2 + 2.6 * nrow), constrained_layout=True)
    grid = fig.add_gridspec(1 + nrow, ncol, height_ratios=[1.6] + [1] * nrow)

    plot_threshold_per_channel(fig.add_subplot(grid[0, :]), before, after, vth, modules)

    fitted = [v[modules][v[modules] > 0] for v, _, _ in sets]
    if fitted and sum(len(v) for v in fitted):
        allv = np.concatenate(fitted)
        lo, hi = np.percentile(allv, [0.1, 99.9])  # a few stray channels do not set the range
        bins = np.arange(np.floor(lo) - 4 * bin_width, np.ceil(hi) + 5 * bin_width, bin_width)
    else:
        bins = np.arange(0, 2 * bin_width, bin_width)

    first = None
    for pos, imod in enumerate(modules):
        r, c = divmod(pos, ncol)
        ax = fig.add_subplot(grid[1 + r, c], sharex=first, sharey=first)
        first = first or ax
        for v, label, color in sets:
            m = v[imod][v[imod] > 0]
            text = f"{label}: {np.median(m):.0f}, spread {spread(m):.1f}" if len(m) else f"{label}: no fits"
            ax.hist(np.clip(m, bins[0], bins[-1]), bins=bins, color=color, alpha=0.6, label=text)
        if after is not None and vth[imod] is not None:
            ax.axvline(vth[imod], color="k", lw=0.8)
        ax.set_title(f"Module {imod} ({serials[imod]:04d})", fontsize=9)
        ax.legend(fontsize=6.5, loc="upper left", handlelength=1, frameon=False)
        ax.tick_params(labelsize=8, labelbottom=pos + ncol >= nmod, labelleft=c == 0)
        if pos + ncol >= nmod:
            ax.set_xlabel("Fitted threshold (DAC)", fontsize=8)
        if c == 0:
            ax.set_ylabel("Channels", fontsize=8)
    if first is not None:
        first.set_ylim(top=first.get_ylim()[1] * 1.3)  # room for the legends

    fig.suptitle(
        f"Threshold dispersion per module, before (step 1) and after trimming (step 5): {title}\n"
        "legend: median and half 16-84% range, DAC; black line: target threshold",
        fontsize=10,
    )
    fig.canvas.manager.set_window_title("Threshold dispersion per module")
    return fig


def vtrim_stats(vt, imod):
    """Of module ``imod``: channel numbers and their vtrim without the masked
    channels, which of them never reach their target, and the median and
    sigma the choice of vtrim is made from: those of the channels that do
    reach it (as find_target_vtrim does)."""
    keep = ~vt["masked"][imod]
    chan, cross = np.flatnonzero(keep), vt["per_channel"][imod][keep]
    never = cross == vt["end"]
    if never.all():
        return chan, cross, never, np.nan, np.nan
    return chan, cross, never, float(np.median(cross[~never])), float(np.std(cross[~never]))


def plot_vtrim(vt, serials, title, modules):
    """The vtrim at which each channel reaches its target and the vtrim
    chosen for each module, the modules side by side."""
    import matplotlib.pyplot as plt

    nmod = len(modules)
    fig, (ax, axn) = plt.subplots(
        2,
        1,
        figsize=(min(max(0.7 * nmod + 2, 10), 18), 7.5),
        constrained_layout=True,
        gridspec_kw=dict(height_ratios=[4, 1]),
    )
    nnever = []
    first = True
    for imod in modules:
        chan, cross, never, median, _ = vtrim_stats(vt, imod)
        x0 = imod * NCHAN
        chosen = vt["vtrim"][imod]
        ax.plot(
            x0 + chan[~never],
            cross[~never],
            ".",
            markersize=1.2,
            color="C0",
            label="channel reaches its target" if first else None,
        )
        ax.plot(
            x0 + chan[never], cross[never], "|", markersize=7, color="C1", label="never reaches it" if first else None
        )
        ax.hlines(median, x0, x0 + NCHAN, color="k", lw=1.4, zorder=3, label="median of the module" if first else None)
        ax.hlines(chosen, x0, x0 + NCHAN, color="C3", lw=1.8, zorder=3, label="chosen vtrim" if first else None)
        ax.annotate(
            f"{chosen}",
            (x0 + NCHAN / 2, chosen),
            xytext=(0, -3),
            textcoords="offset points",
            color="C3",
            ha="center",
            va="top",
            fontsize=7,
        )
        nnever.append(int(never.sum()))
        first = False
    module_lines(ax, modules)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Vtrim where the channel reaches its target (DAC)")
    legend = ax.legend(loc="best", ncol=4, fontsize=8)
    legend.legend_handles[0].set_markersize(7)

    mods = np.arange(nmod)
    bars = axn.bar(mods, nnever, 0.7, color="C1")
    axn.bar_label(bars, fontsize=7)
    axn.set_ylim(0, max(nnever) * 1.35 + 1)
    axn.set_xlim(-0.6, nmod - 0.4)
    axn.set_xticks(mods, [f"{i}\n{serials[i]:04d}" for i in modules], fontsize=8)
    axn.set_xlabel("Module / serial number")
    axn.set_ylabel("Channels that never\nreach their target")

    fig.suptitle(f"Vtrim per channel and the vtrim chosen for each module (step 2): {title}")
    fig.canvas.manager.set_window_title("Vtrim per channel")
    return fig


def plot_vtrim_module(vt, serials, title, imod):
    """One module: the vtrim at which each channel reaches its target, its
    distribution, and how the vtrim of the module follows from it."""
    import matplotlib.pyplot as plt

    chan, cross, never, median, sigma = vtrim_stats(vt, imod)
    chosen, nsigma = vt["vtrim"][imod], vt["nsigma"]
    fixed = bool(vt["fixed"][imod]) if "fixed" in vt else False
    cut = median - nsigma * sigma
    low = (cross < chosen) & ~never
    masked = np.flatnonzero(vt["masked"][imod])
    fig, (ax, axh) = plt.subplots(
        1, 2, figsize=(13, 5.5), constrained_layout=True, sharey=True, gridspec_kw=dict(width_ratios=[5, 1])
    )
    ok = ~never & ~low
    ax.plot(chan[ok], cross[ok], ".", markersize=3, color="C0", label="channel reaches its target")
    ax.plot(
        chan[low],
        cross[low],
        "o",
        markersize=5,
        mfc="none",
        color="C4",
        label=f"reaches it below the chosen vtrim: {low.sum()}",
    )
    ax.plot(
        chan[never],
        cross[never],
        "|",
        markersize=8,
        color="C1",
        label=f"never reaches it (end of the scan): {never.sum()}",
    )
    ax.plot(masked, np.full(len(masked), chosen), "x", color="k", markersize=6, label=f"masked: {len(masked)}")
    for a in (ax, axh):
        labels = a is ax
        a.axhspan(
            median - sigma,
            median + sigma,
            color="0.6",
            alpha=0.25,
            lw=0,
            label=f"median ± σ, σ = {sigma:.0f}" if labels else None,
        )
        a.axhline(median, color="k", lw=1.2, label=f"median {median:.0f}" if labels else None)
        a.axhline(cut, color="C3", lw=1, ls=":", label=f"median − {nsigma:g}σ = {cut:.0f}" if labels else None)
        a.axhline(
            chosen, color="C3", lw=1.8, label=f"{'fixed' if fixed else 'chosen'} vtrim {chosen}" if labels else None
        )
    ax.set_xlim(-NCHAN * 0.02, NCHAN * 1.02)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Vtrim where the channel reaches its target (DAC)")
    fig.legend(loc="outside lower center", fontsize=8, ncol=4)  # below, not over the channels
    if len(cross):
        step = np.diff(np.unique(cross)).min() if len(np.unique(cross)) > 1 else 1.0
        axh.hist(
            cross,
            bins=np.arange(cross.min() - step / 2, cross.max() + step, step),
            orientation="horizontal",
            color="C0",
            alpha=0.7,
        )
    axh.set_xlabel("Channels")
    how = (
        "the vtrim is fixed in the configuration"
        if fixed
        else f"chosen vtrim: median − {nsigma:g}σ of the channels that reach their target,"
        " but not below the lowest of them"
    )
    fig.suptitle(f"Vtrim of module {imod} ({serials[imod]:04d}) (step 2): {title}\n{how}")
    fig.canvas.manager.set_window_title(f"Vtrim of module {imod}")
    return fig


def plot_run(path, skip=(), save=None, vtrim=None):
    """Make the two figures of the run file ``path``, leaving out the modules
    ``skip``; ``save`` writes figure 1 to that file (png, pdf, ...) and
    figure 2 next to it as <name>_modules.

    With ``vtrim`` (a list of module numbers, may be empty) the vtrim figures
    are made instead: the vtrim per channel of all modules, written to
    ``save``, and one figure for each module in the list, written next to it
    as <name>_m<module>. Returns the figures."""
    path = Path(path).expanduser().absolute()
    if not path.is_file():
        raise SystemExit(missing_run_file(path))
    try:
        title, serials, before, after, vth, trimbits = read_run_file(path)
    except (OSError, KeyError) as e:
        raise SystemExit(f"cannot read {path} as a trimming run file: {e}") from None
    nmod = len(serials)
    modules = [i for i in range(nmod) if i not in skip]
    if not modules:
        raise SystemExit("--skip leaves no modules")
    unknown = sorted(set(vtrim or ()) - set(range(nmod)))
    if unknown:
        raise SystemExit(f"--vtrim: no module {unknown}, the run has modules 0 to {nmod - 1}")
    if skip:
        print("skipping module(s)", sorted(set(skip) & set(range(nmod))))

    if vtrim is not None:
        vt = read_vtrim(path)
        if vt is None:
            if TrimRun(path).has("vtrim", "vtrim"):
                raise SystemExit(
                    f"{path.name} has no vtrim scan to show: the vtrim of every module is fixed in the configuration"
                )
            raise SystemExit(f"{path.name} has no vtrim results (step 2)")
        figures = [("", plot_vtrim(vt, serials, title, modules))]
        figures += [(f"_m{imod:02d}", plot_vtrim_module(vt, serials, title, imod)) for imod in sorted(set(vtrim))]
    else:
        if before is None:
            print("no fits before trimming found")
        if after is None:
            print("no fits after trimming found")
        if all(tb is None for tb in trimbits):
            print("no trimbits found")
        figures = [
            ("", plot(before, after, vth, trimbits, serials, title, modules, TrimRun(path).chanmask)),
            ("_modules", plot_modules(before, after, vth, serials, title, modules)),
        ]
    if save:
        save = Path(save).expanduser().absolute()
        files = [save.with_name(f"{save.stem}{ending}{save.suffix}") for ending, _ in figures]
        for file, (_, figure) in zip(files, figures):
            try:
                figure.savefig(file, dpi=120)
            except OSError as e:
                raise SystemExit(f"cannot write the figure {file}: {e.strerror or e}") from None
        print("wrote", ", ".join(str(file) for file in files))
    return tuple(figure for _, figure in figures)
