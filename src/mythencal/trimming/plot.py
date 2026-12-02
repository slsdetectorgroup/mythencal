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
"""

from pathlib import Path

import numpy as np

from .run import NCHAN, TrimRun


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
    return [(v, label, color) for v, label, color in
            ((before, "before", "C0"), (after, "after", "C3")) if v is not None]


def plot_threshold_per_channel(ax, before, after, vth, modules):
    """Fitted threshold of every channel, the modules side by side."""
    sets = threshold_sets(before, after)
    chan = np.concatenate([m * NCHAN + np.arange(NCHAN) for m in modules])
    for v, label, color in sets:
        flat = v[modules].ravel()
        ax.plot(chan[flat > 0], flat[flat > 0], ".", markersize=1, color=color, label=label)
    if after is not None:
        for imod in modules:
            if vth[imod] is not None:
                ax.hlines(vth[imod], imod * NCHAN, (imod + 1) * NCHAN, color="k", lw=0.8,
                          label="target threshold" if imod == modules[0] else None)
    module_lines(ax, modules)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Fitted threshold (DAC)")
    ax.set_title("Threshold per channel: before (step 1) and after trimming (step 5)")
    if sets:
        ax.legend(markerscale=8, loc="lower left", ncol=3)


def plot(before, after, vth, trimbits, serials, title, modules):
    """Figure 1: thresholds, their spread per module and the trimbits."""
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
        ax.bar(mods + (i - (len(sets) - 1) / 2) * width, [spread(v[i][v[i] > 0]) for i in modules], width,
               color=color, alpha=0.7, label=label)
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
        cmap = plt.get_cmap("tab20")      # 20 distinct colours, repeats beyond that
        ax.hist([trimbits[i] for i in have], bins=np.arange(-0.5, 64.5), stacked=True,
                color=[cmap(i % 20) for i in have],
                label=[f"{i} ({serials[i]:04d})" for i in have])
        ax.legend(title="Module", fontsize=7, ncol=2)
    ax.set_xlabel("Trimbit")
    ax.set_ylabel("Channels")
    ax.set_title("Trimbit distribution (step 3)")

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
        lo, hi = np.percentile(allv, [0.1, 99.9])       # a few stray channels do not set the range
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
        first.set_ylim(top=first.get_ylim()[1] * 1.3)    # room for the legends

    fig.suptitle(f"Threshold dispersion per module, before (step 1) and after trimming (step 5): {title}\n"
                 "legend: median and half 16-84% range, DAC; black line: target threshold", fontsize=10)
    fig.canvas.manager.set_window_title("Threshold dispersion per module")
    return fig


def plot_run(path, skip=(), save=None):
    """Make the two figures of the run file ``path``, leaving out the modules
    ``skip``. ``save`` writes figure 1 to that file (png, pdf, ...) and
    figure 2 next to it as <name>_modules. Returns the figures."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise SystemExit(f"no trimming run file {path}")
    title, serials, before, after, vth, trimbits = read_run_file(path)
    nmod = len(serials)
    modules = [i for i in range(nmod) if i not in skip]
    if not modules:
        raise SystemExit("--skip leaves no modules")
    if skip:
        print("skipping module(s)", sorted(set(skip) & set(range(nmod))))
    if before is None:
        print("no fits before trimming found")
    if after is None:
        print("no fits after trimming found")
    if all(tb is None for tb in trimbits):
        print("no trimbits found")

    fig = plot(before, after, vth, trimbits, serials, title, modules)
    fig_modules = plot_modules(before, after, vth, serials, title, modules)
    if save:
        save = Path(save)
        modules_file = save.with_name(f"{save.stem}_modules{save.suffix}")
        fig.savefig(save, dpi=120)
        fig_modules.savefig(modules_file, dpi=120)
        print("wrote", save, "and", modules_file)
    return fig, fig_modules
