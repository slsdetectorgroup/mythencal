"""The ``mythencal`` command.

mythencal trim CONFIG.toml       trim the detector as the file says
mythencal trim CONFIG.toml -a    no detector: compute the results again from the recorded scans
mythencal trim CONFIG.toml -af   the same, also from scans taken with other settings
mythencal trim --example         print an example configuration file
mythencal plot RUN.h5            figures that summarise a trimming run file
mythencal plot RUN.h5 --vtrim    instead, how the vtrim of each module was chosen
mythencal plot CONFIG.toml       the same for the run file(s) of a configuration file
mythencal copytrim FROM TO       copy the trimbit files to a settings folder, named as slsdet loads them
mythencal copytrim FROM TO -i 10 the same for every energy trimmed with the index 10
mythencal copytrim FROM TO -l    the same for the run with the highest index at every energy
"""

import argparse
import sys
from importlib.resources import files

from .trimming import config as trimconfig
from .trimming.run import StepError, missing_run_file

_viewers = []  # scan viewers, kept alive so that the figures stay interactive


def wait_for_figures(message=""):
    """Block until the open figures are closed; Ctrl-C closes them. In an
    interactive session they stay open and the prompt comes back."""
    import matplotlib.pyplot as plt

    if sys.flags.interactive or hasattr(sys, "ps1") or not plt.get_fignums():
        return
    print(message + "Close the figures (or press Ctrl-C) to end.", file=sys.stderr)
    try:
        plt.show()
    except KeyboardInterrupt:
        plt.close("all")


def load_config(path):
    """The configuration file ``path``; ends the program with the full path
    of the file when it cannot be read."""
    from pathlib import Path

    full = Path(path).expanduser().absolute()
    try:
        return trimconfig.load_config(path)
    except FileNotFoundError:
        raise SystemExit(f"Configuration: no file {full}") from None
    except OSError as e:
        raise SystemExit(f"Configuration: cannot read {full}: {e.strerror or e}") from None
    except UnicodeDecodeError:
        raise SystemExit(f"Configuration: {full} is not a text file") from None
    except trimconfig.ConfigError as e:
        raise SystemExit(f"Configuration: {e}") from None


def trim(path, analyze_only=False, force=False):
    """Run the steps of the configuration file for each of its gain modes;
    returns the TrimRun of each. See trimming.config for the file.
    ``analyze_only`` and ``force`` switch on the keys of these names,
    whatever the file says; they do not switch them off."""
    cfg = load_config(path)
    cfg["analyze_only"] = cfg["analyze_only"] or bool(analyze_only)
    cfg["force"] = cfg["force"] or bool(force)

    if not cfg["plot"]:
        import matplotlib

        matplotlib.use("Agg")

    runs = []
    stopped = None
    try:
        if cfg["analyze_only"]:
            from .trimming import analysis  # needs no slsdet

            for gain in cfg["gains"]:
                run, viewers = analysis.analyze_config(cfg, gain)
                runs.append(run)
                _viewers.extend(viewers)
        else:
            from .trimming import acquire, detector

            try:
                det = detector.Detector()
            except detector.SlsdetError as e:
                raise SystemExit(f"mythencal trim: {e}") from None
            rx = acquire.make_receivers(det)
            try:
                for gain in cfg["gains"]:
                    runs.append(acquire.trim_config(det, rx, cfg, gain))
            finally:
                # leave the detector in the default mode
                det.set_gain(det.gain_caps("defaultGain"), "STANDARD")
                det.set_counters([0])
    except StepError as e:
        stopped = f"Stopped: {e}"

    if cfg["plot"]:  # also the figures of the steps before a stop
        wait_for_figures(f"{stopped}\n" if stopped else "")
    if stopped:
        raise SystemExit(stopped)
    return runs


def plot_targets(path, save=None):
    """The run files ``mythencal plot`` is to show, each with the file to save
    its figures to. ``path`` is a run file, or a trimming configuration file
    (.toml), which stands for the run file of each of its gain modes; with
    several gain modes the run name is added to ``save``."""
    from pathlib import Path

    if Path(path).suffix.lower() != ".toml":
        return [(path, save)]
    cfg = load_config(path)
    targets = []
    for gain in cfg["gains"]:
        file = save
        if save and len(cfg["gains"]) > 1:
            file = Path(save)
            file = file.with_name(f"{file.stem}_{trimconfig.run_name(cfg, gain)}{file.suffix}")
        run = trimconfig.run_path(cfg, gain)
        if not run.is_file():
            raise SystemExit(
                f"{missing_run_file(run)}. The file name is made of the settings, gain, energy"
                f" and findex in {cfg['source_file']}"
            )
        targets.append((run, file))
    return targets


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mythencal")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("trim", help="trim the detector as a configuration file says")
    p.add_argument("config", nargs="?", help="configuration file (TOML)")
    p.add_argument("--example", action="store_true", help="print an example configuration file")
    p.add_argument(
        "-a",
        "--analyze-only",
        action="store_true",
        help="no detector: compute the results again from the recorded scans, as analyze_only = true"
        " in the configuration file",
    )
    p.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="with --analyze-only: use scans taken with other settings and replace trimbit files, as"
        " force = true in the configuration file",
    )
    q = sub.add_parser("plot", help="figures that summarise a trimming run file")
    q.add_argument(
        "run",
        help="trimming run file (.h5), or the configuration file (.toml) of the trimming:"
        " the run file of each of its gain modes is shown",
    )
    q.add_argument(
        "--skip",
        type=int,
        nargs="+",
        default=[],
        metavar="MODULE",
        help="module numbers to leave out, e.g. --skip 0 for a control module",
    )
    q.add_argument(
        "--vtrim",
        type=int,
        nargs="*",
        metavar="MODULE",
        help="show how the vtrim was chosen instead: the vtrim at which each channel reaches its"
        " target, all modules in one figure, and one detailed figure for each module number given",
    )
    q.add_argument(
        "--save",
        help="write figure 1 to this file (png, pdf, ...) and figure 2 next to it as"
        " <name>_modules; with --vtrim the figure of all modules, and those of the"
        " named modules as <name>_m<module>",
    )
    q.add_argument("--no-show", action="store_true", help="do not open the figures")
    c = sub.add_parser(
        "copytrim",
        help="copy the trimbit files of a trimming to a settings folder of the detector",
        description="Copy the trimbit files of a trimming to the settings folder of the detector"
        " as <settings>/<energy>eV/trim.sn<serial>, the names slsdet loads them by."
        " Nothing is copied unless every file can be.",
    )
    c.add_argument(
        "source",
        help="where the trimbit files are: the folder with those of one run, a trimming run"
        " file (.h5) or the configuration file (.toml) of the trimming",
    )
    c.add_argument("destination", help="settings folder of the detector (its settingspath); must exist")
    c.add_argument("--skip", type=int, nargs="+", default=[], metavar="MODULE", help="module numbers to leave out")
    which = c.add_mutually_exclusive_group()
    which.add_argument(
        "-l",
        "--latest",
        action="store_true",
        help="copy the trimbit files of every energy, of the run with the highest index that has"
        " them; the source as with --findex",
    )
    which.add_argument(
        "-i",
        "--findex",
        type=int,
        metavar="INDEX",
        help="copy the trimbit files of every energy trimmed with this index of the run (findex);"
        " the source is then the folder of the runs (fpath or a folder in it) or the"
        " configuration file",
    )
    c.add_argument("--force", action="store_true", help="replace files that are there with other contents")
    c.add_argument("--dry-run", action="store_true", help="only print what would be copied")
    args = parser.parse_args(argv)
    if args.command == "copytrim":
        from .trimming import copytrim

        try:
            copytrim.copy_trim_files(
                args.source, args.destination, args.skip, args.force, args.dry_run, args.findex, args.latest
            )
        except copytrim.CopyError as e:
            raise SystemExit(f"copytrim: {e}") from None
    elif args.command == "plot":
        if args.no_show:
            import matplotlib

            matplotlib.use("Agg")
        from .trimming.plot import plot_run

        for run, save in plot_targets(args.run, args.save):
            plot_run(run, args.skip, save, args.vtrim)
        if not args.no_show:
            wait_for_figures()
    elif args.example:
        print(files("mythencal.trimming").joinpath("example.toml").read_text(), end="")
    elif args.config is None:
        p.error("give a configuration file, or --example for one to start from")
    else:
        trim(args.config, analyze_only=args.analyze_only, force=args.force)
