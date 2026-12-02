"""The ``mythencal`` command.

    mythencal trim CONFIG.toml       trim the detector as the file says
    mythencal trim --example         print an example configuration file
    mythencal plot RUN.h5            figures that summarise a trimming run file
    mythencal plot RUN.h5 --vtrim    instead, how the vtrim of each module was chosen
"""

import argparse
import sys
from importlib.resources import files

from .trimming import config as trimconfig
from .trimming.run import StepError

_viewers = []   # scan viewers, kept alive so that the figures stay interactive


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


def trim(path):
    """Run the steps of the configuration file for each of its gain modes;
    returns the TrimRun of each. See trimming.config for the file."""
    try:
        cfg = trimconfig.load_config(path)
    except FileNotFoundError:
        raise SystemExit(f"Configuration: no file {path}")
    except trimconfig.ConfigError as e:
        raise SystemExit(f"Configuration: {e}")

    if not cfg["plot"]:
        import matplotlib
        matplotlib.use("Agg")

    runs = []
    stopped = None
    try:
        if cfg["analyze_only"]:
            from .trimming import analysis               # needs no slsdet
            for gain in cfg["gains"]:
                run, viewers = analysis.analyze_config(cfg, gain)
                runs.append(run)
                _viewers.extend(viewers)
        else:
            from .trimming import acquire, detector
            det = detector.Detector()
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

    if cfg["plot"]:                  # also the figures of the steps before a stop
        wait_for_figures(f"{stopped}\n" if stopped else "")
    if stopped:
        raise SystemExit(stopped)
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mythencal")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("trim", help="trim the detector as a configuration file says")
    p.add_argument("config", nargs="?", help="configuration file (TOML)")
    p.add_argument("--example", action="store_true", help="print an example configuration file")
    q = sub.add_parser("plot", help="figures that summarise a trimming run file")
    q.add_argument("run", help="trimming run file (.h5)")
    q.add_argument("--skip", type=int, nargs="+", default=[], metavar="MODULE",
                   help="module numbers to leave out, e.g. --skip 0 for a control module")
    q.add_argument("--vtrim", type=int, nargs="*", metavar="MODULE",
                   help="show how the vtrim was chosen instead: the vtrim at which each channel reaches its"
                        " target, all modules in one figure, and one detailed figure for each module number given")
    q.add_argument("--save", help="write figure 1 to this file (png, pdf, ...) and figure 2 next to it as"
                                  " <name>_modules; with --vtrim the figure of all modules, and those of the"
                                  " named modules as <name>_m<module>")
    q.add_argument("--no-show", action="store_true", help="do not open the figures")
    args = parser.parse_args(argv)
    if args.command == "plot":
        if args.no_show:
            import matplotlib
            matplotlib.use("Agg")
        from .trimming.plot import plot_run
        plot_run(args.run, args.skip, args.save, args.vtrim)
        if not args.no_show:
            wait_for_figures()
    elif args.example:
        print(files("mythencal.trimming").joinpath("example.toml").read_text(), end="")
    elif args.config is None:
        p.error("give a configuration file, or --example for one to start from")
    else:
        trim(args.config)
