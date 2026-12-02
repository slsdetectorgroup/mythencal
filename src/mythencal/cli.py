"""The ``mythencal`` command.

    mythencal trim CONFIG.toml       trim the detector as the file says
    mythencal trim --example         print an example configuration file
"""

import argparse
import sys
from importlib.resources import files

from .trimming import config as trimconfig
from .trimming.run import StepError

_viewers = []   # scan viewers, kept alive so that the figures stay interactive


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
        raise SystemExit(f"Stopped: {e}")

    if cfg["plot"] and not (sys.flags.interactive or hasattr(sys, "ps1")):
        import matplotlib.pyplot as plt
        plt.show()
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mythencal")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("trim", help="trim the detector as a configuration file says")
    p.add_argument("config", nargs="?", help="configuration file (TOML)")
    p.add_argument("--example", action="store_true", help="print an example configuration file")
    args = parser.parse_args(argv)
    if args.example:
        print(files("mythencal.trimming").joinpath("example.toml").read_text(), end="")
    elif args.config is None:
        p.error("give a configuration file, or --example for one to start from")
    else:
        trim(args.config)
