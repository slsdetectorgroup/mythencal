"""Copy the trimbit files of a trimming to a settings folder of the detector,
with the names slsdet loads them by (``mythencal copytrim``).

The trimfile step writes, next to the run file,

    <settings>_<gain>_<energy>eV_<findex>.sn<serial>

and slsdet loads from the folder its ``settingspath`` points to

    <settingspath>/<settings>/<energy>eV/trim.sn<serial>

The settings and the energy are taken from the name of the files. Nothing is
copied unless every file can be: a file that is missing, two files that go to
the same place or a file that is there already with other contents stop it
before the first copy.

With the index of the run (``--findex``) the trimbit files of every energy
that was trimmed under that index are copied, with ``--latest`` those of the
run with the highest index at every energy.

This module needs no detector.
"""

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from . import config as trimconfig
from .run import TrimRun, missing_run_file

# <settings>_<gain>_<energy>eV_<findex>
RUN_NAME = re.compile(r"(?P<settings>[a-z]+)_(?P<gain>[A-Za-z]+)_(?P<energy>[0-9.]+(?:e[+-]?[0-9]+)?)eV_(?:.+_)?[0-9]+")
RUN_INDEX = re.compile(r".+_(?P<findex>[0-9]+)")
TRIM_FILE = re.compile(r"(?P<base>.+)\.sn(?P<serial>[0-9]+)")


class CopyError(ValueError):
    """The trimbit files cannot be copied."""


class NoTrimFiles(CopyError):
    """The trimfile step of a run has not been run."""


@dataclass
class Source:
    """The trimbit files of one run: ``files`` are (module number or None,
    serial number, path), ``base`` the name they share."""

    base: str
    folder: Path
    files: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def destination_folder(base, output):
    """<output>/<settings>/<energy>eV for trimbit files named ``base``."""
    m = RUN_NAME.fullmatch(base)
    if not m:
        raise CopyError(
            f"cannot tell the settings and the energy from the name {base}: expected"
            " <settings>_<gain>_<energy>eV_<findex>"
        )
    if m["settings"] not in trimconfig.SETTINGS:
        raise CopyError(
            f"{base}: unknown settings '{m['settings']}', the settings are {', '.join(trimconfig.SETTINGS)}"
        )
    return Path(output) / m["settings"] / f"{int(round(float(m['energy'])))}eV"


def _run_source(path):
    """The trimbit files of the run file ``path``, which are next to it."""
    path = Path(path).expanduser().absolute()
    if not path.is_file():
        raise CopyError(missing_run_file(path))
    try:
        run = TrimRun(path)
        serials = [int(sn) for sn in run.serials]
        status = run.status("trimfile")
    except (OSError, KeyError) as e:
        raise CopyError(f"cannot read {path} as a trimming run file: {e}") from e
    source = Source(path.stem, path.parent)
    if status == "missing":
        raise NoTrimFiles(f"{path}: the trimfile step has not been run, there are no trimbit files to copy")
    if status == "stale":
        source.notes.append(
            f"NOTE {path.name}: the trimbit files are from before an earlier step was run"
            " again; run the trimfile step to write them anew"
        )
    source.files = [(imod, sn, path.parent / f"{path.stem}.sn{sn:04d}") for imod, sn in enumerate(serials)]
    return source


def _folder_sources(folder):
    """The trimbit files in ``folder``, which must be of one run. With the
    run file of that name in the folder they are taken from it."""
    folder = Path(folder).expanduser().absolute()
    found = {}
    for f in sorted(folder.iterdir()):
        m = TRIM_FILE.fullmatch(f.name)
        if m and f.is_file():
            found.setdefault(m["base"], []).append((None, int(m["serial"]), f))
    if not found:
        raise CopyError(f"no trimbit files (<name>.sn<serial>) in the folder {folder}")
    if len(found) > 1:
        raise CopyError(
            f"the folder {folder} has the trimbit files of {len(found)} runs: "
            + ", ".join(f"{base} ({len(files)} files)" for base, files in found.items())
            + ". Give the run file (.h5) of the one to copy"
        )
    ((base, files),) = found.items()
    if (folder / f"{base}.h5").is_file():
        return [_run_source(folder / f"{base}.h5")]
    return [Source(base, folder, files)]


def _energy(base):
    return int(round(float(RUN_NAME.fullmatch(base)["energy"])))


def _index_sources(folders, findex=None):
    """The trimbit files of the runs in ``folders`` and the folders in them,
    one Source for each settings, gain mode and energy: of the run with the
    index ``findex``, or without one of the run with the highest index that
    has trimbit files. A run without trimbit files is left out with a note."""
    found = {}  # (folder, base) -> [has run file, trimbit files]
    for folder in folders:
        for f in sorted(Path(folder).rglob("*")):
            m = TRIM_FILE.fullmatch(f.name)
            base = m["base"] if m else f.stem if f.suffix == ".h5" else None
            index = base and RUN_NAME.fullmatch(base) and RUN_INDEX.fullmatch(base)
            if not index or findex not in (None, int(index["findex"])) or not f.is_file():
                continue
            entry = found.setdefault((f.parent, base), [False, []])
            if m:
                entry[1].append((None, int(m["serial"]), f))
            else:
                entry[0] = True
    where = ", ".join(str(folder) for folder in folders)
    runs = "run" if findex is None else f"run with the index {findex}"
    if not found:
        raise CopyError(f"no {runs} in {where}")

    def source(folder, base):
        """The Source of a run, None without trimbit files."""
        has_run, files = found[folder, base]
        if has_run:
            try:
                return _run_source(folder / f"{base}.h5")
            except NoTrimFiles:
                if not files:
                    return None
        return Source(base, folder, files)

    groups = {}  # (settings, gain, energy) -> index -> (folder, base)
    for folder, base in found:
        m = RUN_NAME.fullmatch(base)
        index = int(RUN_INDEX.fullmatch(base)["findex"])
        groups.setdefault((m["settings"], m["gain"], _energy(base)), {}).setdefault(index, []).append((folder, base))
    sources, notes = [], []
    for key in sorted(groups, key=lambda k: (k[0], k[2], k[1])):
        for index in sorted(groups[key], reverse=True):
            taken = [(base, source(folder, base)) for folder, base in groups[key][index]]
            notes += [f"NOTE leaving out {base}: the trimfile step has not been run" for base, s in taken if s is None]
            taken = [(base, s) for base, s in taken if s is not None]
            if len(taken) > 1:
                raise CopyError(
                    f"the index {index} has several runs at one energy: "
                    + ", ".join(base for base, _ in taken)
                    + ". Copy these with the run file (.h5) of the one to take"
                )
            if taken:
                sources.append(taken[0][1])
                break
    if not sources:
        raise CopyError(f"no {runs} in {where} has trimbit files: " + "; ".join(notes))
    sources[0].notes[:0] = notes
    return sources


def _load_config(path):
    try:
        return trimconfig.load_config(path)
    except FileNotFoundError:
        raise CopyError(f"no configuration file {path}") from None
    except (OSError, UnicodeDecodeError) as e:
        raise CopyError(f"cannot read the configuration file {path}: {getattr(e, 'strerror', None) or e}") from e
    except trimconfig.ConfigError as e:
        raise CopyError(str(e)) from e


def find_sources(path, findex=None, latest=False):
    """The trimbit files ``path`` stands for, one Source per run: a folder
    with the trimbit files of one run, a run file (.h5) or a trimming
    configuration file (.toml, every gain mode of it).

    With ``findex`` every run of that index, whatever its energy, in the
    folder ``path`` and the folders in it, or in the run folders of the
    configuration file ``path``. With ``latest`` the run with the highest
    index at every energy, found in the same places."""
    path = Path(path).expanduser().absolute()
    if latest and findex is not None:
        raise CopyError("--latest takes the highest index of every energy, --findex one index: give one of them")
    if findex is None and not latest:
        if path.is_dir():
            return _folder_sources(path)
        if path.suffix.lower() == ".toml":
            cfg = _load_config(path)
            return [_run_source(trimconfig.run_path(cfg, gain)) for gain in cfg["gains"]]
        if not path.exists():
            raise CopyError(f"no folder or file {path}")
        return [_run_source(path)]
    if path.is_dir():
        return _index_sources([path], findex)
    if path.suffix.lower() == ".toml":
        cfg = _load_config(path)
        folders = list(dict.fromkeys(trimconfig.run_folder(cfg, gain).absolute() for gain in cfg["gains"]))
        return _index_sources([f for f in folders if f.is_dir()] or folders, findex)
    if not path.exists():
        raise CopyError(f"no folder or file {path}")
    raise CopyError(
        f"{path} is one run: with {'--latest' if latest else '--findex'} give the folder of the runs"
        " or the configuration file"
    )


def plan_copy(sources, output, skip=()):
    """(source file, destination file) of every trimbit file to copy, and
    the notes to print."""
    skip = set(skip)
    pairs, notes = [], []
    for source in sources:
        notes += source.notes
        if skip and any(imod is None for imod, _, _ in source.files):
            raise CopyError(
                f"modules can only be left out with the run file: {source.folder} has the trimbit"
                f" files of {source.base} but not {source.base}.h5, which numbers the modules"
            )
        unknown = sorted(skip - {imod for imod, _, _ in source.files})
        if unknown:
            raise CopyError(
                f"cannot leave out module(s) {unknown}: {source.base} has modules 0 to {len(source.files) - 1}"
            )
        folder = destination_folder(source.base, output)
        for imod, serial, file in source.files:
            if imod in skip:
                notes.append(f"leaving out module {imod} (sn{serial:04d})")
            else:
                pairs.append((file, folder / f"trim.sn{serial:04d}"))
    if not pairs:
        raise CopyError("no trimbit files left to copy")
    return pairs, notes


def copy_trim_files(source, output, skip=(), force=False, dry_run=False, findex=None, latest=False):
    """Copy the trimbit files of ``source`` (see find_sources) to the
    settings folder ``output`` as <settings>/<energy>eV/trim.sn<serial>,
    leaving out the module numbers ``skip``. A file that is there with other
    contents is only replaced with ``force``; ``dry_run`` only prints what
    would be copied. With ``findex`` the runs of that index at every energy
    are copied, with ``latest`` the run with the highest index at every
    energy. Returns the (source, destination) pairs."""
    output = Path(output).expanduser().absolute()
    if not output.is_dir():
        raise CopyError(f"the destination {output} is not an existing folder")
    pairs, notes = plan_copy(find_sources(source, findex, latest), output, skip)

    missing = [str(src) for src, _ in pairs if not src.is_file()]
    if missing:
        raise CopyError("trimbit file(s) not found: " + ", ".join(missing))
    seen = {}
    for src, dst in pairs:
        if dst in seen:
            raise CopyError(
                f"{seen[dst]} and {src} both go to {dst}: slsdet keeps one set of trimbit files"
                " for each settings and energy, whatever the gain mode. Copy one of them"
            )
        seen[dst] = src

    state = {}
    for src, dst in pairs:
        if dst.is_dir():
            raise CopyError(f"{dst} is a folder")
        if not dst.exists():
            state[dst] = "new"
        elif dst.read_bytes() == src.read_bytes():
            state[dst] = "unchanged"
        else:
            state[dst] = "replaced"
    differ = [str(dst) for dst in state if state[dst] == "replaced"]
    if differ and not force:
        raise CopyError(
            f"{len(differ)} file(s) are there already with other contents: "
            + ", ".join(differ)
            + ". Nothing was copied; use --force to replace them"
        )

    for note in notes:
        print(note)
    for src, dst in pairs:
        label = {"new": "", "unchanged": "  (already there, the same)", "replaced": "  (replaces another)"}
        print(f"{src} -> {dst}{label[state[dst]]}")
        if dry_run or state[dst] == "unchanged":
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        except OSError as e:
            raise CopyError(f"cannot write {dst}: {e.strerror or e}") from e
    count = sum(1 for dst in state if state[dst] != "unchanged")
    same = len(pairs) - count
    print(
        f"{'would copy' if dry_run else 'copied'} {count} trimbit file(s)" + (f", {same} already there" if same else "")
    )
    return pairs
