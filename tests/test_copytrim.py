"""``mythencal copytrim``: the trimbit files of a trimming, copied to a
settings folder under the names slsdet loads them by."""
import contextlib
import io
import shutil

import pytest

from mythencal import cli
from mythencal.trimming import copytrim
from test_trimconfig import BASE, NAME, det, quiet, write    # noqa: F401  (det is a fixture)

SERIALS = (100, 101)


@pytest.fixture
def trimmed(tmp_path, det):
    """A finished trimming: configuration file, folder of the run, empty settings folder."""
    config = write(tmp_path)
    quiet(cli.trim, str(config))
    out = tmp_path / "settings"
    out.mkdir()
    return config, tmp_path / "data" / "standard" / "defaultGain", out


def copied(out):
    return sorted(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file())


def run(*args):
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        cli.main(["copytrim", *map(str, args)])
    return text.getvalue()


@pytest.mark.parametrize("kind", ["folder", "run file", "configuration", "folder without run file"])
def test_copies_under_the_names_of_slsdet(trimmed, kind):
    config, folder, out = trimmed
    source = {"folder": folder, "run file": folder / f"{NAME}_5.h5", "configuration": config,
              "folder without run file": folder}[kind]
    originals = {sn: (folder / f"{NAME}_5.sn{sn:04d}").read_bytes() for sn in SERIALS}
    if kind == "folder without run file":
        (folder / f"{NAME}_5.h5").unlink()
    text = run(source, out)
    assert copied(out) == ["standard/8000eV/trim.sn0100", "standard/8000eV/trim.sn0101"]
    for sn in SERIALS:
        assert (out / "standard" / "8000eV" / f"trim.sn{sn:04d}").read_bytes() == originals[sn]
        assert (folder / f"{NAME}_5.sn{sn:04d}").read_bytes() == originals[sn]      # the originals stay
    assert "copied 2 trimbit file(s)" in text
    assert f"{folder / f'{NAME}_5.sn0100'} -> {out / 'standard' / '8000eV' / 'trim.sn0100'}" in text


def test_dry_run_copies_nothing(trimmed):
    config, folder, out = trimmed
    text = run(folder, out, "--dry-run")
    assert copied(out) == [] and "would copy 2 trimbit file(s)" in text and "trim.sn0101" in text


def test_existing_files(trimmed):
    config, folder, out = trimmed
    run(folder, out)
    assert "copied 0 trimbit file(s), 2 already there" in run(folder, out)       # the same again: fine
    target = out / "standard" / "8000eV" / "trim.sn0101"
    target.write_bytes(b"other")
    (out / "standard" / "8000eV" / "trim.sn0100").unlink()
    with pytest.raises(SystemExit, match=r"1 file\(s\) are there already with other contents: .*trim.sn0101"
                                         r".*Nothing was copied.*--force"):
        run(folder, out)
    assert copied(out) == ["standard/8000eV/trim.sn0101"] and target.read_bytes() == b"other"
    assert "replaces another" in run(folder, out, "--force")
    assert target.read_bytes() == (folder / f"{NAME}_5.sn0101").read_bytes()
    assert len(copied(out)) == 2


def test_skip_modules(trimmed):
    config, folder, out = trimmed
    text = run(folder, out, "--skip", 0)
    assert copied(out) == ["standard/8000eV/trim.sn0101"] and "leaving out module 0 (sn0100)" in text
    with pytest.raises(SystemExit, match=r"cannot leave out module\(s\) \[7\]"):
        run(folder, out, "--skip", 7)
    with pytest.raises(SystemExit, match="no trimbit files left"):
        run(folder, out, "--skip", 0, 1)
    (folder / f"{NAME}_5.h5").unlink()
    with pytest.raises(SystemExit, match="only be left out with the run file"):
        run(folder, out, "--skip", 0)


def test_what_cannot_be_copied(trimmed, tmp_path):
    config, folder, out = trimmed
    with pytest.raises(SystemExit, match=f"destination {tmp_path / 'nowhere'} is not an existing folder"):
        run(folder, tmp_path / "nowhere")
    with pytest.raises(SystemExit, match=f"no folder or file {tmp_path / 'nothing'}"):
        run(tmp_path / "nothing", out)
    with pytest.raises(SystemExit, match=f"no trimbit files .* in the folder {out}"):
        run(out, out)

    # the files of a second run in the folder
    for sn in SERIALS:
        shutil.copy(folder / f"{NAME}_5.sn{sn:04d}", folder / f"{NAME}_6.sn{sn:04d}")
    with pytest.raises(SystemExit, match=f"trimbit files of 2 runs: {NAME}_5 .2 files., {NAME}_6 .2 files."):
        run(folder, out)
    run(folder / f"{NAME}_5.h5", out, "--dry-run")                               # the run file tells them apart

    (folder / f"{NAME}_5.sn0101").unlink()
    with pytest.raises(SystemExit, match=r"not found: .*_5.sn0101"):
        run(folder / f"{NAME}_5.h5", out)
    assert copied(out) == []                                                     # not the half of them


def test_gain_modes_of_one_settings_go_to_the_same_place(tmp_path):
    a = copytrim.Source("standard_defaultGain_8000eV_5", tmp_path, [(0, 100, tmp_path / "a.sn0100")])
    b = copytrim.Source("standard_lowGain_8000eV_5", tmp_path, [(0, 100, tmp_path / "b.sn0100")])
    pairs, _ = copytrim.plan_copy([a, b], tmp_path)
    assert pairs[0][1] == pairs[1][1] == tmp_path / "standard" / "8000eV" / "trim.sn0100"
    assert copytrim.destination_folder("highgain_highestGain_1.25e+04eV_103", "x").parts[1:] == \
        ("highgain", "12500eV")
    with pytest.raises(copytrim.CopyError, match="cannot tell the settings"):
        copytrim.destination_folder("trimbits", "x")


def test_stale_trimbit_files_are_pointed_out(trimmed):
    config, folder, out = trimmed
    quiet(cli.trim, str(write(config.parent, steps=["trimbits"], extra="analyze_only = true")))
    assert "are from before an earlier step was run again" in run(folder, out, "--dry-run")


def another_run(folder, name, h5=True):
    """The run of the fixture once more under another name."""
    for suffix in ([".h5"] if h5 else []) + [f".sn{sn:04d}" for sn in SERIALS]:
        shutil.copy(folder / f"{NAME}_5{suffix}", folder / f"{name}{suffix}")


@pytest.mark.parametrize("kind", ["fpath", "run folder", "configuration"])
def test_every_energy_of_an_index(trimmed, kind):
    config, folder, out = trimmed
    another_run(folder, "standard_defaultGain_6000eV_5")
    another_run(folder, "standard_defaultGain_12500eV_5", h5=False)
    another_run(folder, "standard_defaultGain_9000eV_6")              # another index
    another_run(folder, "standard_defaultGain_9000eV_15")
    source = {"fpath": folder.parent.parent, "run folder": folder, "configuration": config}[kind]
    text = run(source, out, "--findex", 5)
    assert copied(out) == [f"standard/{energy}eV/trim.sn{sn:04d}" for energy in (12500, 6000, 8000) for sn in SERIALS]
    assert "copied 6 trimbit file(s)" in text
    assert "copied 0 trimbit file(s), 6 already there" in run(source, out, "-i", 5)


def test_skip_with_an_index(trimmed):
    config, folder, out = trimmed
    another_run(folder, "standard_defaultGain_6000eV_5")
    run(folder, out, "-i", 5, "--skip", 0)
    assert copied(out) == ["standard/6000eV/trim.sn0101", "standard/8000eV/trim.sn0101"]


def test_several_runs_at_one_energy_of_an_index(trimmed):
    """Run files from when the exposure time was in the name."""
    config, folder, out = trimmed
    another_run(folder, "standard_defaultGain_6000eV_200V_100ms_5")
    another_run(folder, "standard_defaultGain_6000eV_200V_300ms_5")
    with pytest.raises(SystemExit, match="index 5 has several runs at one energy: standard_defaultGain_6000eV_200V_"
                                         "100ms_5, standard_defaultGain_6000eV_200V_300ms_5. Copy these with the run"):
        run(folder, out, "-i", 5)
    assert copied(out) == []
    run(folder / "standard_defaultGain_6000eV_200V_300ms_5.h5", out)
    assert copied(out) == ["standard/6000eV/trim.sn0100", "standard/6000eV/trim.sn0101"]


def test_what_cannot_be_copied_with_an_index(trimmed):
    config, folder, out = trimmed
    with pytest.raises(SystemExit, match=f"no run with the index 7 in {folder}"):
        run(folder, out, "-i", 7)
    with pytest.raises(SystemExit, match="is one run: with --findex give the folder"):
        run(folder / f"{NAME}_5.h5", out, "-i", 5)
    # a run that was not trimmed to the end is left out
    other = config.with_name("other.toml")
    other.write_text(write(config.parent, steps=["threshold"]).read_text().replace("energy = 8000", "energy = 6000"))
    quiet(cli.trim, str(other))
    text = run(folder, out, "-i", 5)
    assert "NOTE leaving out standard_defaultGain_6000eV_5: the trimfile step has not been run" in text
    assert copied(out) == ["standard/8000eV/trim.sn0100", "standard/8000eV/trim.sn0101"]


@pytest.mark.parametrize("kind", ["fpath", "run folder", "configuration"])
def test_latest_takes_the_highest_index_of_every_energy(trimmed, kind):
    config, folder, out = trimmed
    another_run(folder, "standard_defaultGain_8000eV_12")
    another_run(folder, "standard_defaultGain_8000eV_7", h5=False)
    another_run(folder, "standard_defaultGain_6000eV_3")
    (folder / "standard_defaultGain_8000eV_12.sn0100").write_bytes(b"index 12")
    source = {"fpath": folder.parent.parent, "run folder": folder, "configuration": config}[kind]
    text = run(source, out, "--latest")
    assert copied(out) == [f"standard/{energy}eV/trim.sn{sn:04d}" for energy in (6000, 8000) for sn in SERIALS]
    assert (out / "standard/8000eV/trim.sn0100").read_bytes() == b"index 12"
    assert "standard_defaultGain_6000eV_3.sn0101" in text and "copied 4 trimbit file(s)" in text
    assert "copied 0 trimbit file(s), 4 already there" in run(source, out, "-l")


def test_latest_passes_over_a_run_without_trimbit_files(trimmed):
    config, folder, out = trimmed
    other = config.with_name("other.toml")
    other.write_text(write(config.parent, steps=["threshold"]).read_text().replace("findex = 5", "findex = 9"))
    quiet(cli.trim, str(other))
    text = run(folder, out, "--latest")
    assert "NOTE leaving out standard_defaultGain_8000eV_9: the trimfile step has not been run" in text
    assert f"{NAME}_5.sn0100 ->" in text and len(copied(out)) == 2

    with pytest.raises(SystemExit):                                              # argparse: one of the two
        run(folder, out, "--latest", "-i", 5)
    with pytest.raises(copytrim.CopyError, match="give one of them"):
        copytrim.find_sources(folder, 5, latest=True)
    with pytest.raises(SystemExit, match="is one run: with --latest give the folder"):
        run(folder / f"{NAME}_5.h5", out, "--latest")
    with pytest.raises(SystemExit, match=f"no run in {out}"):
        run(out, out, "-l")
