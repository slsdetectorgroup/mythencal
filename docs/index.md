# mythencal

Calibration software for the Mythen3 strip detector. At present it does one
thing: **trimming**, the equalisation of the thresholds of all channels of a
module, from a configuration file and with a record of every scan it took.

!!! warning "Experimental"

    The package is under development; the configuration file and the run
    file format may still change.

## Install

From a checkout of the [repository](https://github.com/slsdetectorgroup/mythencal):

```bash
pip install -e ".[detector]"
```

The `detector` extra installs `slsdet`, which is only needed on the machine
that talks to the detector. Analysing and plotting recorded runs works
without it.

## The command

```text
mythencal trim CONFIG.toml       trim the detector as the file says
mythencal trim CONFIG.toml -a    no detector: compute the results again from the recorded scans
mythencal trim --example         print an example configuration file
mythencal plot RUN.h5            figures that summarise a trimming run file
mythencal plot RUN.h5 --vtrim    instead, how the vtrim of each module was chosen
mythencal plot CONFIG.toml       the same for the run file(s) of a configuration file
mythencal copytrim FROM TO       copy the trimbit files to a settings folder
mythencal copytrim FROM TO -i 10 the same for every energy trimmed with the index 10
mythencal copytrim FROM TO -l    the same for the run with the highest index at every energy
```

## Where to go next

- [Trimming a detector](trimming.md): the steps of a trimming, the
  configuration file and what comes out.
- [Configuration file](configuration.md): every key of the TOML file.
- [API reference](reference/index.md): the modules, generated from their
  docstrings.
