# mythencal

Calibration software for the Mythen3 strip detector. It ports the algorithms
from [mythen3tools](https://github.com/slsdetectorgroup/mythen3tools) and adds 
configuration files, faster fitting and step-wise runs. Data is saved using
hdf5, with the counting data compressed with gzip.

!!! warning "Experimental"

    The package is under development; the configuration file and the run
    file format may still change.

## Install

With conda, from the channel `slsdetectorgroup`:

```bash
conda install -c slsdetectorgroup -c conda-forge mythencal
```

One package serves every Python from 3.12 on. It is available where `aare`
is: Linux (x86-64) and macOS (Apple silicon).

With pip, from PyPI:

```bash
pip install mythencal
```

!!! warning "The detector software is not installed with mythencal"

    Neither conda nor pip installs `slsdet`, the Python module of the
    [slsDetectorPackage](https://github.com/slsdetectorgroup/slsDetectorPackage)
    that talks to the detector. It is up to you to make it available in the
    same Python environment, in a version that is compatible with the
    software and firmware of your detector. mythencal works with `slsdet`
    9.2 or later, below 11.

    Analysing and plotting recorded runs works without it.

## Development installation

For working on mythencal (or use non released versions) the easiest way is to 
make an editable installation with pip. 
From a checkout of the [repository](https://github.com/slsdetectorgroup/mythencal) run:

```bash
pip install -e .
```

## Dependencies

mythencal needs Python 3.12 or later. pip and conda install these packages with it:

| Package | Used for |
|---|---|
| [aare](https://github.com/slsdetectorgroup/aare) | fitting the S-curves of the threshold scans |
| [numpy](https://numpy.org) and [scipy](https://scipy.org) | array handling, filtering and the S-curve model |
| [h5py](https://www.h5py.org) | reading and writing the run files |
| [matplotlib](https://matplotlib.org) and [boost-histogram](https://boost-histogram.readthedocs.io) | the figures |
| [pyzmq](https://pyzmq.readthedocs.io) | receiving the data stream from the detector receiver |
| [rich](https://rich.readthedocs.io) | progress bars and the report in the terminal |

Not installed with the package:

- `slsdet`, version 9.2 or later and below 11, to talk to the detector (see the
  warning under [Install](#install)).
- `pytest` to run the tests: `pip install -e ".[test]"`.
- `zensical` and `mkdocstrings-python` to build this documentation:
  `pip install -e ".[docs]"`.

## The command

```text
mythencal trim --example         print an example configuration file
mythencal trim CONFIG.toml       trim the detector using the configuration file CONFIG.toml
mythencal trim CONFIG.toml -a    no detector: compute the results again from the recorded scans
mythencal plot RUN.h5            figures that summarise a trimming run file
mythencal plot RUN.h5 --vtrim    figures that show how the vtrim of each module was chosen
mythencal plot CONFIG.toml       figures for the run file(s) created by a configuration file
mythencal copytrim FROM TO       copy the trimbit files to a settings folder
mythencal copytrim FROM TO -i 10 the same for every energy trimmed with the index 10
mythencal copytrim FROM TO -l    the same for the run with the highest index at every energy
```

## Where to go next

- [Trimming a detector](trimming.md): the steps of a trimming, the
  configuration file and what comes out.
- [Trimming in detail](trimming-details.md): how each step takes its scan,
  computes its result and can be tuned.
- [Configuration file](configuration.md): every key of the TOML file.
- [Trimbit files](trimbit-files.md): the layout of a trimbit file and how
  the files are named.
- [API reference](reference/index.md): the modules, generated from their
  docstrings.
