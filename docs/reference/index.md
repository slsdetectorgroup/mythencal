# API reference

These pages are generated from the docstrings of the source. Each module
opens with a description of what it is for; start there.

## Trimming

| Module | What it does |
|---|---|
| [`trimming.config`](trimming/config.md) | The configuration file of a trimming (TOML) and its checks |
| [`trimming.run`](trimming/run.md) | The HDF5 run file: configuration, recorded scans and results |
| [`trimming.acquire`](trimming/acquire.md) | Detector side: records the scans and drives the steps |
| [`trimming.analysis`](trimming/analysis.md) | Analysis side: turns the recorded scans into results, without detector |
| [`trimming.detector`](trimming/detector.md) | The Mythen3 as the trimming uses it; the only module that imports slsdet |
| [`trimming.report`](trimming/report.md) | What a trimming prints: tables, warnings and the summary |
| [`trimming.plot`](trimming/plot.md) | The figures of `mythencal plot` |
| [`trimming.trimfile`](trimming/trimfile.md) | The trimbit file of a module |
| [`trimming.copytrim`](trimming/copytrim.md) | Copies trimbit files to a settings folder (`mythencal copytrim`) |

## General

| Module | What it does |
|---|---|
| [`fit_scurve`](fit_scurve.md) | S-curve fits of threshold scans, with the automatic noise cut |
| [`plot_scan`](plot_scan.md) | Interactive viewer for scans |
| [`cli`](cli.md) | The `mythencal` command |
| [`zmqreceiver`](zmqreceiver.md) | Receives the frames the detector streams |
