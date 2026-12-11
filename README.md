# mythencal

Experimental calibration software.

## Development

```bash
pip install -e ".[test,dev]"
pre-commit install    # ruff lints and formats the staged files before each commit
pytest
```

By hand: `ruff check --fix .` and `ruff format .`. The CI checks both and changes nothing.

## Releases

The version is the git tag: `YYYY.M.MICRO`, the micro counting the releases of the month, without
leading zeros (`2026.1.0`). Pushing the tag publishes the release on PyPI, once the CI has passed:

```bash
git tag 2026.12.0
git push origin 2026.12.0
```

Between releases a build has the version of the next release with the commit it was built from,
as `2026.12.1.dev3+gabc1234`: `python -c "import mythencal; print(mythencal.__version__)"`.
