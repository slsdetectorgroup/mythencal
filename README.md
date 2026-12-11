# mythencal

Experimental calibration software.

## Install

```bash
conda install -c slsdetectorgroup -c conda-forge mythencal    # or: pip install mythencal
```

## Development

```bash
pip install -e ".[test,dev]"
pre-commit install    # ruff lints and formats the staged files before each commit
pytest
```

By hand: `ruff check --fix .` and `ruff format .`. The CI checks both and changes nothing.

## Releases

The version is the git tag: `YYYY.M.MICRO`, the micro counting the releases of the month, without
leading zeros (`2026.1.0`). Pushing the tag publishes the release on PyPI and, as a conda package, on the channel
`slsdetectorgroup` of anaconda.org, once the CI has passed:

```bash
git tag 2026.12.0
git push origin 2026.12.0
```

Between releases a build has the version of the next release with the commit it was built from,
as `2026.12.1.dev3+gabc1234`: `python -c "import mythencal; print(mythencal.__version__)"`.

The conda package is built from the sdist by [conda-recipe/recipe.yaml](conda-recipe/recipe.yaml): one
package for every platform and Python (noarch). A new dependency goes in `pyproject.toml` and in the recipe.
