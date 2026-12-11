# mythencal

Experimental calibration software.

## Development

```bash
pip install -e ".[test,dev]"
pre-commit install    # ruff lints and formats the staged files before each commit
pytest
```

By hand: `ruff check --fix .` and `ruff format .`. The CI checks both and changes nothing.
