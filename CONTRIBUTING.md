# Contributing to tiny-voca-de

Contributions are welcome.

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[onnx,dev]'
npm ci
```

## Running Checks

Before opening a pull request, run the linter and unit tests:

```bash
ruff check .
TINY_VOCA_FRONTEND=espeak PYTHONPATH=src:tests python -m unittest discover -s tests -v
```

## Guidelines

- Keep changes focused and include tests for bug fixes or new behavior.
- Do not modify the frozen phoneme inventory (`src/tiny_voca/de_symbols.json`) unless regenerating and validating the model alignment.
- Follow the Apache-2.0 license and upstream attribution requirements in `NOTICE`.
