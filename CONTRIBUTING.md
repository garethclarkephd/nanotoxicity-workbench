# Contributing to Nanotoxicity Workbench

Contributions are welcome under this repository's dual licence:

- **Code** (`src/`, `tests/`, `evals/graders/`, `evals/runner.py`, `scripts/`): [Apache License 2.0](LICENSE).
- **Documentation, tutorials, figures, and evaluation task definitions** (`docs/`, `tutorials/`, `assets/`, `evals/tasks/`): CC-BY-4.0.

See [NOTICE](NOTICE) for full scope details.

## Development Setup & Verification

This repository uses [`uv`](https://docs.astral.sh/uv/) with Python 3.12+.

1. **Install core and development dependencies:**
   ```bash
   uv sync
   ```
   Two optional groups install `umap-learn` (`extras`) and `zarr` with `h5py` (`arrays`). Nothing in the core package imports them yet:
   ```bash
   uv sync --extra extras --extra arrays
   ```

2. **Lint and check formatting:**
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   ```

3. **Run tests:**
   ```bash
   uv run pytest -q
   ```

4. **Check the installation:**
   ```bash
   uv run nanotox doctor
   ```

## Data Provenance & Licence Rules

- **Public data:** Every external dataset referenced in `tutorials/` or `evals/` needs a verified open licence and an entry in `data/manifests/v01_sources.yaml` marked `data_origin: real_public`. Record its checksum (`pending_fetch` until the file has been downloaded once), licence, redistribution rule, and required attribution there, in [docs/DATA_LICENCES.md](docs/DATA_LICENCES.md), and in [NOTICE](NOTICE).
- **Synthetic data:** Generated data is marked `data_origin = "unit_test_synthetic"` and belongs in `tests/unit/`, where it is used to check equations, unit conversions, and schema rules. Tutorial 02 is the one exception: it needs a multimodal measurement table for which no openly licensed source has been audited yet, and its synthetic fixture is labelled as such in the notebook. Do not report synthetic or example values as experimental results.

## Commit & Repository Hygiene

- Write concise conventional commit messages (e.g., `feat(geometry): ...`, `fix(qc): ...`).
- Do **not** include `Co-Authored-By` trailers in commit messages.
- Do **not** commit local filesystem paths, machine-specific configs, API keys, credentials, or unverified third-party data files.
