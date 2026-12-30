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
   Optional extras add UMAP (`extras`) and multi-dimensional array backends (`arrays`):
   ```bash
   uv sync --extra extras --extra arrays
   ```

2. **Lint:**
   ```bash
   uv run ruff check .
   ```

3. **Run tests:**
   ```bash
   uv run pytest -q
   ```

4. **Check clean-machine readiness:**
   ```bash
   uv run nanotox doctor
   ```

## Data Provenance & Licence Rules

- **Real public data for tutorials and benchmarks:** Every dataset referenced in `tutorials/` and `evals/` must be licence-verified open scientific data (`data_origin = "real_public"`), recorded with checksums (or `pending_fetch` until live download), licences, redistribution rules, and required attributions in [docs/DATA_LICENCES.md](docs/DATA_LICENCES.md) and [NOTICE](NOTICE).
- **Synthetic fixtures strictly for unit tests:** Synthetic or toy data (`data_origin = "unit_test_synthetic"`) belong **only** in `tests/unit/` to verify math, physics, and schema invariants. Never use invented data in tutorials, evaluations, or reported scientific results.

## Commit & Repository Hygiene

- Write concise conventional commit messages (e.g., `feat(geometry): ...`, `fix(qc): ...`).
- Do **not** include `Co-Authored-By` trailers in commit messages.
- Do **not** commit local filesystem paths, machine-specific configs, API keys, credentials, or unverified third-party data files.
