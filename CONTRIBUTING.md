# Contributing to Nanotoxicity Workbench

Contributions are accepted under the repository's dual licence:

- **Code** (`src/`, `tests/`, `evals/graders/`, `evals/runner.py`, `scripts/`): [Apache License 2.0](LICENSE).
- **Documentation, tutorials, figures, and evaluation task definitions** (`docs/`, `tutorials/`, `assets/`, `evals/tasks/`): [CC-BY-4.0](LICENSE-CC-BY-4.0).

See [NOTICE](NOTICE) for full attribution and licence scope.

## Development Setup & Verification

Development requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

1. **Install core and development dependencies:**
   ```bash
   uv sync
   ```
   Two optional dependency groups install `umap-learn` (`extras`) and `zarr` with `h5py` (`arrays`); neither is imported by the core package yet:
   ```bash
   uv sync --extra extras --extra arrays
   ```

2. **Run linting and format checks:**
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   ```

3. **Run the test suite:**
   ```bash
   uv run pytest -q
   ```

4. **Run the installation smoke check:**
   ```bash
   uv run nanotox doctor
   ```
5. **Run the reviewer checklist** for documentation, licence, version, and science checks (see [scripts/review/README.md](scripts/review/README.md)):
   ```bash
   uv run python scripts/review/review.py --all
   ```

Add user-visible changes to [CHANGELOG.md](CHANGELOG.md).


## Data Provenance & Licence Rules

- **Public data:** Every external dataset referenced in `tutorials/` or `evals/` must carry a verified open licence compatible with redistribution and attribution, along with an entry in `data/manifests/v01_sources.yaml` marked `data_origin: real_public`. Record its SHA-256 checksum (`pending_fetch` only until verified from a live download), licence terms, redistribution policy, and required citation in the manifest, in [docs/DATA_LICENCES.md](docs/DATA_LICENCES.md), and in [NOTICE](NOTICE).
- **Synthetic data:** Generated test inputs must be tagged `data_origin = "unit_test_synthetic"` and kept under `tests/unit/` to verify analytical equations, unit conversions, and schema invariants. Tutorial 02 is the single documented exception: because no openly licensed dataset covering all six characterization modalities for one core-shell series has been audited yet, it generates a synthetic multimodal fixture and labels it explicitly. Never present synthetic or illustrative values as experimental measurements.

## Commit & Repository Hygiene

- Use concise conventional commit messages (for example `feat(geometry): ...` or `fix(qc): ...`).
- Do **not** include `Co-Authored-By` trailers in commit messages.
- Do **not** commit local filesystem paths, machine-specific configuration, API keys, credentials, or unverified third-party data files.
