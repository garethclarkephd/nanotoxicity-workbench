# Contributing to Nanotoxicity Workbench

Contributions are welcome under the terms of the [Apache License 2.0](LICENSE).

## Development Setup & Verification

This repository uses [`uv`](https://docs.astral.sh/uv/) targeting Python 3.12+.

1. **Install core and development dependencies:**
   ```bash
   uv sync
   ```
   To include optional embedding or multi-dimensional array backends:
   ```bash
   uv sync --extra extras --extra arrays
   ```

2. **Run the linter:**
   ```bash
   uv run ruff check .
   ```

3. **Run the test suite:**
   ```bash
   uv run pytest -q
   ```

4. **Verify clean-machine readiness:**
   ```bash
   uv run nanotox doctor
   ```

## Data Provenance & Licence Rules

- **Real public data in showcases and benchmarks:** All datasets referenced in `tutorials/` and `evals/` must be licence-verified open scientific data (`data_origin = "real_public"`), recorded with checksums, licences, redistribution policy, and required attributions in `docs/DATA_LICENCES.md` and `NOTICE`.
- **Synthetic fixtures strictly in unit tests:** Synthetic or toy fixtures (`data_origin = "unit_test_synthetic"`) are allowed **only** inside `tests/unit/` to verify mathematical, physical, and schema invariants. Never use invented data in tutorials, evaluations, or reported scientific findings.

## Commit & Repository Hygiene

- Use concise conventional commit messages (for example, `feat(geometry): ...` or `fix(qc): ...`).
- **No `Co-Authored-By` trailers** in commit messages.
- **No local paths or secrets:** Never commit local absolute filesystem paths, machine-specific configuration, API keys, credentials, or unverified third-party data files.
