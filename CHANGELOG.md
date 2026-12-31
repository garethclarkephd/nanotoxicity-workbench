# Changelog

Notable changes in each release. Planned work is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Unreleased

### Added
- `mcp_config.json`, so that installing the plugin in Google Antigravity registers the MCP server as well as the six skills.
- Antigravity install steps in the README.

### Changed
- `plugin.json` follows the Antigravity plugin schema. The server command moved to `mcp_config.json`, and the tool list is now defined only in `mcp_server.py`.

## 1.0.0 — 2026-12-30

### Added
- Live model executors for the evaluation runner: direct HTTPS APIs (`--executor live`, with in-process MCP tool loops), subscription-authenticated CLIs (`--executor subscription`), and custom CLI templates (`--executor cli`). The default stays `dry-run`.
- JSON answer contracts, incremental checkpoint resume, and parallel workers in `evals/runner.py`.
- Live ablation results for `claude-sonnet-5-5` and `gemini-helium` in [`evals/reports/v1.0.0/`](evals/reports/v1.0.0/README.md).
- Remote GPU adapters gain an opt-in live lifecycle: SHA-256 checks on local inputs, `scp` staging (including cross-drive Windows paths), `sacct` polling, and `sha256sum` artifact verification.
- `evaluate_applicability_domain` accepts `groups`, which fits the limits on replicate-group centroids so technical replicates do not inflate the calibration sample size.
- CI installs the built wheel and checks it outside the repository.
- A narrated walkthrough video, attached to the GitHub release, and a "Known limitations" section in the README.

### Changed
- Requires `mcp>=2.0`, with a fallback for the `mcp` 1.x server class.
- A live remote GPU job is badged `mechanistic_model` only when its artifacts carry verified SHA-256 digests; otherwise it is badged `unavailable`.
- The scientist pilot sessions moved to after `v1.0.0` (see [docs/PILOT_FEEDBACK.md](docs/PILOT_FEEDBACK.md)).

### Fixed
- Windows pipe-handle hangs when the evaluation runner calls CLI subprocesses.
- Documentation: replaced a dead OECD link and corrected the repository layout in `docs/ARCHITECTURE.md`.

## 0.2.0

### Added
- `Fe3O4@Au@thiol-PEG-ligand` benchmark particle, and ApoA1, IgG1 Fc, and fibrinogen in the serum corona panel.
- XPS/FTIR and VSM quality control.
- SSH+Docker and Slurm adapters that plan GPU jobs, in dry-run mode by default.
- Adverse outcome pathway reports, with verified AOP-Wiki reference metadata.
- Two skills (`corona-structure-interface`, `nanotox-aop-reporting`) and four MCP tools, for totals of six and ten.
- Eight evaluation tasks, for a total of 20, and Tutorials 02 and 03.
- `nanotox fetch`, `nanotox doctor --compile-bytecode`, and the reviewer checklist in `scripts/review/`.
- SHA-256 checksums from live downloads for all 27 data sources.

### Changed
- Scientific packages load on first use, which shortens MCP server startup.

## 0.1.0

First tagged release: core-shell geometry, RDKit ligand sterics, DLS/TEM/XRD/bioassay quality control, grouped multivariate analysis, corona electrostatics, a toxicity scorecard, an MCP server with six tools, four skills, 12 evaluation tasks, and Tutorial 01.
