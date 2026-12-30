# Parallel-Agent TDD Implementation Plan

**Companion docs:** [docs/DECISION_RECORD.md](DECISION_RECORD.md) · [docs/ARCHITECTURE.md](ARCHITECTURE.md) · [docs/ROADMAP.md](ROADMAP.md)

This plan specifies the wave-by-wave, test-driven implementation graph for `nanotox_workbench`. Tasks reference **abstract capability tiers** (`T0_COORD`–`T3_DEEP`) so execution stays portable across model providers; local provider routing lives outside version control in gitignored `.local/agent-tiers.json`.

---

## 1. Orchestration Topology & Rules

### 1.1 Hierarchy & Concurrency
- **Root Roadmap Session:** launches one **Phase Coordinator** per milestone or session, evaluates human checkpoints (after **M0**, **M1**, **M3 Session A visual review**, and prior to **`v1.0.0` tag/push**), and reads compact single-line status summaries.
- **Phase Coordinator (`T0_COORD`, mid-tier model):** assigns leaf worker tiers, schedules waves within its session, dispatches parallel leaf workers (**maximum 4 concurrent workers per wave**, balanced across available model families), runs the merge gate, creates one conventional commit per passing wave or session, and returns a terse status code to the root session.
- **Leaf Implementation Workers (`T1_FAST`, `T2_STD`, `T3_DEEP`):** own disjoint file sets, run scoped unit tests on their changes, **never spawn sub-workers**, and **never push or rewrite git history**.

### 1.2 Abstract Model Tiers & Escalation

| Tier | Role | Typical Scope | Escalation |
| :--- | :--- | :--- | :--- |
| **`T0_COORD`** | Phase Coordinator (mid-tier) | Wave scheduling, tier selection, disjoint-file dispatch, merge-gate verification, status rollup | Escalate to `T3_DEEP` only on merge conflict or repeated wave failure |
| **`T1_FAST`** | Fast Worker | Package scaffolding, static manifests, straightforward schemas, CLI plumbing, doc/CI updates | Escalate to `T2_STD` after 2 failed TDD cycles |
| **`T2_STD`** | Standard Worker | Core Python modules, FAIR bundle I/O, MCP tools, `SKILL.md` modules, Marimo tutorials | Escalate to `T3_DEEP` after 2 failed TDD cycles |
| **`T3_DEEP`** | Deep Scientific Worker | Nanoscale geometry moments/quadrature, RDKit conformer sterics, Bragg/XPS/VSM physics, grouped MVA/AD statistics, failure-mode eval tasks & deterministic graders | Escalate to parent (`BLK_SPEC` / `FAIL_TDD`) after 2 failed cycles |

### 1.3 Workspace Isolation & File Ownership
- **Shared workspace (default):** Parallel workers within a wave run in the shared checkout under **disjoint file ownership** as listed in each wave table.
- **Worktree fallback:** Whenever concurrent tasks need to touch a shared integration file (`pyproject.toml`, `__init__.py`, `mcp_server.py`), run them in isolated git worktrees and merge sequentially at the coordinator gate.
- **Commit hygiene:** Phase Coordinators create one conventional commit per passing wave or session without `Co-Authored-By` trailers.

### 1.4 Scoped TDD Discipline ("Test New Logic Where Invariants Matter")
1. **When to write unit tests:** Add focused failing-first unit tests for non-trivial calculations, physical or statistical invariants, unit conversions, and schema/guardrail edge cases (`tests/unit/test_<module>.py`).
2. **When to skip unit tests:** Omit dedicated unit test files for static manifests, markdown documentation, `SKILL.md` prose, constants, and plain data-transfer fields (covered instead by `ruff`, schema import checks, or `nanotox doctor` at the wave gate).
3. **Worker verification command (local scope only):** Each leaf worker runs only its own test module and lints only its modified files:
   ```text
   uv run pytest tests/unit/test_<module>.py -q
   uv run ruff check <changed_files>
   ```
   Leaf workers do not run the full repository test suite.
4. **Phase Coordinator merge gate:** Executed once after all workers in a wave complete:
   - `uv run ruff check .`
   - `uv run pytest -q` (full unit and integration suite)
   - Cross-provider review (implementer model family ≠ reviewer model family) on high-risk physics, chemometrics, and grader tasks marked `[AUDIT]`.

### 1.5 Status Handback Contract

Every leaf worker and Phase Coordinator finishes with a single-line status record (`<= 120` tokens, no surrounding commentary). Phase Coordinators may also return the structured JSON object below when invoked with an output schema.

| Code | Format | Meaning |
| :--- | :--- | :--- |
| **`OK`** | `OK <ID> \| sha=<sha\|dirty> \| files=<csv> \| exports=<csv> \| tests=<p>p/<s>s \| next=<none\|note>` | Task or phase complete and verified |
| **`WARN`** | `WARN <ID> \| sha=<sha\|dirty> \| files=<csv> \| tests=<p>p/<s>s \| warn=<1-line>` | Passed with a non-blocking caveat |
| **`BLK_DATA`** | `BLK_DATA <ID> \| missing=<dataset_or_licence> \| need=<parent_action>` | Blocked on public-data licence verification or download |
| **`BLK_ENV`** | `BLK_ENV <ID> \| err=<tool_or_dep_error> \| need=<parent_action>` | Blocked on environment, dependency, or hook failure |
| **`BLK_SPEC`** | `BLK_SPEC <ID> \| ambiguity=<question> \| need=<decision>` | Blocked on an underspecified scientific rule |
| **`FAIL_TDD`** | `FAIL_TDD <ID> \| test=<test_name> \| attempts=2 \| next=ESC_TIER` | Failed 2 TDD cycles; triggers tier escalation |
| **`ESC_TIER`** | `ESC_TIER <ID> \| from=<tier> \| to=<tier> \| reason=<1-line>` | Coordinator escalating a worker task |

**Phase Coordinator JSON schema (optional structured output):**
```json
{
  "code": "OK | WARN | BLK_DATA | BLK_ENV | BLK_SPEC | FAIL_TDD",
  "phase_id": "M0 | M1 | M2 | M3",
  "commit_sha": "short-sha-or-null",
  "waves_completed": ["W1", "W2"],
  "tests_passed": 0,
  "tests_skipped": 0,
  "audit_status": "pass | skipped | warn",
  "strictly_needed_next": "none or <=160 chars"
}
```

---

## 2. Milestone M0 — Workspace Foundation & Open-Data Licence Audit

**Coordinator:** `T0_COORD` · **Human checkpoint:** **PAUSE after M0** to review `docs/DATA_LICENCES.md` before starting M1.

### M0 Wave 1 (Parallel, 4 disjoint workers)

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M0-W1-A`** | `T1_FAST` | `pyproject.toml`, `LICENSE`, `NOTICE`, `CONTRIBUTING.md`, `src/nanotox_workbench/__init__.py` | `uv` Python 3.12 CPU core + `[extras]`/`[arrays]`, Apache-2.0 & attribution files, package version, and `nanotox` CLI entrypoint | Skip unit tests (`uv sync` + `ruff` check at gate) |
| **`M0-W1-B`** | `T1_FAST` | `.github/workflows/ci.yml` | Windows & Linux CI matrix (`uv sync`, `ruff check .`, `pytest -q`, path/secret hygiene scan) | Skip unit tests (YAML syntax check) |
| **`M0-W1-C`** | `T2_STD` | `docs/DATA_LICENCES.md`, `data/manifests/v01_sources.yaml` | Audit & pin modular public `v0.1` sources (COD $\text{Fe}_3\text{O}_4$/$\gamma\text{-Fe}_2\text{O}_3$/Au/$\text{SiO}_2$ crystal entries—RRUFF excluded on licence terms, see [DATA_LICENCES.md](DATA_LICENCES.md); Zenodo/NanoPharos `CC-BY-4.0` nanotoxicity tables; AFDB/PDB HSA, transferrin, C3; RDKit-verified PubChem PEG/APTES/RGD SMILES) with URLs, DOIs, licences, and redistribution flags | Skip unit tests (manifest schema validated in W2) |
| **`M0-W1-D`** | `T1_FAST` | `src/nanotox_workbench/schemas/verification.py`, `tests/unit/test_verification.py` | Pydantic v2 `VerificationCheck` (`check_name`, `status`, `mechanism`, `trigger_condition`, `scientific_rationale`, `measured_vs_threshold`) & `ProvenanceBadge` enums/helpers | Unit test covering status serialization & required fields |

### M0 Wave 2 (Sequential after W1, 2 parallel workers)

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M0-W2-A`** | `T2_STD` | `src/nanotox_workbench/data_loader.py`, `tests/unit/test_data_loader.py` | Manifest parser, SHA-256 verification, fetch-on-demand cache manager, and `data_origin` enforcement (`real_public` vs. `unit_test_synthetic`) | Unit tests for checksum mismatch rejection, manifest validation, and offline cache hit/miss |
| **`M0-W2-B`** | `T1_FAST` | `src/nanotox_workbench/cli.py`, `tests/unit/test_cli_doctor.py` | `nanotox doctor` CLI verifying Python 3.12+, RDKit ETKDGv3 conformer embedding, manifest parsing, and `--json` output | Unit test asserting `nanotox doctor --json` schema & exit code 0 |

**M0 Gate (Coordinator):** `uv sync` → `uv run ruff check .` → `uv run pytest -q` → `uv run nanotox doctor` → commit `chore(m0): initialize workspace, lean tooling, and v0.1 data manifests` → return `OK M0 | ...` and **pause for human review**.

---

## 3. Milestone M1 (`v0.1.0`) — Four-Stage Core Spine

**Coordinator:** `T0_COORD` · **Human checkpoint:** **PAUSE after M1** for `v0.1.0` review and tag.

### M1 Wave 1 — Canonical Schemas & Worker Contract (Parallel, 3 workers)

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M1-W1-A`** | `T1_FAST` | `src/nanotox_workbench/schemas/nanoparticle.py`, `tests/unit/test_schemas_np.py` | `NanoparticleSpec`, `CoreDistribution`, `LayerSpec` (thickness, porosity, eccentricity, patchiness), `LigandSpec`, plus `fe3o4_sio2_peg_rgd_fixture()` | Unit tests for physical bounds (porosity $\in [0,1)$, coverage $\in (0,1]$, positive radii) |
| **`M1-W1-B`** | `T1_FAST` | `src/nanotox_workbench/schemas/characterization.py`, `tests/unit/test_schemas_char.py` | Core 4 `v0.1` FAIR schemas (`DLSZetaRecord`, `TEMRecord`, `XRDRecord` requiring explicit `radiation_source`, `BioassayRecord` requiring `replicate_group_id`) + Phase 2 registry keys | Unit tests verifying mandatory radiation-source and replicate-group validation errors |
| **`M1-W1-C`** | `T1_FAST` | `src/nanotox_workbench/workers/spec.py` | `WorkerRequest` & `WorkerResult` Pydantic contracts (`cache` / `local_subprocess` / `ssh_docker` / `slurm`) | Skip dedicated unit tests (validated via M1-W3-C imports) |

### M1 Wave 2 — Core Physics, RDKit Sterics & Multimodal QC (Parallel, 4 workers) `[AUDIT]`

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M1-W2-A`** `[AUDIT]` | `T3_DEEP` | `src/nanotox_workbench/geometry/core_shell.py`, `tests/unit/test_geometry.py` | `compute_sav_polydisperse()`, `compute_surface_atom_fraction()`, `compute_exposed_core_fraction()` (eccentricity, porosity, patchiness), `convert_dose_metrics()` (mass / SA / particle #) | TDD: uniform sphere limit $A/V = 3/r$, log-normal Jensen inequality ($\langle r^2\rangle/\langle r^3\rangle \neq 1/\langle r\rangle$), sealed uniform shell $\Rightarrow f_{\text{exposed}}=0$, patchy/eccentric edge cases |
| **`M1-W2-B`** `[AUDIT]` | `T3_DEEP` | `src/nanotox_workbench/ligands/sterics.py`, `tests/unit/test_ligands.py` | RDKit ETKDGv3/MMFF94s `analyze_ligand_conformers()`, `classify_flory_regime()` ($D$ vs. $R_F$ mushroom/transition/brush), `compute_steric_burial()` (co-grafted RGD under PEG brush), `compute_reactive_sasa()`, pH `7.4` vs. `5.0` charge estimate | TDD: PEG grafting sweep across mushroom → brush, recessed short peptide vs. exposed spacer, fixed-seed reproducibility |
| **`M1-W2-C`** `[AUDIT]` | `T3_DEEP` | `src/nanotox_workbench/characterization/qc.py`, `tests/unit/test_char_qc.py` | `check_xrd_wavelength_consistency()` (Co Kα `1.78897 Å` vs. Cu Kα `1.5406 Å` via Bragg $d$-spacing), `check_dls_vs_tem_delta()`, `check_bioassay_interference()`, FAIR Parquet/JSON-LD bundle I/O | TDD: $\text{Fe}_3\text{O}_4$ (311) peak shift between Co Kα (~41.4°) and Cu Kα (~35.4°), $D_h > d_{\text{TEM}}$ excess delta warning, `VerificationCheck` payload |
| **`M1-W2-D`** `[AUDIT]` | `T3_DEEP` | `src/nanotox_workbench/mva/modeling.py`, `tests/unit/test_mva.py` | `audit_replicate_leakage()`, `fit_leakage_safe_pls()` (`GroupKFold`, in-fold scaling, VIP & permutation test), `fit_gbdt_with_shap()`, `evaluate_applicability_domain()` (Hotelling $T^2$ & $Q$-residual) | TDD: catches replicate leakage across folds, rejects `pre_scaled=True`, flags OOD query outside $T^2$/$Q$ limits |

*Wave 2 Gate:* Run `pytest` across all four new test files and dispatch **1–2 cross-provider `[AUDIT]` reviewers** (`T2_STD`, model family distinct from implementer) checking physical equations, statistical invariants, and edge cases; apply fixes and commit `feat(m1): core geometry, rdkit sterics, multimodal qc, and leakage-safe mva`.

### M1 Wave 3 — AFDB Corona Cache, Scorecard, MCP Server & 4 Skills (Parallel, 4 workers)

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M1-W3-A`** | `T2_STD` | `src/nanotox_workbench/corona/interface.py`, `tests/unit/test_corona.py` | Read-only AFDB/PDB cache lookup (HSA, transferrin, C3), Debye-Hückel screening length $\kappa^{-1}$, zeta-potential + pH (`7.4` vs. `5.0`) electrostatic interaction proxy | TDD: Debye decay with ionic strength, opposite- vs. like-charge sign flip, empty-cache fallback |
| **`M1-W3-B`** | `T2_STD` | `src/nanotox_workbench/toxicity/scorecard.py`, `tests/unit/test_scorecard.py` | `build_endpoint_scorecard()` combining geometry, sterics, QC, MVA/AD, and corona outputs with `ProvenanceBadge` labels and OOD refusal guardrails | TDD: OOD flag forces `refused` verdict; omitted modality reports `not_modeled` rather than `0` |
| **`M1-W3-C`** | `T2_STD` | `src/nanotox_workbench/mcp_server.py`, `plugin.json`, `tests/unit/test_mcp_tools.py` | `MCPServer` exposing typed `v0.1` tools (`analyze_np_geometry`, `analyze_ligand_sterics`, `qc_characterization_bundle`, `run_leakage_safe_mva`, `screen_corona_interface`, `generate_toxicity_scorecard`) + `plugin.json` | Smoke test verifying registered MCP tool schemas and JSON round-trip |
| **`M1-W3-D`** | `T2_STD` | `skills/np-geometry-heterogeneity/SKILL.md`, `skills/ligand-steric-rdkit/SKILL.md`, `skills/multimodal-characterization-qc/SKILL.md`, `skills/mva-leakage-safe-modeling/SKILL.md` | Four `SKILL.md` modules bound to exact MCP tool names, thresholds, and `VerificationCheck` diagnostics | Skip unit tests (verified by frontmatter and tool-name checks) |

*Wave 3 Gate:* Commit `feat(m1): afdb corona cache, provenance scorecard, mcp server, and 4 skills`.

### M1 Wave 4 — Failure-Mode Eval Suite (10–12 Tasks), Tutorial 01 & `v0.1.0` Gate (Parallel, 3 workers)

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M1-W4-A`** `[AUDIT]` | `T3_DEEP` | `evals/tasks/v01_*.yaml`, `evals/graders/deterministic.py`, `tests/unit/test_eval_graders.py` | 10–12 domain failure-mode tasks (Co Kα/Cu Kα, DLS/TEM, polydisperse SA/V, patchy core exposure, PEG brush burial, PLS replicate leakage, OOD refusal, corona pH/ZP) + deterministic graders | Unit tests confirming graders accept reference solutions and reject target trap answers |
| **`M1-W4-B`** | `T2_STD` | `evals/runner.py`, `evals/public_models.yaml` | Multi-model × 3-ablation (`bare`, `+MCP`, `+MCP+skills`) runner enforcing the `public_models` GA allowlist and Markdown/JSON report output | Unit test verifying non-allowlisted model IDs raise `ModelNotAllowedError` |
| **`M1-W4-C`** | `T2_STD` | `tutorials/01_core_shell_sterics.py`, `tests/integration/test_v01_e2e.py` | Marimo Tutorial 01 (`Fe3O4@SiO2@PEG-RGD` four-stage walkthrough) + `.ipynb`/HTML export helper + end-to-end integration test (`nanotox doctor` + full spine) | Integration test exercising full `v0.1` spine and notebook export |

*M1 Final Gate (Coordinator):* Cross-provider `[AUDIT]` on `evals/graders/` → `uv run ruff check .` → `uv run pytest -q` → `uv run nanotox doctor` → verify `< 5 min` clean setup path → commit `feat(m1): v0.1.0 vertical spine, eval suite, and tutorial 01` → return `OK M1 | ...` and **pause for human `v0.1.0` sign-off**.

---

## 4. Milestone M2 (`v1.0`) — Wave-Level Expansion Plan

Scheduled by the M2 Phase Coordinator (`T0_COORD`) after `v0.1.0` tags:

- **M2 Wave 1 (Second Benchmark Fixture & Remaining Modalities — 3 parallel workers):**
  - `Fe3O4@Au@thiol-PEG-ligand` fixture + remaining 3 corona proteins (ApoA1, IgG1 Fc, fibrinogen) (`T2_STD`).
  - XPS/FTIR QC module (C 1s reference, Beer-Lambert overlayer attenuation, $\text{Fe}^{2+}/\text{Fe}^{3+}$ ratio, bound-ligand wavenumber shift) (`T3_DEEP` `[AUDIT]`).
  - VSM QC module with superparamagnetic regime and non-magnetic shell core-mass dilution `VerificationCheck` (`T3_DEEP` `[AUDIT]`).
- **M2 Wave 2 (Remote GPU Worker Specs, AOP Graph & Skills 5–6 — 3 parallel workers):**
  - Remote lab-GPU worker adapters (`ssh_docker` / `slurm`) for Boltz/Chai/AF2 folding and optional short implicit-solvent OpenMM $\Delta\text{RMSD}$ plans (`T2_STD`).
  - `toxicity/aop.py` AOP graph builder (OECD framework structure) + `schemas/aop.py` (`T3_DEEP`).
  - `skills/corona-structure-interface/SKILL.md` + `skills/nanotox-aop-reporting/SKILL.md` + `MCPServer` registration for all 10 tools (`T2_STD`).
- **M2 Wave 3 (Expanded Eval Suite, Tutorials 02–03 & Walkthrough Assets — 3 parallel workers):**
  - Expand `evals/tasks/` to 20 tasks (`v01_tasks.yaml` + `v10_tasks.yaml`); tighten prompts against trivial bare-model shortcuts (`T3_DEEP` `[AUDIT]`).
  - Tutorials `02_multimodal_txrd_mva.py` and `03_corona_aop_report.py` (+ `.ipynb` & HTML exports) (`T2_STD`).
  - Visual abstract SVG and narrated walkthrough storyboard (`docs/DEMO_STORYBOARD.md`) (`T1_FAST`).

---

## 5. Milestone M3 — Remaining Phase 1 Critical Gaps & `v1.0.0` Release

M0–M2 core modules, 6 skills, 10 MCP tools, 20 evaluation tasks, 27 live-pinned manifest sources, lazy MCP/AOP startup (`53fbd77`, `2206504`), and the repository-wide prose and metadata reconciliation (`803fdb7`) are in place. Three mid-tier Phase Coordinator sessions (`M3-C1`–`M3-C3`, `T0_COORD`) close the remaining Phase 1 gaps prior to `v1.0.0` tagging (with the 3–5 scientist pilot sessions in `docs/PILOT_FEEDBACK.md` moved to post-`v1.0.0` under Phase 2).

### 5.1 Session A (`M3-C1`, `T0_COORD`) — Visual Assets, CLI Parity & Release Scaffolding

**Human checkpoint:** **PAUSE after Session A** to inspect rendered light/dark visual abstract PNGs and `assets/icon.svg`.

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M3-A1-A`** `[AUDIT]` | `T3_DEEP` | `assets/visual_abstract.svg`, `assets/visual_abstract_dark.svg`, `assets/icon.svg`, `README.md` (`<picture>` embed + alt text only) | Redesign graphical abstract per cross-provider review: neutral stage cards decoupled from Okabe-Ito provenance badges (all 6 badges with distinct shapes), WCAG AA (`>= 4.5:1`), continuous schematic `Fe3O4@SiO2@PEG-RGD` (patchy shell + buried RGD -> Cu `35.4°` / Co `41.4°` XRD -> pH `7.4` / `5.0` corona showing HSA staying negative -> Fenton/ROS AOP + OOD refusal gate), continuous `VerificationCheck` rail, 1-line software footer, light/dark SVGs, matching core-shell `icon.svg` | Skip Python unit tests; verify via Inkscape 192 DPI PNG renders (`.local/`) + cross-provider multimodal visual `[AUDIT]` |
| **`M3-A1-B`** | `T2_STD` | `src/nanotox_workbench/cli.py`, `tests/unit/test_cli_doctor.py` | Expand `nanotox doctor` with `_check_mcp_registry()` (10 tools + lazy-import guard) and `_check_afdb_cache()` (handles empty cache cleanly), add `--compile-bytecode` pre-warm flag (keeping cold Windows MCP startup `< 5 s`), and add `nanotox fetch [--source ID \| --all]` backed by `data_loader.py` | Scoped unit tests in `test_cli_doctor.py` for new doctor checks, `--compile-bytecode`, and `nanotox fetch` using offline mocks |
| **`M3-A1-C`** | `T1_FAST` | `CITATION.cff`, `.github/workflows/ci.yml` | Add valid `CITATION.cff` (Apache-2.0 / CC-BY-4.0 + upstream attributions); update `ci.yml` to run `ruff format --check .`, `nanotox doctor --json`, tutorial HTML export smoke check, and remove stale `pytest rc=5` empty-dir bypass | Skip Python unit tests; validate YAML/CFF syntax at gate |

*Session A Gate (`M3-C1`):* Cross-provider multimodal `[AUDIT]` on rendered light/dark visual abstract PNGs -> `uv run ruff format --check .` -> `uv run ruff check .` -> `uv run pytest -q` -> `uv run nanotox doctor --json` -> check off roadmap item 3 -> commit `feat(m3): redesign visual abstract, expand nanotox CLI, and harden CI` -> emit `OK M3-C1 | ...` and **pause for human visual review**.

### 5.2 Session B (`M3-C2`, `T0_COORD`) — Pluggable Live Eval Executors & Remote GPU Lifecycle

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M3-B1-A`** `[AUDIT]` | `T2_STD` | `evals/executors.py`, `evals/runner.py`, `evals/public_models.yaml`, `tests/unit/test_eval_runner.py` | Replace placeholder model IDs in `public_models.yaml` with real GA public entries; add pluggable live provider adapters (Gemini / Anthropic / OpenAI-compatible HTTP via stdlib `urllib` or CLI hook, `temperature=0.0`, timeout/retry, strict `validate_models()` check before any dispatch); preserve `dry_run_executor` default | Scoped mock-transport unit tests in `test_eval_runner.py` (allowlist rejection before network call, request/response parsing, timeout handling; zero live API calls) |
| **`M3-B1-B`** `[AUDIT]` | `T3_DEEP` | `src/nanotox_workbench/workers/remote.py`, `src/nanotox_workbench/mcp_server.py` (`plan_remote_gpu_worker` badge alignment only), `tests/unit/test_remote_worker.py` | Complete live-execution lifecycle in `SSHDockerWorkerAdapter.run()` and `SlurmWorkerAdapter.run()` (keeping `dry_run=True` default): `shlex`-safe input and `sbatch` script staging, `sbatch` job-ID parsing + `sacct`/`squeue` poll hook with timeout, artifact retrieval + real `artifact_sha256` verification, OpenMM `delta_rmsd_angstrom` JSON metric parsing, and reconcile dry-run `ProvenanceBadge` so `plan_remote_gpu_worker` and `RemoteDispatchResult` both report `unavailable` (done) | Scoped mock `CommandRunner` unit tests in `test_remote_worker.py` (staging order, job-ID extraction, poll timeout, checksum mismatch failure, shell-injection refusal, `dry_run=True` zero-subprocess guarantee) |

*Session B Gate (`M3-C2`):* Cross-provider `[AUDIT]` on allowlist enforcement, shell escaping, checksum verification, and provenance-badge alignment -> `uv run ruff format --check .` -> `uv run ruff check .` -> `uv run pytest -q` -> commit `feat(m3): add pluggable GA eval executors and remote GPU staging/verification` -> emit `OK M3-C2 | ...`.

### 5.3 Session C (`M3-C3`, `T0_COORD`) — Pre-`v1.0.0` Release Audit & Clean-Machine Check

**Human checkpoint:** **PAUSE after Session C** before tagging or pushing `v1.0.0`.

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M3-C1-A`** | `T1_FAST` | Read-only audit (+ targeted fix if drift found) | Verify Tutorial `01`–`03` HTML and `.ipynb` exports execute cleanly; check relative markdown links; verify version parity (`pyproject.toml`, `__init__.py`, `plugin.json`, `CITATION.cff`); scan tracked files for local paths, credentials, `Co-Authored-By`, unreleased model IDs, and `pending_fetch` entries; verify `LICENSE`, `NOTICE`, `CONTRIBUTING.md`, and `docs/DATA_LICENCES.md` | Skip unit tests; return terse audit checklist (`OK` / `WARN` / `BLK_*`) |
| **`M3-C1-B`** | `T2_STD` | Ephemeral `%TEMP%` on clean target host (zero repo edits) | Clean-machine verification after approved push: `< 5 min` Quickstart, `nanotox doctor --json` (5 checks pass), `nanotox doctor --compile-bytecode` cold MCP `initialize` (`< 5 s`), first-call `generate_oecd_aop_report` (`< 1 s`), full cleanup (`Test-Path == False`) | Skip unit tests; return exact timing table + cleanup confirmation |

*Session C Gate (`M3-C3`):* Full `uv run ruff format --check .`, `uv run ruff check .`, `uv run pytest -q`, `uv run nanotox doctor --json`, hygiene scan -> emit `OK M3-C3 | ...` and **pause for human sign-off** before recording the walkthrough demo (`docs/DEMO_STORYBOARD.md`), running live evaluation ablations, and tagging `v1.0.0` (with 3–5 scientist pilots scheduled post-`v1.0.0` per `docs/PILOT_FEEDBACK.md`).
