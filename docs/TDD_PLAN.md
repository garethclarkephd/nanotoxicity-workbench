# Parallel-Agent TDD Implementation Plan

**Companion docs:** [docs/DECISION_RECORD.md](DECISION_RECORD.md) · [docs/ARCHITECTURE.md](ARCHITECTURE.md) · [docs/ROADMAP.md](ROADMAP.md)

This document defines the wave-by-wave, test-driven implementation graph for `nanotox_workbench`. Model assignments use **abstract capability tiers** (`T0_COORD`–`T3_DEEP`) so the plan remains portable across providers; concrete local provider/model routing is kept outside version control (gitignored `.local/agent-tiers.json`).

---

## 1. Orchestration Topology & Rules

### 1.1 Hierarchy & Concurrency
- **Root Roadmap Session:** launches one **Phase Coordinator** per milestone/phase, checks human gates (after **M0** and **M1**), and consumes only compact phase status codes.
- **Phase Coordinator (`T0_COORD`, lower-tier model):** schedules waves within its phase, runs scoped leaf workers in parallel (**cap: 4 concurrent workers per wave**, balanced across available model families/profiles), runs the merge gate, creates one clean commit per passing wave/phase, and sends a brief summary back to the root session.
- **Leaf Implementation Workers (`T1_FAST`, `T2_STD`, `T3_DEEP`):** own a disjoint set of files/functions, run scoped TDD, **never spawn sub-workers**, and **never push or amend git history**.

### 1.2 Abstract Model Tiers & Escalation

| Tier | Role | Typical Scope | Escalation |
| :--- | :--- | :--- | :--- |
| **`T0_COORD`** | Phase Coordinator | Wave scheduling, disjoint-file dispatch, merge-gate execution, terse rollup | Escalate to `T2_STD` only on merge conflict or repeated wave failure |
| **`T1_FAST`** | Fast Worker | Boilerplate scaffolding, static manifests, simple schemas, CLI plumbing, doc/config updates | Escalate to `T2_STD` after 2 failed TDD cycles |
| **`T2_STD`** | Standard Worker | Core Python modules, FAIR I/O, FastMCP tools, `SKILL.md` skills, Marimo tutorial | Escalate to `T3_DEEP` after 2 failed TDD cycles |
| **`T3_DEEP`** | Deep Scientific Worker | Non-trivial nanoscale physics, RDKit conformer/steric geometry, Co Kα/Cu Kα XRD & leakage-safe MVA/AD math, adversarial eval tasks & deterministic graders | Escalate to parent (`BLK_SPEC` / `FAIL_TDD`) after 2 failed cycles |

### 1.3 Workspace Isolation & File Ownership
- **Default (fast path):** Parallel workers within a wave run in the shared workspace with **strictly disjoint file ownership** defined in the wave table below.
- **Worktree fallback:** Whenever two concurrent tasks must edit a shared integration file (`pyproject.toml`, `__init__.py`, `mcp_server.py`), dispatch those tasks in isolated git worktrees and merge them sequentially at the Phase Coordinator gate.
- **Clean commits:** Phase Coordinators commit once per passing wave/phase using plain conventional messages (no `Co-Authored-By` trailers).

### 1.4 Scoped TDD Discipline ("Test Only New Code, Only When Necessary")
1. **When to write unit tests:** Write minimal failing unit tests **only** for new non-trivial functions, mathematical/physical invariants, unit conversions, and guardrail edge cases (one test file per module: `tests/unit/test_<module>.py`).
2. **When to skip unit tests:** Skip dedicated unit tests for static manifests, docs, markdown skills, pure constants, and trivial Pydantic data fields (verified instead by `ruff`, schema import, or `nanotox doctor` at the phase gate).
3. **Worker verification command (fast & local):** Every worker runs **only** its own new test file and linter on its own changed files:
   ```text
   uv run pytest tests/unit/test_<module>.py -q
   uv run ruff check <changed_files>
   ```
   Workers **never** run the full repository test suite.
4. **Phase Coordinator merge gate:** Runs **once** after a wave/phase finishes:
   - `uv run ruff check .`
   - `uv run pytest -q` (full regression across the milestone's unit + integration tests)
   - Lightweight **cross-provider audit** (implementer family ≠ reviewer family) **only** on high-risk scientific/MVA/eval invariants marked `[AUDIT]` below.

### 1.5 Status Handback Contract

Every leaf worker and Phase Coordinator ends with a single-line status code (`<= 120` tokens total, no extra prose). Phase Coordinators may also emit the matching JSON payload when invoked with an output schema.

| Code | Format | Meaning |
| :--- | :--- | :--- |
| **`OK`** | `OK <ID> \| sha=<sha\|dirty> \| files=<csv> \| exports=<csv> \| tests=<p>p/<s>s \| next=<none\|note>` | Unit/phase complete and verified |
| **`WARN`** | `WARN <ID> \| sha=<sha\|dirty> \| files=<csv> \| tests=<p>p/<s>s \| warn=<1-line>` | Passed with non-blocking caveat |
| **`BLK_DATA`** | `BLK_DATA <ID> \| missing=<dataset_or_licence> \| need=<parent_action>` | Blocked on real-data licence or fetch |
| **`BLK_ENV`** | `BLK_ENV <ID> \| err=<tool_or_dep_error> \| need=<parent_action>` | Blocked on environment/tooling/hook |
| **`BLK_SPEC`** | `BLK_SPEC <ID> \| ambiguity=<question> \| need=<decision>` | Blocked on underspecified scientific rule |
| **`FAIL_TDD`** | `FAIL_TDD <ID> \| test=<test_name> \| attempts=2 \| next=ESC_TIER` | Failed TDD twice; triggers tier bump |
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

## 2. Milestone M0 — Foundation, Lean Tooling & Modular Real-Data Audit

**Coordinator:** `T0_COORD` · **Human checkpoint:** **PAUSE after M0** to review `docs/DATA_LICENCES.md` before M1 starts.

### M0 Wave 1 (Parallel, 4 disjoint workers)

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M0-W1-A`** | `T1_FAST` | `pyproject.toml`, `LICENSE`, `NOTICE`, `CONTRIBUTING.md`, `src/nanotox_workbench/__init__.py` | `uv` Python 3.12 lean core + `[extras]`/`[arrays]`, Apache-2.0 files, package version & CLI entrypoint `nanotox` | Skip unit tests (`uv sync` + `ruff` check at gate) |
| **`M0-W1-B`** | `T1_FAST` | `.github/workflows/ci.yml` | Windows & Linux CI matrix (`uv sync`, `ruff check .`, `pytest -q`, hygiene/secret regex scan) | Skip unit tests (YAML syntax check) |
| **`M0-W1-C`** | `T2_STD` | `docs/DATA_LICENCES.md`, `data/manifests/v01_sources.yaml` | Audit & pin modular public v0.1 datasets (COD/RRUFF $\text{Fe}_3\text{O}_4$/$\gamma\text{-Fe}_2\text{O}_3$/Au/$\text{SiO}_2$ XRD—RRUFF later excluded on licence grounds, see [DATA_LICENCES.md](DATA_LICENCES.md); NanoPharos/eNanoMapper/CC-BY nanotox CSV; AFDB/PDB HSA/transferrin/C3; RDKit PEG/APTES/RGD SMILES) with exact URLs, DOIs, licences, and redistribution flags | Skip unit tests (manifest schema validated in W2) |
| **`M0-W1-D`** | `T1_FAST` | `src/nanotox_workbench/schemas/verification.py`, `tests/unit/test_verification.py` | Pydantic v2 `VerificationCheck` (`check_name`, `status`, `mechanism`, `trigger_condition`, `scientific_rationale`, `measured_vs_threshold`) & `ProvenanceBadge` enums/helpers | Minimal unit test on status serialization & required fields |

### M0 Wave 2 (Sequential after W1, 2 parallel workers)

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M0-W2-A`** | `T2_STD` | `src/nanotox_workbench/data_loader.py`, `tests/unit/test_data_loader.py` | Manifest parser, SHA-256 verification, fetch-on-demand cache manager, strict `data_origin` enforcement (`real_public` vs `unit_test_synthetic`) | Unit tests for checksum mismatch failure, manifest validation, cache hit/miss (offline mock) |
| **`M0-W2-B`** | `T1_FAST` | `src/nanotox_workbench/cli.py`, `tests/unit/test_cli_doctor.py` | `nanotox doctor` CLI verifying Python 3.12, RDKit conformer smoke test, manifest readability, and JSON status output | Unit test asserting `nanotox doctor --json` schema & exit code 0 |

**M0 Gate (Coordinator):** `uv sync` → `uv run ruff check .` → `uv run pytest -q` → `uv run nanotox doctor` → commit `chore(m0): initialize workspace, lean tooling, and v0.1 data manifests` → return `OK M0 | ...` and **pause for human review**.

---

## 3. Milestone M1 (`v0.1.0`) — Thin Vertical Spine

**Coordinator:** `T0_COORD` · **Human checkpoint:** **PAUSE after M1** for `v0.1.0` review/tag.

### M1 Wave 1 — Canonical Schemas & Worker Contract (Parallel, 3 workers)

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M1-W1-A`** | `T1_FAST` | `src/nanotox_workbench/schemas/nanoparticle.py`, `tests/unit/test_schemas_np.py` | `NanoparticleSpec`, `CoreDistribution`, `LayerSpec` (thickness, porosity, eccentricity, patchiness), `LigandSpec`, plus `fe3o4_sio2_peg_rgd_fixture()` | Unit tests for physical bounds (e.g., porosity $\in [0,1)$, coverage $\in (0,1]$, positive radii) |
| **`M1-W1-B`** | `T1_FAST` | `src/nanotox_workbench/schemas/characterization.py`, `tests/unit/test_schemas_char.py` | Core 4 v0.1 FAIR schemas (`DLSZetaRecord`, `TEMRecord`, `XRDRecord` requiring explicit `radiation_source`, `BioassayRecord` requiring `replicate_group_id`) + Phase 2 registry keys | Unit tests verifying mandatory radiation-source and replicate-group validation errors |
| **`M1-W1-C`** | `T1_FAST` | `src/nanotox_workbench/workers/spec.py` | `WorkerRequest` & `WorkerResult` Pydantic contracts (`cache` / `local_subprocess` / `ssh_docker` / `slurm`) | Skip dedicated unit tests (trivial DTOs; imported by M1-W3-C) |

### M1 Wave 2 — Core Physics, RDKit Sterics & Multimodal QC (Parallel, 4 workers) `[AUDIT]`

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M1-W2-A`** `[AUDIT]` | `T3_DEEP` | `src/nanotox_workbench/geometry/core_shell.py`, `tests/unit/test_geometry.py` | `compute_sav_polydisperse()`, `compute_surface_atom_fraction()`, `compute_exposed_core_fraction()` (eccentricity, porosity, patchiness), `convert_dose_metrics()` (mass / SA / particle #) | TDD: analytical uniform sphere limit $A/V = 3/r$, log-normal Jensen inequality ($\langle r^2\rangle/\langle r^3\rangle \neq 1/\langle r\rangle$), zero-porosity uniform shell $\Rightarrow f_{\text{exposed}}=0$, patchy/eccentric edge cases |
| **`M1-W2-B`** `[AUDIT]` | `T3_DEEP` | `src/nanotox_workbench/ligands/sterics.py`, `tests/unit/test_ligands.py` | RDKit ETKDGv3/MMFF94s `analyze_ligand_conformers()`, `classify_flory_regime()` ($D$ vs $R_F$ mushroom/transition/brush), `compute_steric_burial()` (co-grafted RGD under PEG brush), `compute_reactive_sasa()`, pH `7.4` vs `5.0` charge estimate | TDD: PEG grafting sweep transitioning mushroom → brush, buried short peptide vs exposed long linker, deterministic seed reproducibility |
| **`M1-W2-C`** `[AUDIT]` | `T3_DEEP` | `src/nanotox_workbench/characterization/qc.py`, `tests/unit/test_char_qc.py` | `check_xrd_wavelength_consistency()` (Co Kα `1.78897 Å` vs Cu Kα `1.5406 Å` via Bragg $d$-spacing), `check_dls_vs_tem_delta()`, `check_bioassay_interference()`, FAIR Parquet/JSON-LD bundle reader | TDD: real $\text{Fe}_3\text{O}_4$ (311) peak shift between Co Kα (~41.4°) and Cu Kα (~35.4°), DLS>$d_{\text{TEM}}$ aggregation warning, `VerificationCheck` structure |
| **`M1-W2-D`** `[AUDIT]` | `T3_DEEP` | `src/nanotox_workbench/mva/modeling.py`, `tests/unit/test_mva.py` | `audit_replicate_leakage()`, `fit_leakage_safe_pls()` (`GroupKFold`, fit-on-train scaling, VIP & permutation test), `fit_gbdt_with_shap()`, `evaluate_applicability_domain()` (Hotelling $T^2$ & Q-residual) | TDD: catches deliberate replicate leakage across splits, rejects pre-split scaling drift, flags OOD sample outside $T^2$/Q hull |

*Wave 2 Gate:* Run `pytest` on all 4 new test files + dispatch **1–2 cross-provider `[AUDIT]` review workers** (`T2_STD`, alternate model family from implementer) strictly inspecting physics/math invariants and test edge cases; apply small fixes; commit `feat(m1): core geometry, rdkit sterics, multimodal qc, and leakage-safe mva`.

### M1 Wave 3 — AFDB Corona Cache, Scorecard, MCP Server & 4 Skills (Parallel, 4 workers)

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M1-W3-A`** | `T2_STD` | `src/nanotox_workbench/corona/interface.py`, `tests/unit/test_corona.py` | AFDB/PDB local cache lookup (HSA, transferrin, C3), Debye-Hückel screening length $\kappa^{-1}$, ZP + pH (`7.4` vs `5.0`) electrostatic attraction/orientation proxy | TDD: ionic-strength Debye decay monotonicity, opposite vs like-charge ZP sign flip, cache fallback |
| **`M1-W3-B`** | `T2_STD` | `src/nanotox_workbench/toxicity/scorecard.py`, `tests/unit/test_scorecard.py` | `build_endpoint_scorecard()` aggregating geometry, sterics, QC, MVA/AD, and corona with mandatory `ProvenanceBadge` & OOD refusal guardrail | TDD: OOD AD flag blocks unqualified safety verdict; missing modality reports `not_modeled` rather than silent zero |
| **`M1-W3-C`** | `T2_STD` | `src/nanotox_workbench/mcp_server.py`, `plugin.json`, `tests/unit/test_mcp_tools.py` | FastMCP server exposing typed v0.1 tools (`analyze_np_geometry`, `analyze_ligand_sterics`, `qc_characterization_bundle`, `run_leakage_safe_mva`, `screen_corona_interface`, `generate_toxicity_scorecard`) + Antigravity `plugin.json` | Smoke unit test registering MCP tool schemas & calling 1 end-to-end tool payload |
| **`M1-W3-D`** | `T2_STD` | `skills/np-geometry-heterogeneity/SKILL.md`, `skills/ligand-steric-rdkit/SKILL.md`, `skills/multimodal-characterization-qc/SKILL.md`, `skills/mva-leakage-safe-modeling/SKILL.md` | 4 composable `SKILL.md` skills bound directly to exact FastMCP tool names and `VerificationCheck` failure modes | Skip unit tests (verified by skill-frontmatter & tool-name lint check) |

*Wave 3 Gate:* Commit `feat(m1): afdb corona cache, provenance scorecard, fastmcp server, and 4 skills`.

### M1 Wave 4 — Hard Eval Suite (10–12 Tasks), Tutorial 01 & `v0.1.0` Gate (Parallel, 3 workers)

| Task ID | Tier | Owned Files | Scope & New Functions | Scoped TDD Requirement |
| :--- | :---: | :--- | :--- | :--- |
| **`M1-W4-A`** `[AUDIT]` | `T3_DEEP` | `evals/tasks/v01_*.yaml`, `evals/graders/deterministic.py`, `tests/unit/test_eval_graders.py` | 10–12 real-data failure-mode tasks (Co Kα/Cu Kα, DLS/TEM, polydisperse SA/V, patchy core exposure, PEG brush burial, PLS replicate leakage, OOD refusal, corona pH/ZP) + deterministic numerical/unit/flag graders | Unit tests proving graders pass reference answers and reject known wrong-answer traps |
| **`M1-W4-B`** | `T2_STD` | `evals/runner.py`, `evals/public_models.yaml` | Multi-model × 3-ablation (`bare`, `+MCP`, `+MCP+skills`) runner with strict `public_models` GA allowlist & Markdown/JSON report writer | Minimal unit test verifying non-allowlisted model ID is rejected before writing public report |
| **`M1-W4-C`** | `T2_STD` | `tutorials/01_core_shell_sterics.py`, `tests/integration/test_v01_e2e.py` | Flagship Marimo Tutorial 01 (`Fe3O4@SiO2@PEG-RGD` real-data spine) + `.ipynb`/HTML export script + end-to-end integration test (`nanotox doctor` + full spine) | Integration test running full spine on real manifest fixtures |

*M1 Final Gate (Coordinator):* Cross-provider `[AUDIT]` on `evals/graders/` → `uv run ruff check .` → `uv run pytest -q` → `uv run nanotox doctor` → verify `< 5 min` clean-machine smoke path → commit `feat(m1): v0.1.0 vertical spine, hard evals, and tutorial 01` → return `OK M1 | ...` and **pause for human `v0.1.0` sign-off**.

---

## 4. Milestone M2 (`v1.0`) — Wave-Level Expansion Plan

Expanded into atomic file assignments by the M2 Phase Coordinator (`T0_COORD`) after `v0.1.0` locks:

- **M2 Wave 1 (Dual Fixture & Core 6 Completion — 3 parallel workers):**
  - `Fe3O4@Au@thiol-PEG-ligand` fixture + remaining 3 corona proteins (ApoA1, IgG, fibrinogen) (`T2_STD`).
  - XPS/FTIR QC extractor (surface attenuation & bound-ligand shift) (`T3_DEEP` `[AUDIT]`).
  - VSM QC extractor with core-mass shell-dilution `VerificationCheck` (`T3_DEEP` `[AUDIT]`).
- **M2 Wave 2 (Remote GPU Worker, OECD AOP & Skills 5–6 — 3 parallel workers):**
  - Remote lab-GPU worker adapter (`ssh_docker` / `slurm`) for Boltz/Chai/AF2 & optional short OpenMM delta-RMSD (`T2_STD`).
  - `toxicity/aop.py` OECD AOP graph generator + `schemas/aop.py` (`T3_DEEP`).
  - `skills/corona-structure-interface/SKILL.md` + `skills/nanotox-aop-reporting/SKILL.md` + MCP tool updates (`T2_STD`).
- **M2 Wave 3 (Full Eval Matrix, Tutorials 02–03 & Media — 3 parallel workers):**
  - Expand `evals/tasks/` to 15–25 calibrated tasks; prune/harden trivial tasks (>90% bare pass rate) (`T3_DEEP` `[AUDIT]`).
  - Tutorials `02_multimodal_txrd_mva.py` and `03_corona_aop_report.py` (+ `.ipynb` & HTML exports) (`T2_STD`).
  - Visual abstract asset + script/storyboard for 3–4 min narrated walkthrough demo (`T1_FAST`).

---

## 5. Milestone M3 — Pilot Validation & `v1.0.0` Release (Wave-Level)

- **M3 Wave 1:** `docs/PILOT_FEEDBACK.md` tracking 3–5 researcher pilots (`install drop-off`, `time-to-first-verified-output`, `tool-call failure rate`, `repeat usage`) + targeted bug-fix PRs (`T0_COORD` + `T2_STD`).
- **M3 Wave 2:** Full pre-release audit (`LICENSE`, `NOTICE`, `CONTRIBUTING.md`, `docs/DATA_LICENCES.md`, model-allowlist & secret/path scan, Windows & Linux CI green) → tag `v1.0.0`.
