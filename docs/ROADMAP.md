# Implementation Roadmap & Pilot Checklist

Tracks development from initial data-licence auditing through **`v0.1` (four-skill core spine)**, **`v1.0` (six-skill multimodal workbench & release polish)**, and **Phase 2 post-`v1.0.0` extensions** (including domain-scientist pilot sessions).

> **Current checkout (`1.0.0rc1`):** The Python library, 6 `SKILL.md` skills, 10 `MCPServer` tools, 20 evaluation tasks with pluggable live GA model executors, SSH+Docker and Slurm GPU worker staging/verification adapters, 3 Marimo tutorials with `.ipynb` exports, light/dark visual abstracts, and live-verified SHA-256 checksums for all 27 manifest sources are implemented; `v0.1.0` and `v0.2.0` are tagged. Remaining before `v1.0.0`: live evaluation ablation runs against allowlisted public models and the recorded walkthrough video (`3–5` scientist pilot sessions have been moved to post-`v1.0.0` under Phase 2). Top-level milestone checkboxes remain unchecked until each milestone's full exit gate is signed off.

---

## Milestone M0 — Workspace Foundation & Open-Data Licence Audit
**Goal:** Establish a fast-installing CPU Python environment and verify openly licensed public reference datasets before building tutorials or evaluations.

- [ ] Initialize `uv` Python 3.12 workspace (`pyproject.toml` with CPU core + `[extras]`/`[arrays]` optional groups, Apache-2.0 `LICENSE`, `NOTICE`, `CONTRIBUTING.md`, `ruff`, `pytest`, Windows & Linux CI).
- [ ] Audit and record exact licences, DOIs, SHA-256 checksums, and redistribution rules in `docs/DATA_LICENCES.md` across modular reference families:
  - **Diffraction references (`v0.1`):** COD open crystal entries for $\text{Fe}_3\text{O}_4$, $\gamma\text{-Fe}_2\text{O}_3$, Au, and $\alpha\text{-SiO}_2$ (RRUFF evaluated and excluded on redistribution terms).
  - **Nanotoxicity / MVA tables (`v0.1`):** Zenodo / NanoPharos `CC-BY-4.0` metal-oxide datasets with physicochemical descriptors and cytotoxicity endpoints.
  - **Serum corona structures (`v0.1` → `v1.0`):** AlphaFold DB (`CC-BY-4.0`) and RCSB PDB (`CC0-1.0`) entries for HSA, transferrin, and C3 first; ApoA1, IgG1 Fc, and fibrinogen in `v1.0`.
  - **Ligand library (`v0.1`):** RDKit-verified PubChem SMILES for PEG oligomers, APTES, thiol-PEG, and linear/cyclic RGD peptides.
  - **Additional surface/magnetic benchmarks (`v1.0`):** candidate `CC-BY` XPS/FTIR and VSM datasets for core-shell nanoparticles.
- [ ] Build `data/manifests/` and checksum-verified fetch/cache loader enforcing `data_origin` separation (`real_public` vs. `unit_test_synthetic`).
- [ ] Implement `nanotox doctor` smoke check and confirm clean `uv sync` reproducibility across workstations.

**Exit gate:** `uv run pytest` and `uv run nanotox doctor` pass; `docs/DATA_LICENCES.md` contains no unverified sources; all `v0.1` manifest references resolve cleanly.

---

## Milestone M1 (`v0.1`) — Four-Stage Core Spine & First Tagged Release (`v0.1.0`)
**Goal:** Deliver an end-to-end tested vertical slice on CPU (`Geometry & RDKit Sterics → Multimodal QC & Leakage-Safe MVA → AFDB Corona Cache → Provenance-Badged Verdict`).

- [ ] `schemas/`: Pydantic v2 models for `NanoparticleSpec`, `LayerSpec`, `LigandSpec`, `VerificationCheck` (`check_name`, `status`, `mechanism`, `trigger_condition`, `scientific_rationale`, `measured_vs_threshold`), `ProvenanceBadge`, and `v0.1` characterization records.
- [ ] `geometry/`: analytical and moment-based polydisperse SA/V, surface-atom fraction, shell eccentricity/porosity/patchiness, `exposed_core_fraction`, dose conversions, and `Fe3O4@SiO2@PEG-RGD` fixture.
- [ ] `ligands/`: RDKit ETKDGv3/MMFF94s conformer ensembles, Henderson-Hasselbalch charge estimates at pH `7.4` and `5.0`, Flory mushroom/transition/brush classification, cone angle, co-grafted steric burial, and `rSASA`.
- [ ] `characterization/` (`v0.1` core 4): Parquet/JSON-LD FAIR bundle I/O and `VerificationCheck` functions for **DLS/ZP, TEM (`D_h` vs. dry diameter), XRD/TXRD (`Co Kα` vs. `Cu Kα` Bragg check), and Bioassay/ROS (optical interference & `replicate_group_id` preservation)**.
- [ ] `mva/`: PCA, grouped PLS (in-fold scaling, VIP scores, group-preserving permutation test), `GroupKFold` leakage audit, out-of-fold GBDT + SHAP attributions, and PCA Hotelling $T^2$ / $Q$-residual applicability-domain checks.
- [ ] `corona/` & `workers/`: read-only AFDB/PDB cache lookup (HSA, transferrin, C3), Debye-Hückel pH/zeta electrostatics, and typed `WorkerRequest`/`WorkerResult` contracts.
- [ ] `mcp_server.py` (`MCPServer`) + `plugin.json` + **4 core `SKILL.md` skills**:
  1. `np-geometry-heterogeneity`
  2. `ligand-steric-rdkit`
  3. `multimodal-characterization-qc`
  4. `mva-leakage-safe-modeling`
- [ ] `evals/` (`v0.1`): **10–12 failure-mode tasks** with deterministic graders and `evals/runner.py` enforcing the `public_models` GA allowlist across `bare`, `+MCP`, and `+MCP+skills`.
- [ ] `tutorials/01_core_shell_sterics.py` (Marimo `.py` + exported `.ipynb` and HTML) and `< 5 min` clean-machine verification via `nanotox doctor`.
- [ ] Tag `v0.1.0` once Windows and Linux CI pass.

**Exit gate:** Clean clone reaches passing `nanotox doctor` and Tutorial 01 execution in `< 5 min`; 10–12 evaluation tasks show a clear ablation signal on allowlisted public models; all 4 skills load cleanly.

---

## Milestone M2 (`v1.0`) — Six-Skill Workbench, AOP Graph & Walkthrough Media
**Goal:** Expand to dual core-shell fixtures, six characterization modalities, remote GPU job adapters, AOP reporting, 20 evaluation tasks, and three tutorials.

- [ ] Add `Fe3O4@Au@thiol-PEG-ligand` fixture and remaining three serum corona proteins (ApoA1, IgG1 Fc, fibrinogen).
- [ ] Implement **XPS/FTIR** QC (C 1s calibration, Beer-Lambert overlayer attenuation, $\text{Fe}^{2+}/\text{Fe}^{3+}$ stoichiometry, bound-ligand shifts) and **VSM** QC (hysteresis regime and non-magnetic shell core-mass dilution).
- [ ] Implement `ssh_docker` and `slurm` GPU worker adapters for Boltz/Chai/AF2 folding and optional short implicit-solvent OpenMM relaxation.
- [ ] Complete `toxicity/`: six-endpoint scorecard and **AOP graph generator** (OECD framework structure) with provenance badges on every node and edge.
- [ ] Add remaining **2 `SKILL.md` skills** (6 total):
  5. `corona-structure-interface`
  6. `nanotox-aop-reporting`
- [ ] Expand `evals/` to **15–25 failure-mode tasks** (20 implemented) across allowlisted public models × 3 ablations; tighten or replace items with >90% bare-model pass rates.
- [ ] Ship Tutorials 02 & 03 (Marimo `.py` + `.ipynb` + standalone HTML):
  - `02_multimodal_txrd_mva.py` — Co Kα XRD, DLS/TEM/XPS/FTIR/VSM quality control, grouped PLS, out-of-fold SHAP, and applicability-domain checks.
  - `03_corona_aop_report.py` — Six-protein serum corona screening, endpoint scorecard, uncertainty bands, and AOP report.
- [ ] Produce **visual abstract** and **3–4 min narrated walkthrough video** linked from `README.md`.
- [ ] Record concrete plugin or tooling friction encountered during development and file reproducible upstream bug reports where applicable.

**Exit gate:** All 6 skills, 10 MCP tools, 3 tutorials, visual abstract, walkthrough video, and live 20-task ablation report pass CI cleanly.

---

## Milestone M3 — Pre-`v1.0.0` Quality, Audit & Public Release
**Goal:** Close pre-release performance, prose, visual, and licence-audit gaps and publish `v1.0.0` under the dual licence (Apache-2.0 code; CC-BY-4.0 docs, tutorials, figures, and eval tasks).

### Pre-`v1.0.0` Quality, Language & Visual Polish (Ordered)
- [x] **1. Eliminate first-call AOP / scorecard import latency:** Keep `toxicity/aop.py` and `toxicity/scorecard.py` free of eager `numpy`, `scipy`, `sklearn`, `shap`, and `rdkit` imports when those modalities are omitted, keeping cold `generate_oecd_aop_report` calls well below 10 s MCP client timeouts on Windows and Linux.
- [x] **2. Reviewer-facing prose & metadata accuracy pass:** Rewrite `README.md`, `docs/`, `skills/*/SKILL.md`, and tutorial narration in plain, idiomatic technical prose and reconcile release-candidate metadata (all 6 `ProvenanceBadge` values including `unavailable`, `MCPServer` naming, dry-run GPU worker defaults, OECD framework attribution, `nanotox doctor` checks, and honest tutorial data-origin disclosures).
- [x] **3. Redesign `assets/visual_abstract.svg` (and matching `assets/icon.svg`):** Decouple pipeline stage fills from provenance badge hues, meet WCAG AA contrast, fix card/arrow geometry, illustrate a continuous `Fe3O4@SiO2@PEG-RGD` schematic alongside XRD, corona pH, and AOP motifs, condense software entrypoints into a compact footer rail, and ship light/dark `<picture>` variants.

### Pre-Release Audit & `v1.0.0` Cut
- [ ] Final pre-release audit for `v1.0.0`:
  - Verify `LICENSE`, `LICENSE-CC-BY-4.0`, `NOTICE`, `CONTRIBUTING.md`, and `docs/DATA_LICENCES.md` completeness and confirm zero `pending_fetch` manifest entries remain.
  - Scan tracked files for workstation paths, credentials, unreleased model IDs, `Co-Authored-By` trailers, and unverified data files.
  - Confirm clean-clone Quickstart (`scripts/review/clean_clone.ps1`) and GitHub Actions CI pass on Windows and Linux, and publish the tagged `v1.0.0` release.

---

## Phase 2 — Post-`v1.0.0` Field Validation & Planned Extensions

### Post-`v1.0.0` Scientist Pilot Validation (3–5 Sessions)
- [ ] Conduct **3–5 scientist pilot sessions** against `v1.0.0` using the protocol in `docs/PILOT_FEEDBACK.md`, logging setup times, stalls, calibration critiques, and resulting fixes for `v1.0.x` / `v1.1` follow-up releases.
- [ ] Participant domain background (nanochemistry, chemometrics, toxicology, computational biology)
- [ ] **Onboarding metrics:** install drop-off (`yes/no` + step), **time-to-first-verified-output** via `nanotox doctor` (target `< 5 min`), **tool-call failure rate**, and **repeat usage** on own research question or schema
- [ ] Unassisted completion and stall points across Tutorials `01`–`03`
- [ ] Scientific accuracy and clarity of core `VerificationCheck` diagnostics (Co Kα/Cu Kα, DLS/TEM, SA/V, steric burial, replicate leakage, AD/OOD)
- [ ] Instances where agent or skill outputs overstated certainty or omitted caveats
- [ ] Top two missing features or instrument conventions needed for routine lab use
- [ ] Fix PRs merged (and upstream issues filed, if applicable) in response to pilot findings

### Technical Extensions
- **Remaining 10 characterization modalities:** NTA, SEM, HRS, TPM, HPLC, Flow Cytometry, confocal Z-stack imaging, MRI, experimental magnetic hyperthermia curves, and raw vendor binary parsers (Malvern, XRDML, VAMAS/CasaXPS, FCS, OME-TIFF).
- **Live lab-GPU deployment** of **Boltz / Chai / AlphaFold / explicit-solvent OpenMM** production pipelines.
- **Blender Python/MCP bridge** for cutaway 3D renders of defective core-shell particles, grafted polymer brushes, and adsorbed corona proteins.
- **Multimodal GNN and spectral encoders** benchmarked against grouped PLS and GBDT baselines.
- **Lightweight web interface** if notebook and MCP workflows leave concrete usability gaps.
