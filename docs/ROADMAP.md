# Implementation Roadmap & Pilot Checklist

Tracks the phased build from architecture lock through **v0.1 (thin vertical spine)**, **v1.0 (full 6-skill workbench)**, scientist pilot validation, and Phase 2 extensions.

> **Current checkout (`0.2.0` RC):** The core library, 6 skills, 10 MCP tools, 20 evaluation tasks, 3 Marimo tutorials with `.ipynb` exports, and SHA-256 checksums for all 27 manifest sources are in place; `v0.1.0` is tagged. Still open: evaluation runs against real models, the recorded demo video, live remote GPU execution, and the scientist pilot sessions. Milestone checkboxes below stay unticked until each milestone's exit gate has been signed off.

---

## Milestone M0 — Foundation, Lean Tooling & Modular Real-Data Audit
**Goal:** Lock fast-installing tooling and verify **modular, licence-clean public datasets** before writing modeling demos.

- [ ] Initialize `uv` Python 3.12 workspace (`pyproject.toml` with lean core + `[extras]`/`[arrays]` optional groups, Apache-2.0 `LICENSE`, `NOTICE`, `CONTRIBUTING.md`, `ruff`, `pytest`, Windows & Linux CI).
- [ ] Audit and record exact licences, DOIs, checksums, and fetch policies in `docs/DATA_LICENCES.md` using **modular real-data fixtures per capability** (never blocking on a single monolithic paper):
  - **Diffraction references (v0.1):** COD / RRUFF open patterns for $\text{Fe}_3\text{O}_4$, $\gamma\text{-Fe}_2\text{O}_3$, Au, $\text{SiO}_2$ (Co Kα & Cu Kα conversion checks).
  - **Nanotoxicity / MVA tables (v0.1):** NanoPharos / eNanoMapper / CC-BY open nanotoxicity datasets with size, ZP, coating, dose, and bioassay endpoints.
  - **Serum corona structures (v0.1 → v1.0):** AFDB (CC-BY-4.0) / RCSB PDB (CC0) for HSA, transferrin, C3 first; then ApoA1, IgG Fc, fibrinogen.
  - **Ligand library (v0.1):** RDKit-verified SMILES for PEG oligomers, APTES/silane, thiol-PEG, cyclic/linear RGD.
  - **Additional surface/magnetic benchmarks (v1.0):** CC-BY open XPS/FTIR and VSM datasets for oxide/noble-metal core-shell NPs.
- [ ] Build `data/manifests/` + checksummed fetch-on-demand loader (zero invented data in `tutorials/` or `evals/`).
- [ ] Implement initial `nanotox doctor` CLI check and verify `uv sync` reproducibility across development machines.

**Exit gate:** `uv run pytest` and `uv run nanotox doctor` green; `docs/DATA_LICENCES.md` has zero unverified datasets; all v0.1 inputs resolve cleanly.

---

## Milestone M1 (v0.1) — Thin Vertical Spine & First Tagged Release (`v0.1.0`)
**Goal:** Ship a tight, deeply tested, researcher-runnable vertical slice end-to-end (`Geometry & RDKit Sterics → Multimodal QC & Leakage-Safe MVA → AFDB Corona Cache → Provenance-Badged Verdict`).

- [ ] `schemas/`: Pydantic v2 models for `NanoparticleSpec`, `LayerSpec`, `LigandSpec`, `VerificationCheck` (`check_name`, `status`, `mechanism`, `trigger_condition`, `scientific_rationale`, `measured_vs_threshold`), `ProvenanceBadge`, and v0.1 characterization schemas.
- [ ] `geometry/`: analytical + Monte Carlo polydispersity SA/V, surface-atom fraction, shell eccentricity/porosity/patchiness, `exposed_core_fraction`, and `Fe3O4@SiO2@PEG-RGD` benchmark fixture.
- [ ] `ligands/`: RDKit ETKDGv3/MMFF94s conformers, pH-dependent charge (`7.4` vs. `5.0`), Flory mushroom/transition/brush classification, cone angle, co-grafted burial ratio, rSASA.
- [ ] `characterization/` (v0.1 core 4): Parquet/JSON-LD FAIR bundle I/O + `VerificationCheck` QC extractors for **DLS/ZP, TEM (`D_h` vs `d_TEM`), XRD/TXRD (`Co Kα` vs `Cu Kα` guard), and Bioassay/ROS (dose metric, interference & replicate ID preservation)**.
- [ ] `mva/`: PCA, PLS/PLS-DA (VIP + permutation test), `GroupKFold`/batch-safe CV, automated leakage audit, RF/GBDT + bootstrap/conformal uncertainty, SHAP attributions, Hotelling $T^2$/Q-residual AD checks.
- [ ] `corona/` & `workers/`: AFDB/PDB local cache client (HSA, transferrin, C3), ZP/Debye-Hückel electrostatics, plus typed `WorkerRequest`/`WorkerResult` spec (remote GPU execution deferred to v1.0).
- [ ] `mcp_server.py` + `plugin.json` + **4 core `SKILL.md` skills**:
  1. `np-geometry-heterogeneity`
  2. `ligand-steric-rdkit`
  3. `multimodal-characterization-qc`
  4. `mva-leakage-safe-modeling`
- [ ] `evals/` (v0.1): **10–12 calibrated failure-mode tasks** + deterministic graders + `evals/runner.py` with explicit `public_models` GA allowlist (`bare` vs. `+MCP` vs. `+MCP+skills`).
- [ ] `tutorials/01_core_shell_sterics.py` (Marimo primary + exported `.ipynb` + standalone HTML) + clean-machine `nanotox doctor` verification (`< 5 min` time-to-first-verified-output).
- [ ] Tag `v0.1.0` once Windows & Linux CI pass.

**Exit gate:** Fresh clone reaches verified output via `nanotox doctor` + Tutorial 01 in `< 5 min`; 10–12 hard evals show measurable ablation delta on released models; all 4 skills load cleanly in Antigravity.

---

## Milestone M2 (v1.0) — Full 6-Skill Workbench, OECD AOP & Demo Media
**Goal:** Complete the dual-fixture 6-modality workbench, full evaluation matrix, all 3 tutorials, and shareable visual/video documentation.

- [ ] Add second benchmark fixture (`Fe3O4@Au@thiol-PEG-ligand`) and remaining 3 serum corona proteins (ApoA1, IgG, fibrinogen).
- [ ] Complete remaining Core 6 characterization loaders: **XPS/FTIR** (surface attenuation & bound-ligand shifts) and **VSM** (core-mass shell-dilution `VerificationCheck`).
- [ ] Implement remote lab-GPU worker adapter (`ssh_docker` / `slurm`) for optional Boltz/Chai/AF2 and short implicit-solvent OpenMM relaxation delta-RMSD.
- [ ] Complete `toxicity/`: full endpoint scorecard + **OECD AOP graph generator** with mandatory provenance badges.
- [ ] Add remaining **2 `SKILL.md` skills** (6 total):
  5. `corona-structure-interface`
  6. `nanotox-aop-reporting`
- [ ] Expand `evals/` to **15–25 calibrated failure-mode tasks** across 2–3 publicly released models × 3 ablations; drop or harden any task solved trivially (>90% bare-LLM pass rate).
- [ ] Ship Tutorials 02 & 03 (Marimo `.py` + `.ipynb` + standalone HTML):
  - `02_multimodal_txrd_mva.py` — Co Kα TXRD, DLS/TEM/XPS/VSM fusion, leakage-safe PLS, SHAP & AD warnings.
  - `03_corona_aop_report.py` — Serum protein corona (AFDB/PDB + ZP/pH), endpoint scorecard, uncertainty & OECD AOP report.
- [ ] Produce **visual abstract** and **one 3–4 min narrated walkthrough demo video** linked from `README.md`.
- [ ] Log concrete tooling/plugin friction findings during build and file reproducible upstream issues where real bugs surface.

**Exit gate:** All 6 skills, 3 tutorials, visual abstract, demo video, and full 15–25 task ablation report pass CI cleanly.

---

## Milestone M3 — Scientist Pilot Feedback & `v1.0.0` Public Release
**Goal:** Validate with domain researchers, measure onboarding friction, and publish `v1.0.0` under the dual licence (Apache-2.0 code; CC-BY-4.0 docs, tutorials, figures, and eval tasks).

### Pre-`v1.0.0` Quality, Language & Visual Polish (Ordered)
- [x] **1. Eliminate first-call AOP / scorecard import latency:** Keep `toxicity/aop.py` and `toxicity/scorecard.py` free of eager `numpy`, `scipy`, `sklearn`, `shap`, and `rdkit` imports when those modalities are not supplied, so `generate_oecd_aop_report` stays well under standard 10 s MCP client timeouts even on a cold Windows workstation.
- [x] **2. Reviewer-facing prose & accuracy pass across the repo:** Edit `README.md`, `docs/`, `skills/*/SKILL.md`, tutorial copy, and user-facing strings to remove promotional or AI-formulaic phrasing (e.g., *"fail quietly / fail loudly"*), and reconcile metadata drift (all 6 `ProvenanceBadge` values including `unavailable`, `MCPServer` naming, dry-run GPU worker wording, and package version alignment).
- [ ] **3. Redesign `assets/visual_abstract.svg` (and matching `assets/icon.svg`):** Decouple stage colors from provenance badge hues, fix WCAG AA contrast and card/arrow geometry, replace text-only boxes with a continuous schematic core-shell nanoparticle + XRD/corona/AOP motifs, compress software layers into a clean footer rail, and ship light/dark `<picture>` variants for GitHub dark mode.

### Pilot Validation & Release Audit
- [ ] Run **3–5 scientist pilot sessions** using the checklist below; log onboarding metrics, friction points, and shipped fixes in `docs/PILOT_FEEDBACK.md`.
- [ ] Resolve high-impact friction items before tagging `v1.0.0`.
- [ ] Pre-release audit for `v1.0.0`:
  - Confirm `LICENSE`, `NOTICE`, `CONTRIBUTING.md`, and `docs/DATA_LICENCES.md` are complete and all `pending_fetch` checksums are pinned.
  - Scan for local paths, credentials, unreleased model IDs, and unverified data artifacts.
  - Confirm GitHub Actions CI passes on Windows & Linux and publish the tagged `v1.0.0` release.

### 3–5 Scientist Pilot Feedback Checklist (Template)
- [ ] Participant background (e.g., nanochemistry, chemometrics, toxicology, computational bio)
- [ ] **Onboarding funnel metrics:** install drop-off (yes/no + step), **time-to-first-verified-output** via `nanotox doctor` (target `< 5 min`), **tool-call failure rate**, and **repeat usage** on own question/data
- [ ] Did tutorials 01–03 run end-to-end without help? Where did they stall?
- [ ] Were `VerificationCheck` warnings (Co Kα/Cu Kα, DLS/TEM, SA/V, steric burial, replicate leakage, AD/OOD) scientifically accurate and clear?
- [ ] Did any agent/skill explanation mislead or overstate confidence?
- [ ] Top 2 missing features or instrument conventions needed for their own lab data
- [ ] Concrete PRs/fixes shipped (and upstream issues filed, if applicable) in response to this participant's feedback

---

## Phase 2 — Planned Extensions (Post-v1)

- Remaining **10 characterization modalities**: NTA, SEM, HRS, TPM, HPLC, Flow Cytometry, Z-stack confocal, MRI, magnetic hyperthermia curves, plus raw vendor binary parsers (Malvern, XRDML, VAMAS/CasaXPS, FCS, OME-TIFF).
- Remote lab GPU deployment of **Boltz / Chai / AlphaFold / all-atom OpenMM** workflows beyond optional hooks.
- **Blender Python/MCP bridge** for high-resolution cutaway renders of heterogeneous core-shell NPs + ligands + protein corona.
- Multimodal **GNN / spectral encoders** benchmarked against interpretable MVA/GBDT baselines.
- Lightweight **interactive web workbench** (only if notebooks + Antigravity plugin leave clear UX gaps).
