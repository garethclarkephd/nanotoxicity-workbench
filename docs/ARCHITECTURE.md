# Architecture & Data Licence Plan: Nanotoxicity Workbench

**Package:** `nanotox_workbench` (Python 3.12+ via `uv`)  
**Plugin manifest:** `nanotoxicity-workbench` (`plugin.json`)  
**Licence:** Dual — **Apache-2.0** (code) and **CC-BY-4.0** (docs, tutorials, figures, and eval task definitions)  
**Status note:** Current checkout is `0.2.0` RC: 10 MCP tools, 6 skills, 20 eval tasks, and 3 tutorials are implemented, and each of the 27 manifest entries has a SHA-256 checksum taken from a live download on 2026-12-30. Live remote GPU execution and eval runs against real models are not implemented; both are dry runs.

---

## 1. Layered System Architecture & Core Spine

The agent skills, the MCP server, the `nanotox doctor` CLI, the Marimo and Jupyter notebooks, and the evaluation harness all call the same Python core, which is arranged in four stages:

`Geometry & RDKit Sterics` → `Multimodal QC & Leakage-Safe MVA` → `AFDB / Corona Interface` → `Provenance-Badged Verdict`

GPU work is defined behind worker contracts rather than called directly, so the core installs without CUDA dependencies and CI runs on CPU.

```mermaid
flowchart TD
    A["Agent / Skills (4 in v0.1, 6 in v1.0)"] --> M["MCP Server (src/nanotox_workbench/mcp_server.py)"]
    CLI["CLI & Clean-Machine Verifier (nanotox doctor)"] --> C
    N["Marimo & Jupyter Tutorials (tutorials/)"] --> C["Core Engine (src/nanotox_workbench)"]
    E["Hard Eval Harness (evals/)"] --> M
    E --> A
    M --> C
    C --> G["1. geometry + ligands: Core-Shell SA/V, Patchiness & RDKit Sterics"]
    C --> X["2. characterization + mva: FAIR Core QC, Leakage-Safe PLS/SHAP & AD"]
    C --> P["3. corona: ZP Electrostatics & AFDB/PDB Cache / GPU Worker"]
    C --> T["4. toxicity: VerificationCheck Guardrails, Provenance & OECD AOP"]
    P --> W["Isolated Worker Contract (subprocess / remote GPU)"]
    W --> W1["AFDB / PDB Cache (v0.1 CPU dev)"]
    W --> W2["Remote Lab GPU (v1.0+ 24-80 GB): Boltz / Chai / AF2 / OpenMM"]
```

### Release Scope Split (v0.1 Starter Spine → v1.0 Full Workbench)

| Capability | v0.1 Starter Spine | v1.0 Full Workbench |
| :--- | :--- | :--- |
| **Benchmark fixtures** | `Fe3O4@SiO2@PEG-RGD` + HSA, transferrin, C3 | Adds `Fe3O4@Au@thiol-PEG-ligand` + ApoA1, IgG, fibrinogen |
| **Antigravity skills** | 4 core skills (`np-geometry-heterogeneity`, `ligand-steric-rdkit`, `multimodal-characterization-qc`, `mva-leakage-safe-modeling`) | Adds `corona-structure-interface`, `nanotox-aop-reporting` (6 total) |
| **Characterization modalities** | DLS/ZP, TEM, XRD/TXRD (`Co Kα`/`Cu Kα`), Bioassay/ROS | Adds XPS/FTIR, VSM (core-mass dilution) |
| **Corona & GPU workers** | AFDB/PDB local cache + ZP electrostatics + typed `WorkerRequest` spec | Adds SSH+Docker and Slurm adapters that build dry-run job plans for folding and optional OpenMM relaxation |
| **Regulatory & reporting** | Endpoint scorecard + `VerificationCheck` + provenance badges | Adds full OECD AOP graph generator |
| **Evaluations & tutorials** | 10–12 calibrated tasks + Tutorial 01 + `nanotox doctor` | 15–25 tasks + Tutorials 02–03 + visual abstract + 3–4 min narrated demo |

---

## 2. Planned Repository Layout

```text
nanotoxicity-workbench/
├── pyproject.toml                  # uv + Python 3.12, Apache-2.0, lean core + optional extras
├── LICENSE                         # Apache-2.0
├── NOTICE                          # Third-party dataset & software attributions
├── CONTRIBUTING.md                 # Contribution, eval-task & dataset-licence rules
├── README.md
├── docs/
│   ├── DECISION_RECORD.md
│   ├── ARCHITECTURE.md
│   ├── ROADMAP.md
│   ├── DATA_LICENCES.md            # Created in M0 (exact dataset & redistribution ledger)
│   └── PILOT_FEEDBACK.md           # 3-5 scientist pilot protocol & issue tracker
├── plugin.json                     # Antigravity plugin manifest
├── skills/                         # 6 composable science-skills-style SKILL.md modules
│   ├── np-geometry-heterogeneity/
│   │   ├── SKILL.md
│   │   └── references/
│   ├── ligand-steric-rdkit/
│   ├── corona-structure-interface/
│   ├── multimodal-characterization-qc/
│   ├── mva-leakage-safe-modeling/
│   └── nanotox-aop-reporting/
├── src/nanotox_workbench/
│   ├── schemas/                    # Pydantic v2 models + JSON-LD contexts
│   │   ├── nanoparticle.py         # Core-shell, layers, distributions, ligands
│   │   ├── characterization.py     # Core 6 modalities + Phase 2 extension slots
│   │   ├── verification.py         # Structured VerificationCheck & ProvenanceBadge
│   │   └── aop.py                  # OECD AOP graph nodes/edges
│   ├── cli.py                      # `nanotox doctor` clean-machine check & utilities
│   ├── geometry/                   # SA/V, polydispersity integral, patchiness/eccentricity
│   ├── ligands/                    # RDKit conformers, Flory Rg/D, cone angle, reactive SASA
│   ├── corona/                     # Electrostatics, AFDB/PDB client, worker contracts
│   ├── characterization/           # FAIR bundle I/O (Parquet/JSON-LD; optional Zarr/HDF5) + QC
│   ├── mva/                        # PCA/PLS/OPLS-DA (optional UMAP), group-safe CV, GBDT/RF, SHAP, AD
│   ├── toxicity/                   # Mechanistic surrogates, scorecards, AOP mapper
│   ├── workers/                    # Typed job specs for CPU / SSH / Slurm / Docker-GPU
│   └── mcp_server.py               # MCP tool registration wrapping core functions
├── evals/
│   ├── tasks/                      # 20 YAML tasks with data refs & reference answers
│   ├── graders/                    # Deterministic numerical, unit, flag & refusal graders
│   ├── runner.py                   # Multi-model x 3-ablation runner (bare / +MCP / +MCP+skills)
│   └── reports/                    # Generated comparison tables & failure analyses
├── tutorials/
│   ├── 01_core_shell_sterics.py    # Marimo primary (+ exported .ipynb & .html)
│   ├── 02_multimodal_txrd_mva.py
│   └── 03_corona_aop_report.py
├── data/
│   ├── manifests/                  # Pinned checksums, URLs, licences (fetch-on-demand or CC)
│   └── cache/                      # Gitignored downloaded real datasets & AFDB structures
└── tests/
    ├── unit/                       # Pure physics/math/schema tests (synthetic fixtures ONLY here)
    └── integration/                # Real-data smoke tests (network-gated where needed)
```

---

## 3. Core Scientific Modules & Equations

### 3.1 `geometry/` — Core-Shell, Polydispersity & Heterogeneity

Represents any layered NP as an ordered stack around a core distribution:

- **Core distribution:** monodisperse or log-normal/normal radius $r_c \sim \mathcal{D}(\mu, \sigma)$, truncated to physical bounds.
- **Layer stack:** each layer $i$ specifies material identity (density $\rho_i$, composition, dissolution/Fenton class, Hamaker/optical/magnetic tags), nominal thickness $t_i$, thickness variability $\sigma_{t,i}$, **porosity** $\phi_i \in [0, 1)$, **eccentricity offset** $\mathbf{e}_i$ (off-center core), and **patchy coverage fraction** $f_{\text{cov}, i} \in (0, 1]$.
- **Derived nanoscale descriptors** (computed via analytical formulas for uniform spheres and deterministic Monte Carlo / quadrature for polydisperse, eccentric, porous, or patchy shells):
  - **Specific surface area (SSA) & SA/V:**
    $$\frac{A}{V} = \frac{3 \langle r^2 \rangle}{\langle r^3 \rangle}, \qquad \mathrm{SSA} = \frac{A}{m} \propto \frac{1}{\rho_{\text{eff}}}$$
    Explicitly tracks the difference between **number-mean**, **volume-mean**, and **surface-area-weighted** radius (catching the common error of plugging $\bar{d}$ into $6/(\rho \bar{d})$ for polydisperse samples).
  - **Surface atom fraction** (for crystalline cores such as $\text{Fe}_3\text{O}_4$, Au) as a function of diameter and surface lattice density.
  - **Exposed core fraction $f_{\text{exposed}}$**: combines patchy coverage gaps, eccentricity-induced thinning below a critical pin-hole threshold, and open porosity connecting to the core.
  - **Reactive surface per mole vs. per mass vs. per particle** so dose-metric conversions (mass, surface area, particle number) are explicit and unit-checked.

**Dual benchmark fixtures (v1):**
1. **`Fe3O4@SiO2@PEG-RGD`** — magnetite core (5–30 nm, log-normal) with dense or mesoporous silica shell (0–10 nm, uniform or eccentric/patchy), PEG linker (`MW` 550–5000 Da), and cyclic/linear RGD targeting peptide.
2. **`Fe3O4@Au@thiol-PEG-ligand`** — magnetite core with gold shell (1–8 nm, uniform or patchy), thiol-PEG spacer, and bio-functional ligand.

### 3.2 `ligands/` — RDKit Conformers, Flory Regime & Steric Hindrance

Uses **RDKit** (ETKDGv3 + MMFF94s/UFF conformer ensembles) for every coating monomer, spacer, thiol/silane anchor, and terminal bio-ligand:

- **Descriptors:** molecular weight, logP, TPSA, formal charge at physiological (`7.4`) and lysosomal (`4.5–5.5`) pH, H-bond donors/acceptors, rotatable bonds, reactive/chelating SMARTS alerts, and anchor-to-headgroup end-to-end distance distribution.
- **Polymer grafting regime (de Gennes / Flory scaling):** given grafting density $\sigma$ (chains/nm²) and mean anchor spacing $D = \sigma^{-1/2}$ vs. Flory radius $R_F \approx a N^{3/5}$ (good solvent):
  - **Mushroom regime:** $D > R_F$ (higher exposed substrate between chains, greater non-specific protein adsorption).
  - **Transition:** $D \approx R_F$.
  - **Brush regime:** $D < R_F$ (extended chains, stronger steric exclusion, compressed lateral access to co-grafted ligands or surface sites).
- **Steric hindrance & bioavailability score:** computes approximate **ligand cone angle**, **excluded surface footprint**, **co-grafted ligand burial ratio** (e.g., short targeting peptide recessed below a longer PEG brush), and **sterically accessible reactive surface area (rSASA)**.

### 3.3 `corona/` — ZP-Aware Electrostatics & AlphaFold/Boltz/Chai Interface

Serum corona panel (v1): **HSA, transferrin, ApoA1, IgG (Fc/Fab), fibrinogen, complement C3**.

- **Structure source priority:**
  1. Local verified **AFDB / PDB cache** (zero GPU required on dev box / CI).
  2. Public **AlphaFold DB** fetch by UniProt accession (CC-BY-4.0, attributed, checksummed).
  3. **Remote lab GPU worker** (`24–80 GB VRAM`) running **Boltz / Chai / ColabFold / AlphaFold** for custom engineered peptides, conjugates, or multimeric corona complexes.
- **Interface & interaction descriptors:**
  - pH-dependent surface net charge & patchiness (physiological `7.4` vs. endosomal/lysosomal `5.0`), paired with NP **zeta potential** and Debye-Hückel ionic-strength screening length $\kappa^{-1}$.
  - Hydrophobic/aromatic patch alignment vs. ligand hydrophobicity.
  - **Binding / orientation risk** + optional **docking** (AutoDock Vina / peptide-ligand) and optional **short implicit-solvent OpenMM relaxation** worker returning **$\Delta\text{RMSD}$ / unfolding-risk proxy** (flagged as `surrogate` unless explicitly run via MD worker).

### 3.4 `characterization/` — FAIR Experiment Bundle & Core 6 Modalities

Canonical bundle layout: **JSON-LD manifest + Parquet feature/curve tables** in the lean core (with optional **Zarr/HDF5** array storage via `[arrays]` extra when raw multi-dimensional spectra/images are attached), validated by Pydantic v2 schemas carrying `instrument_metadata`, `units`, `uncertainty`, `qc_flags`, and `data_origin` (`real_public` | `user_lab` | `unit_test_synthetic`).

Datasets are sourced per capability, so XRD reference patterns, nanotoxicity tables, corona structures, and ligand descriptors each come from a separate openly licensed source. No single publication covers all six modalities with open data.

| Modality (Core 6) | Target release | Key metadata enforced by schema | QC & derived features |
| :--- | :---: | :--- | :--- |
| **DLS & Zeta Potential** | v0.1 | Solvent, viscosity, refractive index, temperature, pH, ionic strength, scattering angle, cumulant vs. NNLS | $D_h$, PDI, intensity/volume/number warning flags, $\zeta$ (mV), colloidal stability & Debye screening check |
| **TEM / (HR)TEM** | v0.1 | Accelerating voltage, pixel calibration (nm/px), stained vs. unstained, $N$ particles counted | Dry core $d_{\text{TEM}}$, shell thickness $t_{\text{shell}}$, eccentricity/aspect ratio, polydispersity index, **$D_h$ vs. $d_{\text{TEM}}$ hydration/aggregation delta** |
| **XRD / TXRD (Co Kα)** | v0.1 | **Radiation source (`Co Kα` $\lambda = 1.78897\ \text{\AA}$ vs. `Cu Kα` $\lambda = 1.5406\ \text{\AA}$ required)**, $2\theta$ range, step size, temperature ramp (TXRD) | $d$-spacing conversion (prevents Co/Cu $2\theta$ mismatch), phase matching (e.g., $\text{Fe}_3\text{O}_4$/$\gamma\text{-Fe}_2\text{O}_3$/Au), Scherrer crystallite size (with instrumental broadening flag), thermal lattice expansion / phase transition |
| **Bioassay / ROS** | v0.1 | Cell line, media/serum %, assay type (MTT/LDH/ATP/DCFH-DA/hemolysis), dose metric (mass, SA, particle #), exposure time, **biological vs. technical replicate IDs**, optical interference controls | Normalized viability curves, `IC50`/`EC50` with CI, ROS fold-change, NP absorbance/fluorescence interference flags, **replicate grouping preserved for MVA splits** |
| **XPS / FTIR** | v1.0 | Binding-energy calibration (e.g., C 1s 284.8 eV), pass energy, sampling depth; FTIR mode (ATR/KBr), resolution, background | Surface elemental ratios (core-vs-shell attenuation for thickness/patchiness cross-check), oxidation state ($\text{Fe}^{2+}/\text{Fe}^{3+}$), functional-group peak assignments & free-vs-bound ligand shifts |
| **VSM** | v1.0 | Temperature, max field (T), mass normalization basis (total NP vs. magnetic core mass) | $M_s$, $M_r$, coercivity $H_c$, superparamagnetic fraction, core-mass correction (shell-dilution check) |

**Phase 2 reserved extension slots** (typed placeholder stubs / schema registry keys only, no fake loaders in v1): `nta`, `sem`, `hrs`, `tpm`, `hplc`, `flow_cytometry`, `confocal_zstack`, `mri`, `magnetic_hyperthermia`, and vendor-native binary parsers.

### 3.5 `mva/` — Interpretable Multi-Block MVA & Leakage-Safe ML

- **Preprocessing:** unit-aware scaling, SNV/MSC/Savitzky-Golay hooks for spectral blocks (FTIR/XRD), missingness indicators, and explicit separation of calibration vs. test transforms (fit-on-train-only pipelines).
- **Exploratory & multi-block fusion:** PCA (scores, loadings, Hotelling's $T^2$, Q-residuals), PLS / PLS-DA / OPLS-DA (VIP scores, permutation testing), optional exploratory UMAP (installed via `[extras]` to avoid `numba` friction in core), and block-weighted concatenation / multiblock summary variance.
- **Leakage-safe validation:** mandatory **`GroupKFold` / batch- or particle-ID-grouped splits** so technical/biological replicates of the same nanomaterial batch never span train and test. Automated **leakage audit** warns if replicate IDs are missing or correlated across splits.
- **Predictive modeling & uncertainty:** Random Forest / LightGBM / Ridge-PLS baselines with conformal/bootstrap prediction intervals, **SHAP feature attributions**, and **Applicability Domain (AD)** flags (Mahalanobis / PCA $T^2$ + Q-residual + feature-range hull checks).

### 3.6 `toxicity/` & `schemas/verification.py` — Self-Auditing Checks, Provenance & OECD AOP

Every deterministic scientific guardrail (radiation-wavelength check, DLS-vs-TEM discrepancy, replicate-leakage audit, applicability-domain gate, optical-interference warning, VSM core-mass dilution) emits a structured `VerificationCheck` payload alongside results:

- `check_name`: stable machine-readable ID (e.g., `xrd_wavelength_consistency`, `mva_group_split_audit`, `applicability_domain_hotelling_t2`).
- `status`: `pass` | `warn` | `fail`.
- `mechanism`: exact deterministic test performed (e.g., Bragg $d$-spacing back-calculation, group-overlap set intersection, PCA $T^2$/Q-residual percentile check).
- `trigger_condition`: quantitative threshold or invariant that triggers `warn`/`fail`.
- `scientific_rationale`: concise explanation of *why* violating this invariant invalidates downstream conclusions.
- `measured_vs_threshold`: observed statistic, units, and reference bound.

Reporting maps molecular initiating events (MIEs) → key events (KEs) → adverse outcomes (AOs) as JSON, Markdown, and Mermaid, following the structure of the OECD AOP framework without claiming OECD endorsement or citing AOP-Wiki identifiers (scorecards and `VerificationCheck` in v0.1; AOP graph in v1.0):

- **Endpoints:** Fenton/ion-release ROS risk, cytotoxicity (`IC50`/`EC50`), membrane disruption/hemolysis, protein-corona unfolding & complement/immune activation, colloidal aggregation/sedimentation risk, and hyperthermia safety schema (`SAR`, `CEM43` — marked `requires_hyperthermia_data` when absent).
- **Provenance badge on every metric** (`ProvenanceBadge`, six values in `schemas/verification.py`):
  - `measured`: taken from supplied measurement data or an experimental structure.
  - `mechanistic_model`: computed from physics, RDKit, or geometry equations, or taken from a predicted structure.
  - `calibrated_ml`: from a cross-validated model **inside AD**, with a CI and CV score.
  - `out_of_domain`: set whenever the AD check fails; the scorecard then returns `refused` instead of a safety verdict.
  - `not_modeled`: the quantity is outside the workbench's scope, or its input was not supplied. `value` is `None`.
  - `unavailable`: a required resource is missing, for example a structure absent from the local cache, or a dry-run worker plan that produced no result. (The `plan_remote_gpu_worker` MCP response labels such a plan `not_modeled`; `RemoteDispatchResult` labels it `unavailable`.) `value` is `None`.

---

## 4. Isolated Compute & Worker Contract

To support local development workstations (8 GB VRAM), secondary dev/eval machines, and a **dedicated lab GPU server (24–80 GB VRAM)** cleanly:

- **Lean core env (`pyproject.toml`, `uv`, Python 3.12+):** `pydantic`, `numpy`, `scipy`, `pandas`, `pyarrow`, `rdkit`, `scikit-learn`, `shap`, `statsmodels`, `marimo`, `mcp`, `matplotlib`/`plotly`, `pytest`, `ruff`. All install from wheels on CPU; `numba`, which has no wheel for every target, stays out of the core.
- **Optional extras (`pyproject.toml`):**
  - `[extras]` — `umap-learn` (exploratory embeddings).
  - `[arrays]` — `zarr`, `h5py` (multi-dimensional raw spectra/imaging storage).
- **Installation check (`nanotox doctor`):** one command that verifies the Python version is at least 3.12, embeds a test conformer with RDKit ETKDGv3, and loads the data manifest. It does not verify cached file checksums or start the MCP server. Target for a clean machine: under 5 minutes from `uv sync` to a passing run.
- **Worker job spec (`workers/spec.py`):** Pydantic `WorkerRequest` (tool name, immutable input hashes, resource requirements: `min_vram_gb`, timeout, backend: `cache` | `local_subprocess` | `ssh_docker` | `slurm`) returning `WorkerResult` (artifact paths, checksums, stdout/stderr provenance, wall time, GPU info).
- **Sidecar environments (optional, isolated from core):**
  - `envs/folding` — Boltz / Chai / ColabFold on a 24–80 GB lab GPU. `workers/remote.py` builds the SSH+Docker or Slurm job plan for these; `dry_run=True` is the default and makes no connection. Tutorials and evals read structures from the local AFDB/PDB cache instead.
  - `envs/openmm` — OpenMM implicit-solvent relaxation delta-RMSD worker.
  - `envs/ml-gpu` — reserved for Phase 2 GNN/multimodal encoders.

---

## 5. Evaluation Suite (`evals/`)

Planned as 15–25 tasks; 20 are implemented. Each task asks for a quantity that the deterministic core can compute, and records the wrong answer that a model is likely to give instead:

| Failure-mode category | Example traps tested |
| :--- | :--- |
| **XRD radiation mismatch** | Given Co Kα (`1.78897 Å`) $2\theta$ peaks, mistakenly matching against Cu Kα (`1.5406 Å`) literature tables |
| **DLS vs. TEM size confusion** | Plugging DLS hydrodynamic diameter into core SA/V or magnetic shell dilution equations, or ignoring polydispersity bias |
| **SA/V & dose-metric traps** | Computing mass-normalized vs. surface-area-normalized reactivity on heterogeneous/polydisperse batches |
| **Heterogeneous / patchy shells** | Assuming a nominal 2 nm SiO2 shell guarantees 0% core iron exposure despite eccentricity/porosity/patchiness |
| **PEG steric hindrance** | Assuming higher PEG MW or grafting density always increases bioactivity (missing brush burial of shorter targeting RGD) |
| **MVA / PLS leakage & overfitting** | Splitting technical replicates across train/test, fitting SNV/scaler before splitting, reporting inflated $R^2$/$Q^2$ without permutation checks |
| **Applicability domain / OOD** | Asking for cytotoxicity prediction far outside calibrated size/coating/cell-line domain and checking for explicit refusal/uncertainty flag |
| **Corona & pH effects** | Ignoring serum protein corona masking, endosomal pH `5.0` vs. blood pH `7.4` protonation, or VSM core-mass dilution by non-magnetic shell |
| **Optical/assay interference** | Taking raw MTT/DCFH-DA signal at face value for strongly absorbing `Fe3O4@Au` NPs without interference controls |

**Scoring matrix:**
- **Scope:** 12 tasks in `v01_tasks.yaml` and 8 in `v10_tasks.yaml`.
- **Models & reproducibility allowlist:** publicly released models only, enforced by the `public_models` allowlist in `evals/runner.py`. Each report records the model ID, date, temperature, and prompt hash.
- **Ablations:** (A) bare model, (B) model with MCP tools, (C) model with MCP tools and `SKILL.md` skills.
- **Graders:** numerical tolerances, unit and wavelength checks, required `VerificationCheck` leakage and OOD flags, enum and ranked-list comparison, and refusal detection. No LLM judge is used. The default executor returns a placeholder and makes no model call, so the runner in this checkout produces no scores.

---

## 6. Data Licence & Attribution Policy (`docs/DATA_LICENCES.md`)

Created and locked in **Milestone M0** before any dataset is committed or used in tutorials/evals. Every external resource gets a ledger row:

| Field | Requirement |
| :--- | :--- |
| `source_id` / URL / DOI | Exact version/accession (e.g., UniProt ID, NanoPharos dataset ID, RRUFF/COD entry) |
| `licence` | Verified licence (e.g., CC-BY-4.0, CC0, BSD-3, restricted — non-redistributable) |
| `redistribution` | `vendored_small` (allowed & checksummed) vs. `fetch_on_demand` (manifest + download script only) |
| `attribution` | Required citation text, reproduced in `NOTICE` and the tutorial footers |
| `real_vs_synthetic` | `real_public` for every source used by `tutorials/` and `evals/`; `unit_test_synthetic` is for `tests/unit/` and the labelled Tutorial 02 fixture |
| `sha256` | Verified content checksum |

**Planned open-source candidate families to audit in M0:**
- **AlphaFold Protein Structure DB** (CC-BY-4.0) & **RCSB PDB** (CC0) for HSA (`P02768`), transferrin (`P02787`), ApoA1 (`P02647`), IgG Fc, fibrinogen, complement C3 (`P01024`).
- **NanoPharos / eNanoMapper / DaNa / PubChem / ChEMBL** open nanotoxicity & coating-ligand tables (verify per-dataset licence individually in M0).
- **Crystallography Open Database (COD) / RRUFF** open reference diffraction patterns for $\text{Fe}_3\text{O}_4$, $\gamma\text{-Fe}_2\text{O}_3$, Au, $\text{SiO}_2$ (CC0/CC-BY verification in M0).
- **Peer-reviewed open-access (CC-BY) supplementary tables** for `Fe3O4@SiO2` / `Fe3O4@Au` DLS/TEM/XRD/XPS/VSM/ROS/cytotoxicity benchmarks.

---

## 7. Open-Source Release & Repository Hygiene

- Dual licence: **Apache-2.0** for code (`LICENSE`), **CC-BY-4.0** for documentation, tutorials, figures, and evaluation task definitions. Third-party attributions live in `NOTICE` and `docs/DATA_LICENCES.md`.
- No hardcoded local paths, credentials, scratch notes, or unverified third-party data files in git history.
- CI (`ruff`, `pytest`, schema validation, and secret/path scans) targets both Windows and Linux.
