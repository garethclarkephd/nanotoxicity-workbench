# Architecture & Data Licence Plan: Nanotoxicity Workbench

**Package:** `nanotox_workbench` (Python 3.12+ via `uv`)  
**Plugin manifest:** `nanotoxicity-workbench` (`plugin.json`, `mcp_config.json`)  
**Licence:** Dual — **Apache-2.0** (code) and **CC-BY-4.0** (docs, tutorials, figures, and eval task definitions)  
**Status note:** Current release is `v1.0.0`. Ten MCP tools, six skills, 20 evaluation tasks, pluggable live GA model executors, remote GPU staging/verification adapters, and three tutorials are implemented, and all 27 manifest entries carry SHA-256 checksums verified from live downloads on `2026-12-30`. Both remote GPU dispatch and the evaluation runner default to dry-run mode unless explicitly invoked with live credentials.

---

## 1. Layered System Architecture & Core Spine

Agent skills, the `MCPServer` endpoint, the `nanotox doctor` CLI, the Marimo and Jupyter tutorials, and the evaluation harness all call the same Python package, organized as a four-stage analysis pipeline:

`Geometry & RDKit Sterics` → `Multimodal QC & Leakage-Safe MVA` → `AFDB / Corona Interface` → `Provenance-Badged Verdict`

Compute-heavy structure prediction and molecular dynamics steps sit behind typed worker contracts rather than direct imports, keeping the core package installable from standard CPU wheels and runnable in standard CI environments.

```mermaid
flowchart TD
    A["Agent / Skills (4 in v0.1, 6 in v1.0)"] --> M["MCP Server (src/nanotox_workbench/mcp_server.py)"]
    CLI["CLI & Smoke Check (nanotox doctor)"] --> C
    N["Marimo & Jupyter Tutorials (tutorials/)"] --> C["Core Engine (src/nanotox_workbench)"]
    E["Evaluation Harness (evals/)"] --> M
    E --> A
    M --> C
    C --> G["1. geometry + ligands: Core-Shell SA/V, Patchiness & RDKit Sterics"]
    C --> X["2. characterization + mva: FAIR Core QC, Leakage-Safe PLS/SHAP & AD"]
    C --> P["3. corona: ZP Electrostatics & AFDB/PDB Cache / GPU Worker"]
    C --> T["4. toxicity: VerificationCheck Diagnostics, Provenance & AOP Graph"]
    P --> W["Isolated Worker Contract (subprocess / remote GPU)"]
    W --> W1["AFDB / PDB Cache (v0.1 CPU dev)"]
    W --> W2["Remote Lab GPU (v1.0+ 24-80 GB): Boltz / Chai / AF2 / OpenMM"]
```

### Release Scope Split (`v0.1` Spine → `v1.0` Full Workbench)

| Capability | `v0.1` Initial Spine | `v1.0` Full Workbench |
| :--- | :--- | :--- |
| **Benchmark fixtures** | `Fe3O4@SiO2@PEG-RGD` + HSA, transferrin, C3 | Adds `Fe3O4@Au@thiol-PEG-ligand` + ApoA1, IgG, fibrinogen |
| **Agent skills** | 4 core skills (`np-geometry-heterogeneity`, `ligand-steric-rdkit`, `multimodal-characterization-qc`, `mva-leakage-safe-modeling`) | Adds `corona-structure-interface`, `nanotox-aop-reporting` (6 total) |
| **Characterization modalities** | DLS/ZP, TEM, XRD/TXRD (`Co Kα`/`Cu Kα`), Bioassay/ROS | Adds XPS/FTIR and VSM (core-mass dilution) |
| **Corona & GPU workers** | AFDB/PDB local cache + ZP electrostatics + typed `WorkerRequest` spec | Adds SSH+Docker and Slurm adapters generating dry-run job plans for folding and optional OpenMM relaxation |
| **Reporting & pathways** | Endpoint scorecard + `VerificationCheck` + provenance badges | Adds adverse outcome pathway (AOP) graph generator following the OECD framework |
| **Evaluations & tutorials** | 10–12 calibrated tasks + Tutorial 01 + `nanotox doctor` | 15–25 tasks + Tutorials 02–03 + visual abstract + 3–4 min narrated walkthrough |

---

## 2. Repository Layout

```text
nanotoxicity-workbench/
├── pyproject.toml                  # uv + Python 3.12+, Apache-2.0, CPU core + optional extras
├── LICENSE                         # Apache-2.0 (code)
├── LICENSE-CC-BY-4.0               # CC-BY-4.0 legal code (docs, tutorials, figures, eval tasks)
├── NOTICE                          # Third-party dataset & 27 pinned manifest attributions
├── CITATION.cff                    # Machine-readable software citation metadata
├── CONTRIBUTING.md                 # Contribution, eval-task & dataset-licence rules
├── README.md
├── assets/                         # Light/dark visual abstracts and core-shell icon SVGs
├── docs/
│   ├── DECISION_RECORD.md
│   ├── ARCHITECTURE.md
│   ├── ROADMAP.md
│   ├── DATA_LICENCES.md            # Audited dataset & redistribution ledger
│   ├── DEMO_STORYBOARD.md          # 3.5-min narrated walkthrough storyboard
│   ├── TDD_PLAN.md                 # Parallel-agent TDD build plan
│   └── PILOT_FEEDBACK.md           # Post-v1.0.0 scientist pilot protocol & triage log
├── plugin.json                     # Antigravity plugin manifest
├── mcp_config.json                 # MCP server launch configuration
├── skills/                         # 6 SKILL.md agent skill definitions
│   ├── np-geometry-heterogeneity/SKILL.md
│   ├── ligand-steric-rdkit/SKILL.md
│   ├── corona-structure-interface/SKILL.md
│   ├── multimodal-characterization-qc/SKILL.md
│   ├── mva-leakage-safe-modeling/SKILL.md
│   └── nanotox-aop-reporting/SKILL.md
├── src/nanotox_workbench/
│   ├── schemas/                    # Pydantic v2 models + JSON-LD contexts
│   │   ├── nanoparticle.py         # Core-shell, layers, distributions, ligands
│   │   ├── characterization.py     # Core modalities + Phase 2 extension slots
│   │   ├── surface_spectroscopy.py # XPS and FTIR records
│   │   ├── magnetometry.py         # VSM hysteresis and mass-normalization records
│   │   ├── verification.py         # Structured VerificationCheck & ProvenanceBadge
│   │   └── aop.py                  # AOP graph nodes, edges & AOP-Wiki refs
│   ├── cli.py                      # `nanotox doctor` / `nanotox fetch` CLI
│   ├── data_loader.py              # Manifest parser & SHA-256 verified cache loader
│   ├── geometry/                   # SA/V, polydispersity moments, patchiness/eccentricity
│   ├── ligands/                    # RDKit conformers, Flory Rg/D, cone angle, reactive SASA
│   ├── corona/                     # Electrostatics, AFDB/PDB cache client
│   ├── characterization/           # FAIR bundle I/O (Parquet/JSON-LD) + 6-modality QC
│   ├── mva/                        # PCA/PLS, grouped CV, GBDT, SHAP, group-centroid AD
│   ├── toxicity/                   # Endpoint scorecards & AOP graph builder
│   ├── workers/                    # Typed job specs & SSH+Docker / Slurm GPU adapters
│   └── mcp_server.py               # MCPServer tool registration wrapping core functions
├── evals/
│   ├── tasks/                      # 20 YAML tasks with data refs & reference answers
│   ├── graders/                    # Deterministic numerical, unit, flag & refusal graders
│   ├── public_models.yaml          # Allowlist of publicly released GA models
│   ├── executors.py                # Pluggable Anthropic / Gemini / OpenAI / CLI executors
│   └── runner.py                   # Multi-model x 3-ablation runner (dry-run default)
├── tutorials/
│   ├── 01_core_shell_sterics.py    # Marimo primary (+ synced .ipynb export)
│   ├── 02_multimodal_txrd_mva.py
│   └── 03_corona_aop_report.py
├── data/
│   ├── manifests/                  # v01_sources.yaml + verified aop_wiki_refs.yaml
│   └── cache/                      # Gitignored downloaded public datasets & AFDB/PDB structures
├── scripts/
│   ├── run_pytest.ps1              # Venv-enforced PowerShell pytest runner
│   └── review/                     # 60-check reviewer audit, cold-start & clean-clone harness
└── tests/
    ├── unit/                       # Physics, math, CLI, worker, and schema unit tests
    └── integration/                # End-to-end pipeline and tutorial smoke tests
```

---

## 3. Core Scientific Modules & Equations

### 3.1 `geometry/` — Core-Shell Polydispersity & Shell Heterogeneity

Models a layered nanoparticle as an ordered concentric stack around a core size distribution:

- **Core distribution:** monodisperse or truncated log-normal radius $r_c \sim \mathcal{D}(\mu, \sigma)$ constrained to positive physical bounds.
- **Layer stack:** each layer $i$ records material identity (density $\rho_i$, composition, dissolution/Fenton class, Hamaker/optical/magnetic tags), nominal thickness $t_i$, thickness standard deviation $\sigma_{t,i}$, **porosity** $\phi_i \in [0, 1)$, **eccentricity offset** $\mathbf{e}_i$ (off-center core), and **patchy coverage fraction** $f_{\text{cov}, i} \in (0, 1]$.
- **Derived nanoscale descriptors** (evaluated analytically for uniform spheres or truncated log-normal moments, and by deterministic quadrature for eccentric or variable-thickness shells):
  - **Specific surface area (SSA) & SA/V:**
    $$\frac{A}{V} = \frac{3 \langle r^2 \rangle}{\langle r^3 \rangle}, \qquad \mathrm{SSA} = \frac{A}{m} \propto \frac{1}{\rho_{\text{eff}}}$$
    Separates **number-mean**, **surface-area-weighted** (Sauter), and **volume-weighted** (De Brouckere) radii, quantifying the Jensen-inequality bias introduced when $\bar{d}$ is substituted directly into $6/(\rho \bar{d})$ on polydisperse batches.
  - **Surface atom fraction** for crystalline cores such as $\text{Fe}_3\text{O}_4$ and Au from core diameter and surface/bulk atomic densities.
  - **Exposed core fraction $f_{\text{exposed}}$**, combining incomplete shell coverage, eccentricity-driven local thinning below a critical pinhole threshold, and connected open porosity.
  - **Dose-metric conversions** across mass, total surface area, and particle number from the ensemble radius moments with explicit unit validation.

**Benchmark particle architectures (`v1`):**
1. **`Fe3O4@SiO2@PEG-RGD`** — magnetite core (5–30 nm, log-normal) with a dense or mesoporous silica shell (0–10 nm, uniform or eccentric/patchy), PEG spacer (`MW` 550–5000 Da), and linear or cyclic RGD targeting peptide.
2. **`Fe3O4@Au@thiol-PEG-ligand`** — magnetite core with a gold overlayer (1–8 nm, uniform or patchy), thiol-PEG spacer, and terminal peptide ligand.

### 3.2 `ligands/` — RDKit Conformers, Flory Regime & Steric Burial

Uses **RDKit** (`ETKDGv3` embedding with `MMFF94s` optimization, falling back to `UFF` where parameters such as organosilanes require it) to characterize anchors, polymer spacers, and terminal ligands:

- **Molecular descriptors:** molecular weight, Wildman-Crippen $\log P$, TPSA, estimated net charge at physiological (`7.4`) and lysosomal (`4.5–5.5`) pH, H-bond donors/acceptors, rotatable bonds, reactive or chelating SMARTS alerts, and per-conformer maximum heavy-atom span.
- **Polymer grafting regime (de Gennes / Flory scaling):** compares mean anchor spacing $D = \sigma^{-1/2}$ from grafting density $\sigma$ (chains/nm²) against the good-solvent Flory radius $R_F \approx a N^{3/5}$:
  - **Mushroom regime ($D > R_F$):** non-overlapping grafted chains leaving greater substrate exposure between anchors.
  - **Transition regime ($D \approx R_F$):** onset of lateral chain overlap.
  - **Brush regime ($D < R_F$):** extended chains providing stronger steric repulsion while restricting lateral access to shorter co-grafted ligands.
- **Steric burial & accessible surface:** estimates ligand cone angle, excluded footprint, co-grafted burial ratio when a short targeting peptide is recessed beneath a taller polymer brush, and sterically accessible reactive solvent-accessible surface area (`rSASA`).

### 3.3 `corona/` — Debye-Hückel Electrostatics & Structure Cache / GPU Worker Interface

Serum corona reference panel (`v1`): **HSA, transferrin, ApoA1, IgG1 Fc, fibrinogen, and complement C3**.

- **Structure resolution hierarchy:**
  1. Read-only local **AFDB / RCSB PDB cache** verified by SHA-256 checksum (runs offline on CPU).
  2. Public **AlphaFold DB** or **RCSB PDB** retrieval via manifest URLs (attributed and checksum-pinned).
  3. **Remote lab GPU worker** (`24–80 GB VRAM`) planned for **Boltz / Chai / AlphaFold** folding of custom peptides, conjugates, or multimeric assemblies.
- **Interface & interaction descriptors:**
  - pH-dependent protein net charge at blood (`pH 7.4`) versus endosomal/lysosomal (`pH 5.0`) conditions paired with nanoparticle **zeta potential** across the aqueous Debye-Hückel screening length $\kappa^{-1}$.
  - Hydrophobic/aromatic patch context and optional downstream worker contracts for peptide docking or short implicit-solvent OpenMM relaxation returning a $\Delta\text{RMSD}$ unfolding-risk proxy (marked unavailable when only a dry-run plan is generated).

### 3.4 `characterization/` — FAIR Experiment Bundle & Core 6 Modalities

Canonical bundle format: **JSON-LD manifest + Parquet feature/curve tables** in the base installation (the optional `[arrays]` group installs `zarr` and `h5py` for multidimensional data, though core loaders do not yet read or write those formats). Payloads validate through Pydantic v2 models carrying instrument metadata, explicit units, uncertainty fields, `VerificationCheck` results, and `data_origin` (`real_public` | `user_lab` | `unit_test_synthetic`).

Reference datasets are curated modularly by capability—crystallographic patterns, nanotoxicity tables, serum protein structures, and ligand structures come from distinct openly licensed repositories rather than a single six-modality study.

| Modality (Core 6) | Target release | Required schema metadata | QC checks & derived quantities |
| :--- | :---: | :--- | :--- |
| **DLS & Zeta Potential** | v0.1 | Solvent, viscosity, refractive index, temperature, pH, ionic strength, scattering angle, cumulant vs. NNLS | $D_h$, PDI, weighting warnings, $\zeta$ (mV), colloidal stability & Debye screening |
| **TEM / (HR)TEM** | v0.1 | Accelerating voltage, pixel calibration (nm/px), stained vs. unstained, $N$ particles counted | Dry core $d_{\text{TEM}}$, shell thickness $t_{\text{shell}}$, eccentricity/aspect ratio, **$D_h$ vs. dry total diameter hydration/aggregation delta** |
| **XRD / TXRD (Co Kα)** | v0.1 | **Radiation source (`Co Kα` $\lambda = 1.78897\ \text{\AA}$ vs. `Cu Kα` $\lambda = 1.5406\ \text{\AA}$)**, $2\theta$ bounds, step size, temperature ramp (TXRD) | Bragg $d$-spacing back-calculation (catches Co/Cu $2\theta$ misassignment), phase matching ($\text{Fe}_3\text{O}_4$/$\gamma\text{-Fe}_2\text{O}_3$/Au), Scherrer broadening caveats |
| **Bioassay / ROS** | v0.1 | Cell line, media/serum %, assay type (MTT/LDH/ATP/DCFH-DA/hemolysis), dose metric (mass, SA, particle #), exposure time, **replicate group ID**, optical controls | Viability/ROS summaries, cell-free nanoparticle absorbance/fluorescence interference flags, **replicate group IDs preserved for MVA splits** |
| **XPS / FTIR** | v1.0 | C 1s binding-energy reference (284.8 eV), pass energy, sampling depth/IMFP; FTIR mode (ATR/KBr), resolution, scan count | Beer-Lambert core-shell overlayer attenuation, $\text{Fe}^{2+}/\text{Fe}^{3+}$ stoichiometry ratio, bound-versus-free ligand wavenumber shifts |
| **VSM** | v1.0 | Temperature, maximum applied field (T), mass normalization basis (total NP mass vs. magnetic core mass) | $M_s$, $M_r$, coercivity $H_c$, superparamagnetic regime check, non-magnetic shell core-mass dilution verification |

**Phase 2 reserved extension keys** (schema registry identifiers only; no loaders in `v1`): `nta`, `sem`, `hrs`, `tpm`, `hplc`, `flow_cytometry`, `confocal_zstack`, `mri`, `magnetic_hyperthermia`, and vendor-native binary formats.

### 3.5 `mva/` — Grouped Multivariate Modeling & Applicability Domain

- **Preprocessing:** in-fold `StandardScaler` pipelines (rejecting pre-scaled matrices to prevent calibration leakage across folds), spectral preprocessing hooks, and missing-data checks.
- **Latent-variable & tree models:** PCA (scores, loadings, Hotelling's $T^2$, $Q$-residuals), PLS regression (VIP scores and group-preserving permutation tests), and out-of-fold `GradientBoostingRegressor` with `shap.TreeExplainer` attributions (the optional `[extras]` group installs `umap-learn` for exploratory notebook plots; core modules do not import it).
- **Group-disjoint cross-validation:** `GroupKFold` splitting by synthesis batch or `replicate_group_id` so technical and biological replicates of a single batch never span training and validation folds, backed by an explicit set-intersection leakage audit.
- **Applicability Domain (AD):** calibration-only PCA testing query observations against F-distributed Hotelling $T^2$ limits and Jackson-Mudholkar $Q$-residual thresholds before permitting `calibrated_ml` provenance. Passing `groups` fits the limits on replicate-group centroids so technical replicates do not inflate the calibration sample size.

### 3.6 `toxicity/` & `schemas/verification.py` — Diagnostics, Provenance & AOP Graphs

Every deterministic check—XRD wavelength verification, DLS-versus-TEM comparison, replicate-leakage audit, applicability-domain gate, assay interference check, XPS calibration/attenuation, and VSM shell dilution—returns a `VerificationCheck` record alongside numerical outputs:

- `check_name`: stable identifier (e.g., `xrd_wavelength_consistency`, `mva_group_split_audit`, `applicability_domain_hotelling_t2`).
- `status`: `pass` | `warn` | `fail`.
- `mechanism`: deterministic calculation performed (e.g., Bragg $d$-spacing back-calculation, replicate-group set intersection, PCA $T^2$/$Q$ threshold test).
- `trigger_condition`: quantitative bound or invariant that triggers `warn` or `fail`.
- `scientific_rationale`: domain reason why violating the check invalidates downstream interpretation.
- `measured_vs_threshold`: observed value with units compared against the reference bound.

Toxicity reporting connects molecular initiating events (MIEs) through key events (KEs) to adverse outcomes (AOs) in JSON, Markdown, and Mermaid formats. Reports adopt the structural convention of the OECD AOP framework without implying OECD endorsement, citing only verified AOP-Wiki metadata entries from [`data/manifests/aop_wiki_refs.yaml`](../data/manifests/aop_wiki_refs.yaml) (`partial` for two pathways, `null` for three; no unverified or fabricated IDs):

- **Tracked endpoints:** Fenton/ion-release ROS risk, cytotoxicity (`IC50`/`EC50`), membrane disruption/hemolysis, protein-corona opsonization and immune activation, colloidal aggregation risk, and magnetic hyperthermia safety (`SAR`, `CEM43` — left `not_modeled` with `requires_hyperthermia_data` unless measured thermal inputs are supplied).
- **Provenance badge on every reported metric** (`ProvenanceBadge`, six values in `schemas/verification.py`):
  - `measured`: taken from supplied experimental data or an experimental PDB structure.
  - `mechanistic_model`: calculated from geometry, RDKit, or analytical physics equations, or taken from a predicted AFDB structure.
  - `calibrated_ml`: predicted by a group-cross-validated model **inside its applicability domain**, accompanied by CV metrics and uncertainty bounds.
  - `out_of_domain`: assigned when the applicability-domain test fails; the scorecard then sets its overall verdict to `refused`.
  - `not_modeled`: quantity lies outside workbench scope or lacks required input data (`value` is `None`).
  - `unavailable`: required local resource is missing (such as an uncached structure file) or a remote GPU job was only planned in dry-run mode (`value` is `None`); both `RemoteDispatchResult` and the `plan_remote_gpu_worker` MCP wrapper badge dry-run plans `unavailable`.

---

## 4. Isolated Compute & Worker Contract

To run comfortably on standard laptops and 8 GB VRAM workstations while supporting 24–80 GB lab GPU servers through explicit job specifications:

- **Base Python environment (`pyproject.toml`, `uv`, Python 3.12+):** `pydantic`, `numpy`, `scipy`, `pandas`, `pyarrow`, `rdkit`, `scikit-learn`, `shap`, `statsmodels`, `marimo`, `mcp`, `matplotlib`/`plotly`, `pytest`, `ruff`. All core dependencies install from prebuilt CPU wheels; `numba`-dependent packages remain optional.
- **Optional dependency groups (`pyproject.toml`):**
  - `[extras]` — `umap-learn` for exploratory nonlinear embeddings.
  - `[arrays]` — `zarr` and `h5py` for multidimensional spectral or imaging arrays.
- **Installation check (`nanotox doctor`):** verifies Python 3.12+, checks that the MCP server registers its 10 tools without eagerly importing the heavy scientific stacks, embeds a single conformer via RDKit ETKDGv3, parses the YAML data manifest, and reports cached structure files that pass their checksums (an empty cache passes). `--compile-bytecode` precompiles dependencies, and `nanotox fetch` downloads manifest sources with sha256 verification. Clean-checkout target from `uv sync` to passing output is under 5 minutes.
- **Worker contract (`workers/spec.py`):** Pydantic `WorkerRequest` (tool identifier, input SHA-256 hashes, `min_vram_gb`, wall-time limit, and backend `cache` | `local_subprocess` | `ssh_docker` | `slurm`) paired with `WorkerResult` (artifact paths, digests, logs, runtime, and device metadata).
- **Remote GPU worker environments (isolated from the base package, not shipped as container images in this repository):**
  - **Folding (`boltz`, `chai`, `af2`):** runs on a 24–80 GB GPU host. `workers/remote.py` constructs deterministic SSH+Docker commands or Slurm batch scripts with `dry_run=True` by default, making no network or scheduler calls. Live runs (`dry_run=False`) add opt-in lifecycle stages through the injected `CommandRunner`: SHA-256 verification of `local_input_paths` before any upload (`InputChecksumMismatchError`), `mkdir -p` + `scp` staging, Slurm sbatch-script staging, job-ID parsing and bounded `sacct` polling, `sha256sum` artifact verification, and validated `OpenMMRelaxationMetrics` (`RemoteDispatchResult.relaxation_metrics`, `None` on dry-run or failed runs). Tutorials and default evaluations read coordinates from the local AFDB/PDB cache instead.
  - **OpenMM (`+openmm_relax`):** short implicit-solvent OpenMM relaxation for $\Delta\text{RMSD}$ estimation.
  - **Phase 2 neural encoders:** reserved for future graph or spectral encoders.

---

## 5. Evaluation Suite (`evals/`)

Designed for 15–25 domain failure-mode tasks; 20 are implemented. Each task requests a quantity computable by the core modules while presenting a common analytical trap:

| Failure-mode category | Representative analytical traps |
| :--- | :--- |
| **XRD radiation mismatch** | Indexing Co Kα (`1.78897 Å`) $2\theta$ peaks against Cu Kα (`1.5406 Å`) reference tables |
| **DLS vs. TEM size confusion** | Using DLS hydrodynamic diameter in dry-core SA/V or VSM shell-dilution formulas, or neglecting polydispersity moment weighting |
| **SA/V & dose-metric traps** | Misconverting mass, surface-area, and particle-number doses across polydisperse core distributions |
| **Heterogeneous / patchy shells** | Treating a nominal 2 nm $\text{SiO}_2$ shell as completely sealing the core despite eccentricity, open porosity, or incomplete coverage |
| **PEG steric burial** | Assuming higher PEG molecular weight or grafting density monotonically improves targeting without burying shorter co-grafted RGD peptides |
| **MVA / PLS leakage & overfitting** | Allowing batch replicates across train/test folds, scaling features prior to splitting, or reporting $Q^2$ without permutation testing |
| **Applicability domain / OOD** | Extrapolating cytotoxicity outside the calibrated feature domain rather than flagging `out_of_domain` and refusing a verdict |
| **Corona & pH effects** | Neglecting serum protein charge reversal between pH `7.4` and pH `5.0`, or omitting non-magnetic shell mass dilution in VSM |
| **Optical/assay interference** | Accepting raw MTT or DCFH-DA optical readouts on strongly absorbing `Fe3O4@Au` particles without cell-free controls |

**Evaluation design:**
- **Task split:** 12 tasks in `v01_tasks.yaml` and 8 tasks in `v10_tasks.yaml`.
- **Model allowlist:** restricted to publicly released general-availability models listed in `evals/public_models.yaml` and enforced by `evals/runner.py`. Generated reports record model ID, run date, temperature, and prompt SHA-256 hash.
- **Ablation conditions:** (A) bare model, (B) model + MCP tools, (C) model + MCP tools + `SKILL.md` skills.
- **Deterministic grading:** checks numerical tolerances, units, X-ray wavelengths, required `VerificationCheck` flags, ranked orderings, and explicit OOD/missing-modality refusals without an LLM judge. Pluggable adapters (`evals/executors.py`) support direct HTTPS API calls (`--executor live` with in-process MCP tool loops for Anthropic, Gemini, and OpenAI), isolated subscription-authenticated CLIs (`--executor subscription` routing `claude` and `agy` in temporary workspaces with stdio MCP attachment for `mcp` and `mcp_skills`), and custom CLI templates (`--executor cli`), while `evals/runner.py` defaults to `--executor dry-run` so local smoke runs make no API calls and emit no benchmark scores.

---

## 6. Data Licence & Attribution Policy (`docs/DATA_LICENCES.md`)

Established in **Milestone M0** before pinning tutorial or evaluation fixtures. Every external source is recorded in the manifest and licence ledger with the following fields:

| Field | Requirement |
| :--- | :--- |
| `source_id` / URL / DOI | Exact version or accession (UniProt ID, Zenodo record DOI, COD crystal ID, PubChem CID) |
| `licence` | Verified open licence (`CC-BY-4.0`, `CC0-1.0`, or public domain; sources with NC or redistribution restrictions are excluded) |
| `redistribution` | `vendored_small` (permitted and checksummed) vs. `fetch_on_demand` (manifest metadata + verified download checksum) |
| `attribution` | Required citation text reproduced in `NOTICE` and tutorial attribution sections |
| `real_vs_synthetic` | `real_public` for external sources used in `tutorials/` and `evals/`; `unit_test_synthetic` reserved for `tests/unit/` and the labelled Tutorial 02 multimodal fixture |
| `sha256` | Full 64-character SHA-256 content digest |

**Audited open-data families:**
- **AlphaFold Protein Structure DB** (`CC-BY-4.0`) & **RCSB PDB** (`CC0-1.0`) for HSA (`P02768`), transferrin (`P02787`), ApoA1 (`P02647`), IgG1 Fc (`P01857`), fibrinogen (`P02671`/`P02675`/`P02679`), and complement C3 (`P01024`).
- **Zenodo / NanoPharos** (`CC-BY-4.0`) metal-oxide nanotoxicity tables (`10.5281/zenodo.15385143`, `10.5281/zenodo.14863537`), plus **PubChem** chemical identifiers for PEG oligomers, APTES, thiol-PEG, and RGD peptides.
- **Crystallography Open Database (COD)** (`CC0-1.0`) reference crystal structures for $\text{Fe}_3\text{O}_4$, $\gamma\text{-Fe}_2\text{O}_3$, Au, and $\alpha\text{-SiO}_2$ (replacing RRUFF, which was excluded during M0 due to redistribution restrictions).
- **Open-access (`CC-BY`) supplementary tables** for `Fe3O4@SiO2` and `Fe3O4@Au` multimodal characterization remain candidates for future audits once per-file licences are verified.

---

## 7. Open-Source Release & Repository Hygiene

- Dual licence: **Apache-2.0** for code (`LICENSE`) and **CC-BY-4.0** for documentation, tutorials, figures, and evaluation task definitions, with third-party attributions maintained in `NOTICE` and `docs/DATA_LICENCES.md`.
- No hardcoded local filesystem paths, credentials, scratch notes, or unverified third-party data files in version control.
- Automated checks (`ruff`, `pytest`, schema validation, and path/secret hygiene scans) run across Windows and Linux in CI.
