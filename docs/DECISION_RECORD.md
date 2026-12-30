# Decision Record: Nanotoxicity Workbench

**Status:** Pre-scaffold architectural log (`2026-12-29`), kept as a historical record. Current release is `v1.0.0`  
**Date:** 2026-12-29  
**Licence:** Dual — **Apache-2.0** (code) and **CC-BY-4.0** (docs, tutorials, figures, and eval task definitions)

> *Implementation note (`v1.0.0`):* This document preserves the architectural decisions recorded before implementation started, with four adjustments made as the codebase settled: `ProvenanceBadge` defines six values rather than five (`measured`, `mechanistic_model`, `calibrated_ml`, `out_of_domain`, `not_modeled`, and `unavailable`); the stdio server uses `MCPServer` from `mcp.server.mcpserver` in `src/nanotox_workbench/mcp_server.py`; Tutorial 02 uses an explicitly labelled synthetic multimodal table (`unit_test_synthetic`) because no single openly licensed dataset covering all six characterization modalities has been verified yet; and the 3–5 scientist pilot sessions (`docs/PILOT_FEEDBACK.md`) are scheduled post-`v1.0.0` under Phase 2.

---

## 1. Purpose & Core Scientific Problem

Evaluate biological responses to layered, coated, and bio-functionalized nanomaterials while accounting for nanoscale effects that bulk-composition heuristics miss:

- **Polydisperse surface-area-to-volume (SA/V) scaling:** elevated fraction of surface atoms and reactive sites per unit mass, biased whenever arithmetic mean diameters replace moment-weighted ratios.
- **Shell morphology and defects:** incomplete coverage, eccentricity, and open porosity leaving reactive core surface exposed beneath a nominally thick shell.
- **Core dissolution and redox coupling:** exposed core fraction governing ion release, Fenton-like ROS generation, XPS overlayer attenuation, and VSM magnetic dilution.
- **Polymer grafting regime and steric burial:** mushroom-to-brush transitions, ligand cone angle, and accessible reactive solvent-accessible surface area (`rSASA`) determining whether co-grafted targeting peptides remain exposed or recessed beneath a polymer spacer.
- **Cross-modality characterization discrepancies:** divergent physical readouts across instruments (DLS hydrodynamic diameter vs. dry TEM core size, Co Kα vs. Cu Kα XRD $2\theta$ positions, surface-sensitive XPS vs. bulk stoichiometry) unless reconciled explicitly.

---

## 2. Settled Design Tree Decisions

| Branch | Decision | Rationale |
| :--- | :--- | :--- |
| **Core modeling stack** | AFDB/PDB/Boltz/Chai + RDKit + electrostatics/docking hooks + interpretable chemometrics/ML (PLS, GBDT/RF, SHAP, applicability domain) + notebook/HTML figures (Blender/Mol* bridge deferred to Phase 2) | Covers structural biology, ligand chemistry, nanoscale geometry, and grouped chemometrics without coupling the `v1` core to long explicit-solvent MD runs or uncalibrated graph neural networks. |
| **Deliverable form factor** | Standalone plugin repository: `skills/` (`SKILL.md` modules), an `MCPServer` entrypoint, `src/nanotox_workbench/` (tested Python library), `evals/`, and `tutorials/` (Marimo `.py` primary + `.ipynb` exports) | Keeps CLI tools, interactive notebooks, and MCP-connected agents backed by one Python implementation while deferring a separate web frontend to Phase 2. |
| **Release staging (`v0.1` → `v1.0`)** | Ship a narrow `v0.1` end-to-end spine first (`Fe3O4@SiO2@PEG-RGD`, 4 skills, DLS/TEM/XRD/bioassay QC, grouped MVA, local AFDB/PDB cache + worker spec, `nanotox doctor`, 10–12 eval tasks, Tutorial 01), then expand to `v1.0` (`Fe3O4@Au`, XPS/FTIR, VSM, remaining 2 skills, AOP graph, 15–25 eval tasks, Tutorials 02–03, narrated walkthrough). | Establishes an end-to-end tested baseline and fast clean-machine setup in `v0.1.0` before adding the remaining modalities and pathways. |
| **Target benchmark fixtures** | **v0.1:** `Fe3O4@SiO2@PEG-RGD` (oxide shell) + HSA, transferrin, complement C3. **v1.0:** adds `Fe3O4@Au@thiol-PEG-ligand` (noble-metal shell) and expands the serum corona panel to six proteins (**HSA, transferrin, ApoA1, IgG1 Fc, fibrinogen, complement C3**). | Contrasts oxide and high-density noble-metal shells across surface chemistry, optical assay interference, XPS attenuation, VSM mass dilution, and protein adsorption. |
| **Multiscale physics fidelity (`v1`)** | Four coupled levels: (1) parametric core-shell geometry (`SA/V`, thickness variability, eccentricity, porosity, patchiness, exposed-core fraction), (2) RDKit conformers (Flory mushroom/brush regime, cone angle, steric burial, `rSASA`), (3) Debye-Hückel pH/zeta electrostatics, and (4) AFDB/PDB cache lookup + remote GPU worker specs for folding and optional implicit-solvent OpenMM relaxation | Fast enough for batch screening and cross-validation on CPU while providing typed job contracts for explicit 3D folding and relaxation on GPU hardware. |
| **Characterization scope (`v1` vs. Phase 2)** | Implement **6 core modalities in `v1`** with Pydantic v2 + Parquet/JSON-LD schemas and deterministic QC: **DLS/ZP, TEM, XRD/TXRD (Co Kα), XPS/FTIR, VSM, and bioassay/ROS**. Reserve schema registry keys for **10 additional modalities** in Phase 2 (NTA, SEM, HRS, TPM, HPLC, Flow Cytometry, confocal Z-stack, MRI, magnetic hyperthermia, and vendor binary parsers). | Six modalities with validated schemas and physics-based QC checks provide a stronger foundation than sixteen unimplemented stubs. |
| **Data provenance & modular sourcing** | Use **licence-verified public datasets** sourced **modularly per capability** (COD crystal references, Zenodo/NanoPharos nanotoxicity tables, AFDB/PDB structures, PubChem/RDKit SMILES) rather than waiting on a single six-modality paper. Restrict synthetic generators (`unit_test_synthetic`) to unit tests (plus the explicitly labelled Tutorial 02 multimodal table). | Grounds references in auditable open data without blocking development on a nonexistent single-paper multimodal benchmark. |
| **Biological endpoints & reporting** | Six-endpoint toxicity scorecard + **Adverse Outcome Pathway (AOP)** graph following the OECD framework (Fenton/ROS, cytotoxicity `IC50`/`EC50`, membrane disruption/hemolysis, corona immune activation, colloidal aggregation, and `SAR`/`CEM43` hyperthermia slot). Every value carries one of six `ProvenanceBadge` tags (`measured`, `mechanistic_model`, `calibrated_ml`, `out_of_domain`, `not_modeled`, `unavailable`). | Separates direct measurements, analytical estimates, in-domain statistical predictions, out-of-domain refusals, and unmodeled endpoints explicitly. |
| **MVA & predictive modeling** | Per-modality QC → PCA / PLS (VIP + group-preserving permutation tests) / optional UMAP → out-of-fold GBDT with SHAP attributions, `GroupKFold` batch-disjoint splitting, and PCA Hotelling $T^2$ + $Q$-residual applicability-domain gating. | Follows standard chemometrics practice and surfaces common modeling errors—batch-replicate leakage, pre-split scaling, and out-of-domain extrapolation. |
| **Compute & hardware topology** | Run the core library, cache lookups, chemometrics, and CI locally on CPU (compatible with 8 GB VRAM workstations), while targeting a **24–80 GB VRAM lab GPU host** via SSH+Docker or Slurm worker contracts (dry-run by default) for Boltz/Chai/AF2 and OpenMM jobs. | Keeps local onboarding and automated testing lightweight without dropping support for remote GPU structure workflows. |
| **Python runtime & packaging** | **`uv`-managed Python 3.12** base dependencies (`pydantic`, `numpy`, `scipy`, `pandas`, `pyarrow`, `rdkit`, `scikit-learn`, `shap`, `statsmodels`, `marimo`, `mcp`, `matplotlib`/`plotly`) + optional extras (`umap-learn`, `zarr`/`h5py`) + isolated sidecar workers + `nanotox doctor` smoke check. | Python 3.12 offers reliable binary wheels across RDKit and the scientific stack; isolating `numba`-dependent `umap-learn` and array stores keeps clean installation under 5 minutes on Windows and Linux. |
| **Skill decomposition (`v1`)** | Six focused `SKILL.md` modules: `np-geometry-heterogeneity`, `ligand-steric-rdkit`, `corona-structure-interface`, `multimodal-characterization-qc`, `mva-leakage-safe-modeling`, and `nanotox-aop-reporting`. | Aligns each skill with a distinct stage of the analysis pipeline and its associated `VerificationCheck` diagnostics. |
| **Notebook format** | **Marimo `.py`** notebooks as primary sources (plain-Python git diffs, reactive execution graph, standalone HTML export) paired with exported **`.ipynb`** files for Jupyter users. | Preserves readable version-control diffs while remaining accessible to researchers working in standard Jupyter environments. |
| **Domain evaluation suite** | **v0.1:** 10–12 failure-mode tasks → **v1.0:** 15–25 tasks (20 implemented) graded deterministically across **allowlisted public GA models** under **3 ablations**: (A) bare model, (B) model + MCP tools, and (C) model + MCP tools + `SKILL.md` skills. | Quantifies whether deterministic tools and structured skill instructions reduce domain-specific calculation and interpretation errors reproducibly. |
| **Open-source licensing** | **Apache-2.0** for code + **CC-BY-4.0** for documentation, tutorials, figures, and evaluation task definitions. | Provides an OSI-approved patent-granting licence for software alongside the standard open-science attribution licence for scientific text, figures, and benchmarks. |
| **Diagnostic transparency & pilot review** | Every guardrail emits a `VerificationCheck` payload (`check_name`, `status`, `mechanism`, `trigger_condition`, `scientific_rationale`, `measured_vs_threshold`). Release preparation includes `nanotox doctor`, `CONTRIBUTING.md`, tagged releases (`v0.1.0`, `v1.0.0`), a 3–4 min narrated walkthrough, and a **3–5 scientist pilot protocol**. | Makes automated rejections inspectable by domain scientists and grounds pre-`v1.0.0` polish in observed researcher sessions. |

---

## 3. Quality & Scientific Rigor Audit

| Criterion | Design mechanism | Remaining risk & mitigation |
| :--- | :--- | :--- |
| **Auditable scientific references** | Checksum-pinned COD crystal entries, AFDB/PDB protein structures, PubChem/RDKit ligand SMILES, and Zenodo/NanoPharos nanotoxicity tables recorded in `data/manifests/v01_sources.yaml`. | **Risk:** Restrictive dataset terms or missing multimodal raw curves. **Mitigation:** Complete the M0 licence audit upfront and label any teaching-only synthetic fixture (`Tutorial 02`) explicitly. |
| **Domain specificity** | Focuses on **magnetic core-shell nanocomposites**, **Co Kα XRD**, **VSM shell-mass dilution**, **XPS Beer-Lambert attenuation**, **batch-grouped chemometrics**, and **Flory brush steric burial**. | **Risk:** Devolving into a thin wrapper around protein folding tools. **Mitigation:** Keep structure lookup and folding downstream of geometry, RDKit sterics, and characterization physics. |
| **Agent-consumable structure** | Packaged via `plugin.json` with six `SKILL.md` specifications, ten typed `MCPServer` tools, and a shared Python library. | **Risk:** Skills drifting from actual code behavior. **Mitigation:** Bind each skill to exact MCP tool signatures, thresholds, and `VerificationCheck` identifiers covered by tests. |
| **Failure-mode evaluation** | 20 domain tasks targeting realistic analytical mistakes, evaluated across allowlisted public models and three tool/skill ablations (`bare`, `+MCP`, `+MCP+skills`). | **Risk:** Tasks proving trivially solvable by a bare model. **Mitigation:** Harden task prompts and prune or tighten items with >90% bare-model pass rates during live calibration. |
| **Researcher onboarding & usability** | Three Marimo tutorials (with `.ipynb` and HTML exports), architectural documentation, and a 3–5 scientist pilot protocol logging setup times and calibration feedback. | **Risk:** Scope creep delaying a usable `v1.0.0` release. **Mitigation:** Keep Phase 2 UI, full MD, and extra characterization loaders deferred until M0–M3 ship. |
| **Repository & licence hygiene** | Dual licence (Apache-2.0 / CC-BY-4.0), `NOTICE` and `docs/DATA_LICENCES.md` ledgers, and CI checks for formatting, schema validity, secrets, and local paths. | **Risk:** Accidental commit of unverified data files or workstation paths. **Mitigation:** Enforce checksummed manifests and automated repository hygiene checks in CI. |

---

## 4. Explicitly Deferred to Phase 2 (Out of Scope for `v1`)

The following capabilities are reserved for Phase 2 via extension interfaces documented in `docs/ARCHITECTURE.md`:

- **Ten additional characterization modalities:** NTA, SEM, HRS, TPM, HPLC, Flow Cytometry, confocal Z-stack imaging, MRI relaxometry, experimental magnetic hyperthermia curves, and vendor-native binary parsers (Malvern, XRDML, VAMAS/CasaXPS, FCS, OME-TIFF).
- **Standalone React/Next.js web application** (`v1` relies on Marimo interactive notebooks, HTML exports, Jupyter `.ipynb` exports, and MCP clients).
- **All-atom explicit-solvent OpenMM molecular dynamics** (`v1` specifies remote worker contracts and an optional short implicit-solvent relaxation $\Delta\text{RMSD}$ hook).
- **End-to-end GNN or multimodal deep encoders** (`v1` uses PCA, grouped PLS, out-of-fold GBDT + SHAP, and optional UMAP).
- **Automated Blender MCP rendering pipeline** (`v1` uses Matplotlib/Plotly and notebook tables; cutaway 3D rendering bridges follow in Phase 2).

---

## 5. Initial M0 Audit Questions (Historical Pre-Scaffold Checklist)

1. Verify exact licence terms and vendored versus fetch-on-demand policies for candidate public sources (NanoPharos, eNanoMapper, magnetic core-shell supplementary tables, COD/RRUFF diffraction entries, and AFDB/PDB accessions).
2. Confirm cross-machine `uv sync` reproducibility across primary and secondary workstations.
3. Confirm target remote lab GPU scheduler conventions (SSH+Docker vs. Slurm) for the `folding` and `openmm` worker adapters.
