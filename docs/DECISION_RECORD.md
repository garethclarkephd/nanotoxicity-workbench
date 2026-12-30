# Decision Record: Nanotoxicity Workbench

**Status:** Pre-scaffold decision log (`2026-12-29`); current checkout is `0.2.0` RC  
**Date:** 2026-12-29  
**Licence:** Dual — **Apache-2.0** (code) and **CC-BY-4.0** (docs, tutorials, figures, and eval task definitions)

> *Note:* This document records the design decisions made before scaffolding began. Three things changed during implementation. `ProvenanceBadge` has six values, not five: `measured`, `mechanistic_model`, `calibrated_ml`, `out_of_domain`, `not_modeled`, and `unavailable`. The MCP server is `MCPServer` from `mcp.server.mcpserver`, in `src/nanotox_workbench/mcp_server.py`. And Tutorial 02 uses a labelled synthetic measurement table, because no openly licensed dataset covering all six modalities has been found; the rule against synthetic data in tutorials holds everywhere else.

---

## 1. Purpose & Core Scientific Problem

Build a multiscale **nanotoxicity workbench** for evaluating biological responses to layered, coated, and bio-functionalized nanomaterials, covering the nanoscale effects that bulk-chemistry reasoning misses:

- **Surface-area-to-volume (SA/V) scaling and polydispersity:** more reactive surface atoms or sites exposed per mole.
- **Size and morphology:** uniform versus patchy, eccentric, or porous shells.
- **Shell thickness and exposed-core fraction:** controls dissolution, ion release, Fenton/ROS reactivity, and optical or magnetic coupling.
- **Steric hindrance and grafting regime:** mushroom versus brush conformation, ligand cone angle, and solvent-accessible reactive surface area (rSASA) govern whether targeting moieties stay accessible or get buried.
- **Multimodal characterization mismatches:** bulk, colloidal, and structural readouts (DLS hydrodynamic diameter vs. TEM core diameter, Co Kα vs. Cu Kα XRD $2\theta$, surface XPS vs. bulk composition) diverge unless checked together.

---

## 2. Settled Design Tree Decisions

| Branch | Decision | Rationale |
| :--- | :--- | :--- |
| **Core modeling stack** | AlphaFold/AFDB/Boltz/Chai + RDKit + docking/physics scoring + interpretable MVA/ML (GBDT/RF + SHAP + applicability domain) + visual/3D outputs (HTML/notebooks now; Blender/Mol* bridge in Phase 2) | Covers structural biology, small-molecule/ligand chemistry, nanoscale geometry, chemometrics, and interpretability without over-committing v1 to expensive all-atom MD or uncalibrated GNNs. |
| **Deliverable form factor** | Standalone **Antigravity-native plugin repo**: `skills/` (`SKILL.md` conventions), an MCP server, `src/nanotox_workbench/` (pure tested Python engine), `evals/`, `tutorials/` (Marimo `.py` primary + `.ipynb` exports) | Matches the target plugin/skills/agents ecosystem directly; notebooks and CLI workflows call the same canonical engine and MCP contract. Defers a custom React web UI to Phase 2. |
| **Release staging (v0.1 → v1.0)** | **v0.1 Thin Vertical Spine first**, then expand to **v1.0 Full 6-Skill Workbench**. v0.1 ships `Fe3O4@SiO2@PEG-RGD`, 4 core skills, modular real-data fixtures (DLS/ZP, TEM, Co Kα/Cu Kα XRD, open bioassay/MVA), AFDB cache + worker spec, `nanotox doctor`, 10–12 calibrated hard evals, and Tutorial 01. v1.0 adds `Fe3O4@Au`, XPS/FTIR, VSM, remaining 2 skills, OECD AOP graph, full 15–25 evals, Tutorials 02–03, and a 3–4 min narrated walkthrough demo. | Keeps the first tagged release (`v0.1.0`) lean, deeply tested, and fast to onboard before layering the broader v1.0 feature set. |
| **Target benchmark fixtures** | **v0.1:** `Fe3O4@SiO2@PEG-RGD` (oxide shell) + core serum proteins (HSA, transferrin, C3). **v1.0:** Dual magnetic core-shell fixtures adding `Fe3O4@Au@thiol-PEG-ligand` (noble-metal shell) and the full 6-protein corona panel (**HSA, transferrin, ApoA1, IgG, fibrinogen, complement C3**). | Exercises oxide vs. noble-metal surface reactivity, magnetic properties, XPS/TXRD, steric hindrance, and corona binding progressively without stalling v0.1. |
| **Multiscale physics fidelity (v1)** | Coupled multiscale: (1) fast parametric core-shell/polydispersity/heterogeneity geometry engine (`SA/V`, thickness, eccentricity, patchiness, exposed-core fraction), (2) RDKit ligand conformers (Flory mushroom/brush PEG regime, cone angle, steric burial, reactive SASA), (3) ZP-aware electrostatics, (4) AFDB/Boltz/Chai corona structure interface + docking + optional OpenMM relaxation delta-RMSD worker contract | Scales to high-throughput screening/MVA while grounding representative candidates in explicit 3D structure. |
| **Characterization scope (v1 vs. Phase 2)** | **Core 6 modalities in v1** with deep FAIR Pydantic + Parquet/HDF5/Zarr/JSON-LD schemas & real-data loaders: **DLS/ZP, TEM, XRD/TXRD (Co Kα), XPS/FTIR, VSM, bioassay/ROS**. Extension slots reserved for the remaining **10 modalities** in Phase 2: NTA, SEM, HRS, TPM, HPLC, Flow Cytometry, Z-stack confocal, MRI, magnetic hyperthermia, plus vendor-native raw parsers. | Six modalities with real data, loaders, and QC are worth more than 16 stubs, and the FAIR bundle can take the rest later. |
| **Data integrity & modular sourcing** | **Licence-verified public datasets only** in tutorials, evaluations, and reported results (zero invented/synthetic data in scientific results or evals), sourced **modularly per capability** (e.g., COD/RRUFF XRD patterns, NanoPharos/eNanoMapper/CC-BY nanotox tables, AFDB/PDB structures, RDKit-verified SMILES) rather than requiring one monolithic multi-instrument paper. Synthetic generators exist **strictly for unit/schema tests**. | Ensures every tutorial and benchmark rests on real, auditable open data while preventing M0 from stalling on a single hard-to-find 6-modality publication. |
| **Biological endpoints & regulatory layer** | Core endpoint panel + **OECD Adverse Outcome Pathway (AOP)** graph: Fenton/ion-release ROS, cytotoxicity (`IC50`/`EC50`), membrane disruption/hemolysis, protein-corona unfolding & complement/immune risk, colloidal stability/aggregation, and hyperthermia safety (`SAR`/`CEM43` schema slot). Every output carries a provenance badge (implemented as `measured`, `mechanistic_model`, `calibrated_ml`, `out_of_domain`, `not_modeled`, `unavailable`). | Balances mechanistic insight, screening scorecards, and regulatory framing while preventing false precision. |
| **MVA & predictive modeling** | Interpretable multi-block MVA & hybrid ML: per-modality QC/feature extraction → PCA / PLS / OPLS-DA / UMAP → multi-block fusion (in-silico descriptors + characterization vectors) → uncertainty-aware GBDT/RF with SHAP attribution, group/batch-safe CV, and applicability-domain checks. | Aligns with chemometrics best practice and exposes realistic failure modes (replicate leakage, overfitting, OOD extrapolation) for the evaluation suite. |
| **Compute & hardware topology** | Target a **dedicated lab GPU server (24–80 GB VRAM)** for full AlphaFold/Boltz/Chai/OpenMM runs via pluggable remote worker contracts. Use **CPU/AFDB-cache/tiny fixtures** on an 8 GB VRAM local workstation during development, plus a secondary dev/eval laptop for cross-machine verification. | Respects the 8 GB VRAM ceiling on local workstations while keeping real lab-GPU execution first-class. |
| **Python runtime & lean packaging** | **`uv`-managed Python 3.12** lean core (`pydantic`, `numpy`, `scipy`, `pandas`, `pyarrow`, `rdkit`, `scikit-learn`, `shap`, `statsmodels`, `marimo`, `mcp`, `matplotlib`/`plotly`) + optional extras (`umap-learn`, `zarr`/`h5py`) + isolated sidecar workers (`folding`, `openmm`, `ml-gpu`) + `nanotox doctor` clean-machine verifier. | Python 3.12 provides reliable prebuilt wheels across RDKit and scientific Python; moving `numba`-dependent `umap-learn` and array backends (`zarr`/`h5py`) to optional extras keeps `< 5 min` onboarding reliable on Windows and Linux. |
| **Skill decomposition (v1)** | 6 composable `SKILL.md` skills: `np-geometry-heterogeneity`, `ligand-steric-rdkit`, `corona-structure-interface`, `multimodal-characterization-qc`, `mva-leakage-safe-modeling`, `nanotox-aop-reporting` | Clean one-to-one mapping to scientific workflow stages and failure modes; easy for agents to compose and for scientists to audit. |
| **Notebook format** | **Marimo `.py`** primary (clean git diffs, reactive DAG, standalone interactive HTML export) + **rendered `.ipynb`** exports for Jupyter users. | Combines software engineering cleanliness with scientist-friendly accessibility. |
| **Hard science evaluation suite** | **v0.1:** 10–12 calibrated failure-mode tasks → **v1.0:** 15–25 tasks with deterministic numerical/scientific assertions, scored across **2–3 publicly released models** (enforced via explicit GA model-ID allowlist) in **3 ablations**: (A) bare LLM, (B) LLM + MCP tools, (C) LLM + MCP tools + `SKILL.md` skills. | Tests whether tools and skills measurably prevent plausible scientific mistakes while keeping published benchmark reports reproducible and tied to released model versions. |
| **Open-source licence** | **Apache-2.0** (code) + **CC-BY-4.0** (documentation, tutorials, figures, and evaluation task definitions) | Matches upstream science-skills conventions with an explicit patent grant for code, while CC-BY-4.0 is the open-science standard for notebooks, figures, and benchmark datasets/tasks and pairs cleanly with AFDB/NanoPharos/Zenodo attributions. |
| **Self-auditing verification & onboarding** | Every deterministic guardrail returns structured `VerificationCheck` metadata (`check_name`, `status`, `mechanism`, `trigger_condition`, `scientific_rationale`, `measured_vs_threshold`). Release hygiene includes `nanotox doctor`, `CONTRIBUTING.md`, tagged releases (`v0.1.0`, `v1.0.0`), a 3–4 min narrated walkthrough demo, and a **3–5 scientist pilot checklist** tracking onboarding/usage metrics. | Makes every automated check inspectable by researchers and agents alike, and ensures real-world usability is measured rather than assumed. |

---

## 3. Quality & Scientific Rigor Audit

| Standard | How this design satisfies it | Remaining risk / mitigation |
| :--- | :--- | :--- |
| **Real scientific data** | No invented data in tutorials or evals; real core-shell NP literature datasets, AFDB/PDB corona structures, RDKit conformers, and real open XRD/FTIR/DLS/XPS/bioassay sources. | **Risk:** Dataset licence restrictions or missing raw curves across modalities. **Mitigation:** Complete the data & licence audit (Milestone M0) before locking tutorial tasks. |
| **Domain depth (not a thin model wrapper)** | Centers on **magnetic + harmonic core-shell nanocomposites**, **Co Kα TXRD**, **VSM**, **multimodal chemometrics/MVA**, and nanoscale steric/SA-V confounding. | **Risk:** Reading like a generic structure-prediction wrapper. **Mitigation:** Keep AlphaFold/Boltz as one downstream module fed by geometry, RDKit, and characterization physics. |
| **Composable agent-native format** | Packaged as an Antigravity plugin with 6 `SKILL.md` skills, typed MCP tools, and a tested Python core. | **Risk:** Skills becoming vague prose. **Mitigation:** Every skill binds to tested deterministic tool calls and failure-mode checks verified by `evals/`. |
| **Hard science evaluations** | 15–25 adversarial/failure-mode tasks where frontier LLMs plausibly err, run across 2–3 models × 3 ablations (`bare` vs. `+MCP` vs. `+MCP+skills`). | **Risk:** Tasks being too easy (high pass rate on bare LLM). **Mitigation:** Calibrate tasks empirically and drop or harden trivial items. |
| **Teaching material + researcher validation** | 3 Marimo tutorials (+ `.ipynb` + interactive HTML exports), architecture visuals, and a structured 3–5 scientist pilot checklist recording friction and fixes. | **Risk:** Over-scoping before reaching a usable release. **Mitigation:** Ship M0–M3 as a complete working vertical slice before Phase 2 UI/MD/remaining-modality work. |
| **Clean-room open-source hygiene** | Dual licence (Apache-2.0 code + CC-BY-4.0 docs/tutorials/figures/eval tasks), explicit third-party attribution manifest, and CI checks for secrets, local paths, and schema validity. | **Risk:** Committing unverified datasets or machine-specific paths. **Mitigation:** Enforce checksummed manifests and pre-release repository scans. |

---

## 4. Explicitly Deferred to Phase 2 (Out of Scope for v1)

To protect shipping velocity and scientific depth, the following are **intentionally out of scope for v1** (with clean interfaces reserved in `docs/ARCHITECTURE.md`):

- Remaining **10 characterization modalities**: NTA, SEM, HRS, TPM, HPLC, Flow Cytometry, Z-stack confocal, MRI, magnetic hyperthermia experimental curves, and vendor-native binary parsers (Malvern, XRDML, VAMAS/CasaXPS, FCS, OME-TIFF).
- Custom **React/Next.js web explorer** (v1 uses Marimo interactive HTML exports, notebook widgets, and MCP clients).
- Full **all-atom explicit-solvent OpenMM MD** loops per candidate (v1 defines the worker contract + optional short implicit-solvent relaxation delta-RMSD hook).
- End-to-end **GNN / multimodal deep encoders** (v1 uses interpretable PCA/PLS/OPLS-DA/UMAP + GBDT/RF + SHAP).
- Automated **Blender MCP publication rendering pipeline** (v1 uses Matplotlib/Plotly/interactive 3Dmol/HTML visuals; Blender script bridge arrives in Phase 2).

---

## 5. Open Questions to Resolve During Milestone M0

1. Confirm exact licence terms and redistribution vs. fetch-on-demand policy for each public dataset candidate (NanoPharos, eNanoMapper, supplementary CSVs from magnetic core-shell nanotoxicity papers, RRUFF/COD XRD references, AFDB/PDB IDs).
2. Confirm secondary dev/eval machine environment specs and verify `uv sync` reproducibility across machines.
3. Confirm final remote lab GPU server specs (scheduler: SSH/Docker vs. Slurm) when wiring the production `folding`/`openmm` worker adapter.
