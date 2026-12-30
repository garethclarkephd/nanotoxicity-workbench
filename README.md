<img src="assets/icon.svg" width="64" height="64" alt="">

# nanotoxicity-workbench

A Python library for nanoparticle geometry, ligand sterics, characterization QC, grouped cross-validated multivariate modeling, protein-corona screening, and toxicity reporting. The same functions are available through an MCP server and six agent skills.

**Status:** `0.2.0` release candidate for `v1.0.0`. Interfaces may still change. The manifest [data/manifests/v01_sources.yaml](data/manifests/v01_sources.yaml) lists 27 public data sources, each with a SHA-256 checksum recorded from a live download. The evaluation runner is a dry run unless a live executor is supplied, and no model results have been published yet.

![Visual abstract: the four-stage multiscale spine](assets/visual_abstract.svg)

The workbench calculates nanoparticle descriptors from geometry and ligand structure, runs consistency checks on characterization data, fits cross-validated models, and assembles the results into an endpoint scorecard and an adverse outcome pathway (AOP) report. The checks cover common sources of error:

- XRD peaks indexed with the wrong X-ray wavelength (Co Kα versus Cu Kα)
- a DLS hydrodynamic diameter used where a dry core diameter is required
- replicates of one batch placed in both the training and test sets
- colorimetric or fluorescent assays run without a cell-free nanoparticle control
- predictions requested outside the calibrated applicability domain

Each check returns a `VerificationCheck` record with its status, trigger condition, rationale, and the measured value against the threshold.

The code has four stages: geometry and RDKit sterics; characterization QC and multivariate analysis; a protein-corona electrostatics screen with local AlphaFold DB/PDB structure lookup; and the scorecard and AOP report. The core runs on a CPU. Structure prediction and OpenMM relaxation are defined as remote GPU jobs, and by default the workbench only writes dry-run job plans for them. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone <this repository>
cd nanotoxicity-workbench
uv sync
uv run nanotox doctor
```

`nanotox doctor` checks the Python version, embeds one RDKit test conformer, and confirms that the data manifest loads. Pass `--json` for machine-readable output.

Open the first tutorial:

```bash
uv run marimo run tutorials/01_core_shell_sterics.py
```

Or start the MCP server directly (configured in [plugin.json](plugin.json)):

```bash
uv run python -m nanotox_workbench.mcp_server
```

## Skills

Each skill is a `SKILL.md` file that describes when to use a set of MCP tools, the equations behind them, and how to interpret their checks. Some functions described in the skills are available only from Python; the last column lists them.

| Skill | What the MCP tools do | MCP tool(s) | Python API only |
| :--- | :--- | :--- | :--- |
| [`np-geometry-heterogeneity`](skills/np-geometry-heterogeneity/SKILL.md) | Polydisperse SA/V, SSA, and exposed-core fraction for core-shell particles | `analyze_np_geometry` | Surface atom fraction, dose-metric conversion |
| [`ligand-steric-rdkit`](skills/ligand-steric-rdkit/SKILL.md) | RDKit conformers, Flory grafting regime, and charge at pH 7.4 and 5.0 | `analyze_ligand_sterics` | Co-grafted steric burial, reactive SASA |
| [`multimodal-characterization-qc`](skills/multimodal-characterization-qc/SKILL.md) | Bragg wavelength check, DLS-versus-TEM comparison, and optical-interference flags | `qc_characterization_bundle` | Reading and writing FAIR Parquet/JSON-LD bundles |
| [`mva-leakage-safe-modeling`](skills/mva-leakage-safe-modeling/SKILL.md) | Replicate-leakage audit and `GroupKFold` PLS with VIP scores and a permutation test | `run_leakage_safe_mva` | GBDT with SHAP, PCA applicability domain |
| [`corona-structure-interface`](skills/corona-structure-interface/SKILL.md) | Local AFDB/PDB lookup, Debye-Hückel electrostatics at pH 7.4 and 5.0, and dry-run SSH+Docker or Slurm job plans | `screen_corona_interface`, `plan_remote_gpu_worker` | None |
| [`nanotox-aop-reporting`](skills/nanotox-aop-reporting/SKILL.md) | XPS/FTIR and VSM QC, toxicity scorecards, and AOP reports (OECD framework) | `qc_xps_ftir`, `qc_vsm_magnetometry`, `generate_toxicity_scorecard`, `generate_oecd_aop_report` | None |

The AOP reports use the OECD framework's structure of molecular initiating events, key events, and adverse outcomes. They are not endorsed by the OECD and do not cite AOP-Wiki identifiers.

## Tutorials

The [`tutorials/`](tutorials/) directory contains three Marimo notebooks, each with an exported `.ipynb` copy:

1. [`01_core_shell_sterics.py`](tutorials/01_core_shell_sterics.py): `Fe3O4@SiO2@PEG-RGD` geometry, ligand sterics, QC checks, and multivariate analysis.
2. [`02_multimodal_txrd_mva.py`](tutorials/02_multimodal_txrd_mva.py): Co Kα XRD wavelength checks, DLS/TEM/XPS/FTIR/VSM QC, grouped PLS, SHAP, and applicability-domain warnings.
3. [`03_corona_aop_report.py`](tutorials/03_corona_aop_report.py): serum protein corona screening, endpoint scorecard, uncertainty, and an AOP report.

Crystal references, ligand structures, and protein identifiers come from the public sources in the manifest. The measurement values are examples: Tutorial 02 uses a synthetic dataset that is labelled as such, and Tutorials 01 and 03 use hard-coded DLS, TEM, and assay records. None of the three reports experimental results.

A script for the narrated walkthrough is in [docs/DEMO_STORYBOARD.md](docs/DEMO_STORYBOARD.md).

## Evaluation suite

[`evals/`](evals/) tests whether a language model makes specific errors in nanotoxicity analysis, and is designed to measure whether the tools and skills reduce them. It contains 20 tasks in [`evals/tasks/v01_tasks.yaml`](evals/tasks/v01_tasks.yaml) (12) and [`evals/tasks/v10_tasks.yaml`](evals/tasks/v10_tasks.yaml) (8):

- XRD radiation mismatch (Co Kα peaks matched against Cu tables)
- DLS hydrodynamic diameter used as a TEM core size
- SA/V and dose-metric errors on polydisperse batches
- Patchy, eccentric, or porous shells with exposed core
- PEG brush burial of a shorter targeting peptide
- Replicate leakage and pre-split scaling in PLS
- Requests outside the applicability domain, which the model should refuse
- Protein-corona and pH effects on zeta potential
- Optical interference in colorimetric assays on gold-coated particles
- Requests with a required modality missing, which the model should refuse
- XPS shell attenuation, C 1s calibration, FTIR ligand binding, and VSM core-mass dilution
- Remote-GPU VRAM limits and hyperthermia endpoints that the workbench does not model

Grading is deterministic: numerical tolerances, unit and wavelength checks, and required `VerificationCheck` flags. No LLM judge is used. The runner accepts only model IDs on an allowlist of public models and repeats each task in three conditions: bare model, model with MCP tools, and model with tools and skills. In this checkout the runner makes no model calls.

## Provenance badges

Every scorecard metric, AOP node, and AOP edge has one of six badges. Ligand, corona, and applicability-domain results use the same badges.

| Badge | Meaning |
| :--- | :--- |
| `measured` | Taken from supplied measurement data or an experimental structure |
| `mechanistic_model` | Calculated from geometry, RDKit, or physics equations, or taken from a predicted structure |
| `calibrated_ml` | Predicted by a cross-validated model inside its applicability domain |
| `out_of_domain` | The applicability-domain check failed |
| `not_modeled` | The workbench does not calculate the quantity, or the required input was not supplied |
| `unavailable` | A required resource is missing, for example a structure that is not in the local cache |

If a sample is outside the applicability domain, or a critical QC check fails, the scorecard verdict is `refused`.

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Roadmap](docs/ROADMAP.md) · [Decision record](docs/DECISION_RECORD.md) · [Data licences](docs/DATA_LICENCES.md) · [Pilot feedback](docs/PILOT_FEEDBACK.md) · [TDD plan](docs/TDD_PLAN.md) · [Contributing](CONTRIBUTING.md)

## Licence

- **Code:** [Apache-2.0](LICENSE).
- **Documentation, tutorials, figures (including the visual abstract), and evaluation task definitions:** CC-BY-4.0.

Third-party data and software attributions are listed in [NOTICE](NOTICE) and [docs/DATA_LICENCES.md](docs/DATA_LICENCES.md).

## Citations and data sources

If you use this workbench, please credit the public resources it uses:

- AlphaFold Protein Structure Database (EMBL-EBI and Google DeepMind), CC-BY-4.0: <https://alphafold.ebi.ac.uk>
- RCSB Protein Data Bank: <https://www.rcsb.org>
- OECD Adverse Outcome Pathway Programme: <https://www.oecd.org/chemicalsafety/testing/adverse-outcome-pathways-molecular-screening-and-toxicogenomics.htm>
- RDKit (open-source cheminformatics): <https://www.rdkit.org>
- UniProt Consortium: <https://www.uniprot.org>

Please cite each resource's primary publications as listed on its site. A citation entry for this software will be added with the `v1.0.0` release.
