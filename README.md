<img src="assets/icon.svg" width="64" height="64" alt="">

# nanotoxicity-workbench

A provenance-aware toolkit for nanoparticle geometry, ligand sterics, characterization QC, leakage-safe multivariate modeling, protein-corona screening, and toxicity reporting. Available as a Python library, a FastMCP server, and six agent skills.

**Status:** `0.2.0` release candidate on the path to `v1.0.0`. Interfaces may still change; all 27 public data sources carry live-verified SHA-256 checksums in [data/manifests/v01_sources.yaml](data/manifests/v01_sources.yaml), while the evaluation runner defaults to dry-run mode unless a live executor is supplied.

![Visual abstract: the four-stage multiscale spine](assets/visual_abstract.svg)

Nanotoxicity analyses rarely fail with a traceback—they fail quietly. A cobalt XRD pattern gets matched to a copper table, a hydrodynamic DLS diameter gets plugged into a dry-core surface-area formula, or technical replicates leak across a train/test split. This workbench puts those checks directly into tested Python code and attaches a provenance badge to every reported number.

Every interface (agent skills, MCP server, CLI, notebooks, and evaluations) shares one CPU-friendly core organized into four stages: geometry and RDKit sterics, multimodal QC with leakage-safe multivariate analysis, an AlphaFold DB corona interface, and a provenance-badged verdict. Heavy GPU workloads stay behind isolated worker contracts so the core installs quickly without a GPU. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone <this repository>
cd nanotoxicity-workbench
uv sync
uv run nanotox doctor
```

`nanotox doctor` checks your Python version, runs an RDKit conformer smoke test, and verifies the data manifest. Pass `--json` for machine-readable output.

Open the first tutorial:

```bash
uv run marimo run tutorials/01_core_shell_sterics.py
```

Or start the MCP server directly (configured in [plugin.json](plugin.json)):

```bash
uv run python -m nanotox_workbench.mcp_server
```

## Skills

Six composable skills, each backed by tested MCP tools:

| Skill | What it does | Tool(s) |
| :--- | :--- | :--- |
| [`np-geometry-heterogeneity`](skills/np-geometry-heterogeneity/SKILL.md) | Polydisperse core-shell SA/V, SSA, surface atom fraction, exposed-core fraction, and dose-metric conversions | `analyze_np_geometry` |
| [`ligand-steric-rdkit`](skills/ligand-steric-rdkit/SKILL.md) | RDKit conformers, Flory grafting regime, co-grafted steric burial, reactive SASA, and pH 7.4/5.0 charge | `analyze_ligand_sterics` |
| [`multimodal-characterization-qc`](skills/multimodal-characterization-qc/SKILL.md) | FAIR bundle validation (DLS/zeta, TEM, XRD, bioassay), Bragg wavelength checks, DLS-vs-TEM deltas, and optical-interference flags | `qc_characterization_bundle` |
| [`mva-leakage-safe-modeling`](skills/mva-leakage-safe-modeling/SKILL.md) | Replicate-leakage audit, `GroupKFold` PLS and GBDT with SHAP, and PCA applicability-domain gating | `run_leakage_safe_mva` |
| [`corona-structure-interface`](skills/corona-structure-interface/SKILL.md) | Offline AFDB/PDB cache lookup, pH 7.4/5.0 Debye-Hückel electrostatics, and remote GPU worker planning | `screen_corona_interface`, `plan_remote_gpu_worker` |
| [`nanotox-aop-reporting`](skills/nanotox-aop-reporting/SKILL.md) | XPS/FTIR and VSM QC, provenance-badged toxicity scorecards, and OECD AOP reports | `qc_xps_ftir`, `qc_vsm_magnetometry`, `generate_toxicity_scorecard`, `generate_oecd_aop_report` |

## Tutorials

Interactive Marimo notebooks in [`tutorials/`](tutorials/), grounded in real public data references:

1. [`01_core_shell_sterics.py`](tutorials/01_core_shell_sterics.py): `Fe3O4@SiO2@PEG-RGD` geometry, ligand sterics, initial QC, and multivariate analysis.
2. [`02_multimodal_txrd_mva.py`](tutorials/02_multimodal_txrd_mva.py): Co Kα TXRD wavelength checks, multimodal fusion, leakage-safe PLS, SHAP, and applicability-domain warnings.
3. [`03_corona_aop_report.py`](tutorials/03_corona_aop_report.py): serum protein corona screening, endpoint scorecard, uncertainty, and an OECD AOP report.

A narrated walkthrough script is in [docs/DEMO_STORYBOARD.md](docs/DEMO_STORYBOARD.md).

## Hard evaluation suite

[`evals/`](evals/) targets failure modes where a language model can sound confident while giving a scientifically wrong answer. The suite contains 20 tasks across [`evals/tasks/v01_tasks.yaml`](evals/tasks/v01_tasks.yaml) (12) and [`evals/tasks/v10_tasks.yaml`](evals/tasks/v10_tasks.yaml) (8):

- XRD radiation mismatch (Co Kα peaks matched against Cu tables)
- DLS hydrodynamic diameter confused with TEM core size
- SA/V and dose-metric errors on polydisperse batches
- Patchy, eccentric, or porous shells with exposed core
- PEG brush burial of a shorter targeting peptide
- Replicate leakage and pre-split scaling in PLS
- Applicability-domain refusal for out-of-domain requests
- Protein-corona and pH effects on zeta potential
- Optical interference in colorimetric assays on gold-coated particles
- Refusal when a required modality is missing
- XPS shell attenuation, C 1s calibration, FTIR ligand binding, and VSM core-mass dilution
- Remote-GPU VRAM guards and refusal on unmodeled hyperthermia endpoints

Graders are deterministic (numerical tolerances, unit and wavelength checks, and required `VerificationCheck` flags); no LLM judge is used for numerical correctness. Runs enforce an allowlist of public model IDs and compare bare model, model + MCP tools, and model + tools + skills. The runner in this checkout operates as a dry run and makes no live model calls.

## Provenance badges

Every reported metric carries one of five badges: `measured`, `mechanistic_model`, `calibrated_ml`, `out_of_domain`, or `not_modeled`. Outside its applicability domain, the workbench declines to issue an unqualified verdict.

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Roadmap](docs/ROADMAP.md) · [Decision record](docs/DECISION_RECORD.md) · [Data licences](docs/DATA_LICENCES.md) · [Pilot feedback](docs/PILOT_FEEDBACK.md) · [TDD plan](docs/TDD_PLAN.md) · [Contributing](CONTRIBUTING.md)

## Licence

- **Code:** [Apache-2.0](LICENSE).
- **Documentation, tutorials, figures (including the visual abstract), and evaluation task definitions:** CC-BY-4.0.

Third-party data and software attributions are listed in [NOTICE](NOTICE) and [docs/DATA_LICENCES.md](docs/DATA_LICENCES.md).

## Citations and data sources

If you use this workbench, please credit the open scientific resources it builds on:

- AlphaFold Protein Structure Database (EMBL-EBI and Google DeepMind), CC-BY-4.0: <https://alphafold.ebi.ac.uk>
- RCSB Protein Data Bank: <https://www.rcsb.org>
- OECD Adverse Outcome Pathway Programme: <https://www.oecd.org/chemicalsafety/testing/adverse-outcome-pathways-molecular-screening-and-toxicogenomics.htm>
- RDKit (open-source cheminformatics): <https://www.rdkit.org>
- UniProt Consortium: <https://www.uniprot.org>

Please cite each resource's primary publications as listed on its site. A citation entry for this software will be added with the `v1.0.0` release.
