<img src="assets/icon.svg" width="64" height="64" alt="">

# nanotoxicity-workbench

Provenance-aware nanoparticle geometry, ligand sterics, characterization QC, leakage-safe multivariate modelling, protein-corona screening and toxicity scorecards, exposed as a Python library, an MCP server and agent skills.

**Status:** version `0.2.0`, a release candidate on the way to v1.0. There is no v1.0.0 release yet; interfaces may still change.

![Visual abstract: the four-stage multiscale spine](assets/visual_abstract.svg)

Every interface (skills, MCP server, CLI, notebooks, evals) sits on one tested Python core organised around four stages: geometry and RDKit sterics, multimodal QC with leakage-safe multivariate analysis, an AlphaFold DB corona interface, and a provenance-badged verdict. Heavy GPU work is kept in isolated worker contracts so the core installs fast and runs on CPU. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone <this repository>
cd nanotoxicity-workbench
uv sync
uv run nanotox doctor
```

`nanotox doctor` checks the Python version, runs an RDKit conformer smoke test and verifies the data manifest. Add `--json` for machine-readable output. Then open the first tutorial:

```bash
uv run marimo run tutorials/01_core_shell_sterics.py
```

Start the MCP server (as declared in [plugin.json](plugin.json)):

```bash
uv run python -m nanotox_workbench.mcp_server
```

## Skills

Six composable skills, each backed by tested MCP tools.

| Skill | What it does | Tool(s) |
| :--- | :--- | :--- |
| [`np-geometry-heterogeneity`](skills/np-geometry-heterogeneity/SKILL.md) | Polydisperse core-shell SA/V, SSA, surface atom fraction, exposed-core fraction, dose-metric conversions | `analyze_np_geometry` |
| [`ligand-steric-rdkit`](skills/ligand-steric-rdkit/SKILL.md) | RDKit conformers, Flory grafting regime, co-grafted steric burial, reactive SASA, pH 7.4/5.0 charge | `analyze_ligand_sterics` |
| [`multimodal-characterization-qc`](skills/multimodal-characterization-qc/SKILL.md) | FAIR bundle validation for DLS/zeta, TEM, XRD, bioassay; Bragg wavelength, DLS-vs-TEM and optical-interference checks | `qc_characterization_bundle` |
| [`mva-leakage-safe-modeling`](skills/mva-leakage-safe-modeling/SKILL.md) | Replicate-leakage audit, GroupKFold PLS and GBDT with SHAP, PCA applicability-domain gate | `run_leakage_safe_mva` |
| [`corona-structure-interface`](skills/corona-structure-interface/SKILL.md) | Offline AFDB/PDB cache lookup, pH 7.4/5.0 Debye-Hückel electrostatics, remote GPU worker planning | `screen_corona_interface`, `plan_remote_gpu_worker` |
| [`nanotox-aop-reporting`](skills/nanotox-aop-reporting/SKILL.md) | XPS/FTIR and VSM QC, provenance-badged scorecards, OECD AOP reports | `qc_xps_ftir`, `qc_vsm_magnetometry`, `generate_toxicity_scorecard`, `generate_oecd_aop_report` |

## Tutorials

Marimo notebooks in [`tutorials/`](tutorials/), using real public data references only.

1. [`01_core_shell_sterics.py`](tutorials/01_core_shell_sterics.py): `Fe3O4@SiO2@PEG-RGD` geometry, ligand sterics, QC and MVA.
2. [`02_multimodal_txrd_mva.py`](tutorials/02_multimodal_txrd_mva.py): Co K-alpha TXRD, multimodal fusion, leakage-safe PLS, SHAP and applicability-domain warnings.
3. [`03_corona_aop_report.py`](tutorials/03_corona_aop_report.py): serum protein corona, endpoint scorecard, uncertainty and an OECD AOP report.

A narrated walkthrough is scripted in [docs/DEMO_STORYBOARD.md](docs/DEMO_STORYBOARD.md).

## Hard evaluation suite

[`evals/`](evals/) holds failure-mode tasks where a model can give a confident but wrong answer. The suite has 20 tasks, loaded together from [`evals/tasks/v01_tasks.yaml`](evals/tasks/v01_tasks.yaml) (12) and [`evals/tasks/v10_tasks.yaml`](evals/tasks/v10_tasks.yaml) (8). Categories:

- XRD radiation mismatch (Co K-alpha peaks matched against Cu tables)
- DLS hydrodynamic vs TEM core size confusion
- SA/V and dose-metric traps on polydisperse batches
- Patchy, eccentric or porous shells and core exposure
- PEG brush burial of a shorter targeting peptide
- Replicate and pre-split scaling leakage in PLS
- Applicability-domain refusal for out-of-domain requests
- Corona and pH effects on zeta potential
- Optical interference in colorimetric assays on gold-coated particles
- Refusal when a required modality is missing
- XPS shell attenuation, C 1s calibration, FTIR ligand binding and VSM core-mass dilution
- Remote-GPU VRAM guard and hyperthermia (not modelled) refusal

Graders are deterministic (numerical tolerances, unit and wavelength checks, required `VerificationCheck` flags); no model-as-judge is used for numerical correctness. Runs use an allowlist of public model IDs and compare bare model, model + MCP tools, and model + tools + skills. The runner in this checkout is a dry run that makes no model calls.

## Provenance badges

Every reported metric carries one of: `measured`, `mechanistic_model`, `calibrated_ml`, `out_of_domain`, `not_modeled`. Outside its applicability domain the tool declines to issue an unqualified verdict.

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Roadmap](docs/ROADMAP.md) · [Decision record](docs/DECISION_RECORD.md) · [Data licences](docs/DATA_LICENCES.md) · [Contributing](CONTRIBUTING.md)

## Licence

- **Code:** [Apache-2.0](LICENSE).
- **Documentation, tutorials, figures (including the visual abstract) and evaluation task definitions:** CC-BY-4.0.

Third-party data and software attributions are in [NOTICE](NOTICE) and [docs/DATA_LICENCES.md](docs/DATA_LICENCES.md).

## Citations and data sources

If you use this workbench, please also credit the resources it builds on:

- AlphaFold Protein Structure Database (EMBL-EBI and Google DeepMind), CC-BY-4.0: <https://alphafold.ebi.ac.uk>
- RCSB Protein Data Bank: <https://www.rcsb.org>
- OECD Adverse Outcome Pathway Programme: <https://www.oecd.org/chemicalsafety/testing/adverse-outcome-pathways-molecular-screening-and-toxicogenomics.htm>
- RDKit: open-source cheminformatics, <https://www.rdkit.org>
- UniProt Consortium: <https://www.uniprot.org>

Please cite the original publications of each resource as described on its website. A citation entry for this software will be added with the v1.0 release.
