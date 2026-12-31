<img src="assets/icon.svg" width="64" height="64" alt="">

# nanotoxicity-workbench

An Antigravity for Science plugin for nanoparticle studies. It gives an agent in [Google Antigravity](https://antigravity.google/use-cases/science) ten MCP tools and six skills for core-shell nanoparticle geometry, RDKit ligand sterics, multimodal characterization quality control, batch-grouped multivariate modeling, protein-corona electrostatics, and provenance-tracked toxicity reporting. The agent plans the analysis and a tested Python library does the calculations. The library and MCP server also work on their own.

This is an independent open-source project, not a Google product.

**Status:** `v1.0.0`. The [changelog](CHANGELOG.md) lists what each release contains. All 27 public data sources in [data/manifests/v01_sources.yaml](data/manifests/v01_sources.yaml) carry SHA-256 checksums recorded from live downloads. Live ablation results for two models are in [evals/reports/v1.0.0/](evals/reports/v1.0.0/README.md). Read [Known limitations](#known-limitations) before relying on any output.

**Walkthrough video (4 min 40 s):** [watch it in the browser](https://garethclarkephd.github.io/garethclarkephd/visuals/nanotoxicity-workbench/video.html). The [MP4](https://github.com/garethclarkephd/nanotoxicity-workbench/releases/download/v1.0.0/nanotox-workbench-walkthrough.mp4) and [captions](https://github.com/garethclarkephd/nanotoxicity-workbench/releases/download/v1.0.0/nanotox-workbench-walkthrough.vtt) are attached to the `v1.0.0` release.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/visual_abstract_dark.svg">
  <img alt="Visual abstract of Nanotoxicity Workbench tracing a flat 2D schematic Fe3O4@SiO2@PEG-RGD nanoparticle across four stages: (1) geometry and RDKit ligand sterics showing an eccentric patchy silica shell exposing the dark magnetite core and a tall PEG brush burying shorter RGD tips (mechanistic_model); (2) multimodal QC and multivariate analysis showing Cu K-alpha (35.4 deg) versus Co K-alpha (41.4 deg) Fe3O4 (311) XRD peaks at d = 2.531 A and grouped replicate dots inside a dashed PCA applicability-domain ellipse (measured and calibrated_ml); (3) protein-corona interface comparing pH 7.4 and pH 5.0 where HSA (pI 4.7) stays negative at both pH while other serum proteins flip positive at pH 5.0 (mechanistic_model), with a dashed side branch to the dry-run GPU planner; and (4) toxicity verdict linking Fenton/ROS, lipid peroxidation, and cytotoxicity through an applicability-domain gate to a provenance-badged scorecard or an out_of_domain REFUSED stop, all supported by a continuous VerificationCheck guardrail rail and a six-badge ProvenanceBadge legend." src="assets/visual_abstract.svg">
</picture>

<details id="abbreviations">
<summary>Abbreviations and chemical symbols in the visual abstract</summary>

| Term | Expansion |
| :--- | :--- |
| **AD** (`in-AD`, `outside AD`) | Applicability domain |
| **AFDB** | AlphaFold Protein Structure Database |
| **AO** | Adverse outcome |
| **AOP** | Adverse Outcome Pathway |
| **CLI** | Command-line interface |
| **Co Kα / Cu Kα** | Cobalt / copper K-alpha X-ray characteristic radiation |
| **CPU / GPU** | Central processing unit / graphics processing unit |
| **d (Å)** | Interplanar crystal lattice spacing in ångströms (`1 Å = 0.1 nm`) |
| **DLS** | Dynamic light scattering |
| **eval** | Deterministic failure-mode evaluation |
| **Fe₃O₄ (`(311)`)** | Magnetite (iron(II,III) oxide; `(311)` Miller crystal plane) |
| **GBDT** | Gradient-boosted decision trees |
| **GroupKFold** | Grouped *k*-fold cross-validation (keeps batch replicates in one fold) |
| **HSA** | Human serum albumin |
| **IgG** | Immunoglobulin G |
| **KE** | Key event |
| **λ (`Bragg λ`)** | X-ray wavelength in Bragg's law (`nλ = 2d sin θ`) |
| **MCP** | Model Context Protocol |
| **MIE** | Molecular initiating event |
| **ML (`calibrated_ml`)** | Machine learning |
| **MVA** | Multivariate analysis |
| **OECD** | Organisation for Economic Co-operation and Development |
| **PCA (`PC1`, `PC2`)** | Principal component analysis (principal components 1 and 2) |
| **PDB** | Protein Data Bank (RCSB) |
| **PEG** | Polyethylene glycol |
| **pH** | Potential of hydrogen (`−log₁₀ a_H⁺`) |
| **pI** | Isoelectric point |
| **PLS** | Partial least squares |
| **QC** | Quality control |
| **RDKit** | Open-source cheminformatics toolkit |
| **RGD** | Arginylglycylaspartic acid tripeptide targeting motif |
| **ROS** | Reactive oxygen species |
| **SA/V** | Surface-area-to-volume ratio |
| **SiO₂** | Silicon dioxide (amorphous silica shell) |
| **TEM** | Transmission electron microscopy |
| **Tf** | Transferrin |
| **2θ** | Diffraction scattering angle (two-theta, degrees) |

</details>

Nanotoxicity studies combine structural, colloidal, spectroscopic, and biological measurements whose assumptions routinely conflict if checked in isolation. `nanotoxicity-workbench` couples nanoscale descriptor calculations with deterministic consistency checks and cross-validated chemometrics, carrying provenance metadata through to an endpoint scorecard and an adverse outcome pathway (AOP) report. Built-in checks target recurring analysis errors:

- indexing XRD peaks with the wrong X-ray anode wavelength (Co Kα versus Cu Kα)
- substituting a DLS hydrodynamic diameter where a dry core or core-shell dimension is required
- splitting technical or biological replicates of the same synthesis batch across training and test folds
- interpreting colorimetric or fluorescent cell assays that lack cell-free nanoparticle optical controls
- issuing model predictions outside the calibrated applicability domain

Every check emits a structured `VerificationCheck` record containing its pass/warn/fail status, mechanism, quantitative trigger condition, scientific rationale, and observed value relative to threshold.

The library is organized into four stages: core-shell geometry and RDKit ligand sterics; characterization QC and grouped multivariate analysis; local AlphaFold DB / RCSB PDB structure lookup with Debye-Hückel corona electrostatics; and toxicity scorecards paired with AOP graphs. All four stages run locally on CPU. Three-dimensional structure folding and implicit-solvent OpenMM relaxation are specified through remote SSH+Docker or Slurm worker contracts that generate dry-run job plans by default; see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Install in Google Antigravity

Requires [`uv`](https://docs.astral.sh/uv/) on your `PATH` and the Antigravity CLI (`agy`).

1. Install the plugin:

   ```bash
   agy plugin install https://github.com/garethclarkephd/nanotoxicity-workbench
   ```

2. Download the scientific dependencies once, so the MCP server starts quickly the first time:

   ```bash
   uv sync --no-dev --directory "$HOME/.gemini/config/plugins/nanotoxicity-workbench"
   ```

3. Check that it lists six skills and the `nanotox` MCP server:

   ```bash
   agy plugin list --json
   ```

Then start a new Antigravity session, approve the tool calls when it asks, and try:

> My Fe3O4 nanoparticles have a TEM core diameter of 12 nm and a DLS hydrodynamic diameter of 45 nm. Which one should I use for the surface-area dose, and why?

To install it for one project only, clone this repository into that project's `.agents/plugins/` folder and run `uv sync --no-dev` inside the clone.

## Use the library without Antigravity

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/garethclarkephd/nanotoxicity-workbench.git
cd nanotoxicity-workbench
uv sync
uv run nanotox doctor
```

`nanotox doctor` verifies Python 3.12+, confirms that the MCP server registers all 10 tools without eagerly importing the scientific stacks, embeds a test conformer with RDKit ETKDGv3, parses the data manifest, and reports how many cached structure files pass their checksums (an empty `data/cache/` still passes; pass `--json` for machine-readable output). `nanotox doctor --compile-bytecode` precompiles `nanotox_workbench`, `mcp`, and `pydantic` to shorten the first start, and `nanotox fetch --source <id>` (or `--all`) downloads manifest sources into the cache with sha256 verification.

Run the first interactive Marimo tutorial:

```bash
uv run marimo run tutorials/01_core_shell_sterics.py
```

Or launch the stdio MCP server configured in [mcp_config.json](mcp_config.json):

```bash
uv run python -m nanotox_workbench.mcp_server
```

## Skills

Each `SKILL.md` module documents when to invoke its bound MCP tools, the underlying physical or statistical equations, and how to interpret emitted `VerificationCheck` diagnostics. Several lower-level functions documented in the skills are exposed only through the Python API, as noted in the last column.

| Skill | Scope of bound MCP tool(s) | MCP tool(s) | Python API only |
| :--- | :--- | :--- | :--- |
| [`np-geometry-heterogeneity`](skills/np-geometry-heterogeneity/SKILL.md) | Polydisperse SA/V, SSA, and exposed-core fraction for defective or patchy shells | `analyze_np_geometry` | Surface atom fraction, dose-metric conversion |
| [`ligand-steric-rdkit`](skills/ligand-steric-rdkit/SKILL.md) | RDKit conformer ensembles, de Gennes/Flory grafting regime, and charge at pH 7.4 and 5.0 | `analyze_ligand_sterics` | Co-grafted steric burial, reactive SASA |
| [`multimodal-characterization-qc`](skills/multimodal-characterization-qc/SKILL.md) | Bragg wavelength check, DLS-versus-TEM delta, and assay optical-interference checks | `qc_characterization_bundle` | Reading and writing FAIR Parquet/JSON-LD bundles |
| [`mva-leakage-safe-modeling`](skills/mva-leakage-safe-modeling/SKILL.md) | Replicate-leakage audit and `GroupKFold` PLS with in-fold scaling, VIP scores, and permutation test | `run_leakage_safe_mva` | Out-of-fold GBDT with SHAP, PCA applicability domain |
| [`corona-structure-interface`](skills/corona-structure-interface/SKILL.md) | Offline AFDB/PDB cache lookup, Debye-Hückel electrostatics at pH 7.4 and 5.0, and dry-run SSH+Docker or Slurm GPU job plans | `screen_corona_interface`, `plan_remote_gpu_worker` | None |
| [`nanotox-aop-reporting`](skills/nanotox-aop-reporting/SKILL.md) | XPS/FTIR and VSM magnetometry QC, provenance-badged toxicity scorecards, and AOP reports (OECD framework) | `qc_xps_ftir`, `qc_vsm_magnetometry`, `generate_toxicity_scorecard`, `generate_oecd_aop_report` | None |

AOP reports follow the molecular initiating event → key event → adverse outcome structure of the OECD AOP framework; they are not endorsed by the OECD and cite only verified AOP-Wiki metadata entries from [`data/manifests/aop_wiki_refs.yaml`](data/manifests/aop_wiki_refs.yaml) (`partial` mappings for two pathways, `null` for three; no unverified or fabricated IDs).

## Tutorials

The [`tutorials/`](tutorials/) directory provides three reactive Marimo notebooks alongside exported Jupyter `.ipynb` copies:

1. [`01_core_shell_sterics.py`](tutorials/01_core_shell_sterics.py) — `Fe3O4@SiO2@PEG-RGD` polydisperse geometry, RDKit ligand sterics, baseline QC checks, and grouped PLS on manifest ligands.
2. [`02_multimodal_txrd_mva.py`](tutorials/02_multimodal_txrd_mva.py) — Co Kα XRD wavelength verification, DLS/TEM/XPS/FTIR/VSM quality control, grouped PLS, out-of-fold SHAP attributions, and applicability-domain checks.
3. [`03_corona_aop_report.py`](tutorials/03_corona_aop_report.py) — six-protein serum corona screening across blood and lysosomal pH, endpoint scorecard with uncertainty intervals, and AOP report generation.

Crystallographic lattice constants, ligand SMILES, and protein accessions come from the verified public sources in the manifest. The characterization measurements are illustrative: Tutorial 02 generates an explicitly labelled synthetic multimodal table (`unit_test_synthetic`), and Tutorials 01 and 03 supply fixed example DLS, TEM, zeta-potential, and bioassay inputs to exercise the workflow. None of the three notebooks reports new experimental findings.

The narrated walkthrough linked under **Status** follows the shot-by-shot script in [docs/DEMO_STORYBOARD.md](docs/DEMO_STORYBOARD.md).

## Evaluation suite

[`evals/`](evals/) measures how often language models fall into domain-specific failure modes in nanotoxicity data analysis, and whether tool access and domain skills reduce those errors. The suite comprises 20 tasks split across [`evals/tasks/v01_tasks.yaml`](evals/tasks/v01_tasks.yaml) (12 tasks) and [`evals/tasks/v10_tasks.yaml`](evals/tasks/v10_tasks.yaml) (8 tasks), covering:

- XRD anode mismatches (Co Kα diffraction peaks compared against Cu Kα tables)
- DLS hydrodynamic diameter substituted for dry TEM core diameter
- polydispersity bias in SA/V and cross-metric dose conversions
- exposed core surface beneath patchy, porous, or eccentric shells
- steric burial of short co-grafted targeting peptides under a denser PEG brush
- batch-replicate leakage and pre-split feature scaling in PLS regression
- out-of-domain queries requiring explicit refusal rather than extrapolation
- pH-driven charge reversal and protein-corona electrostatics between pH 7.4 and 5.0
- uncorrected optical interference in colorimetric assays on strongly absorbing `Fe3O4@Au` particles
- missing required characterization modalities that prevent an unqualified verdict
- XPS overlayer attenuation, C 1s charge referencing, FTIR bound-ligand shifts, and VSM shell-mass dilution
- remote GPU VRAM gating and magnetic hyperthermia endpoints (`SAR`, `CEM43`) outside model scope

Responses are graded deterministically against numerical tolerances, unit and wavelength checks, and required `VerificationCheck` flags without an LLM judge. `evals/runner.py` enforces an allowlist of publicly released models and evaluates each task across three ablations: bare model, model with MCP tools, and model with MCP tools plus `SKILL.md` instructions. By default the runner uses a dry-run placeholder and makes no external API calls; `--executor live`, `subscription`, or `cli` runs real models (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

Live results for `v1.0.0` (20 tasks, temperature `0.0`, one run per model):

| Model | `bare` | `mcp` | `mcp_skills` |
| :--- | :---: | :---: | :---: |
| `claude-sonnet-5-5` | 7/20 | 10/20 | 18/20 |
| `gemini-helium` | 9/20 | 14/20 | 18/20 |

Per-task results, graded answers, and caveats are in [evals/reports/v1.0.0/](evals/reports/v1.0.0/README.md).

## Provenance badges

Every scorecard metric, AOP node, and AOP edge carries one of six `ProvenanceBadge` values; ligand, corona, and applicability-domain outputs use the same vocabulary.

| Badge | Meaning |
| :--- | :--- |
| `measured` | Derived directly from supplied experimental measurements or an experimental crystal/NMR structure |
| `mechanistic_model` | Computed from geometry, RDKit conformers, or analytical physics equations, or derived from a predicted structure |
| `calibrated_ml` | Predicted by a group-cross-validated statistical model within its calibrated applicability domain |
| `out_of_domain` | Query falls outside the PCA Hotelling $T^2$ or $Q$-residual applicability domain |
| `not_modeled` | Quantity lies outside the workbench's scope, or the required experimental modality was omitted |
| `unavailable` | Required local resource is absent (for example an uncached protein structure) or a worker job ran only as a dry-run plan |

Whenever a query falls outside the applicability domain or fails a critical `VerificationCheck`, the scorecard sets its overall verdict to `refused`.

## Known limitations

- **Research and teaching use only.** Scorecards and AOP reports are not validated for regulatory, clinical, or occupational-safety decisions.
- **No user validation yet.** The scientist pilot sessions described in [docs/PILOT_FEEDBACK.md](docs/PILOT_FEEDBACK.md) are scheduled after `v1.0.0`.
- **Small evaluation sample.** The published ablation covers two models with one run each; six tasks pass in every ablation and one task (`peg_brush_burial_short_rgd`) fails in every ablation. See [evals/reports/v1.0.0/](evals/reports/v1.0.0/README.md).
- **Remote GPU jobs are untested on real hardware.** The SSH+Docker and Slurm adapters plan jobs in dry-run mode by default. Their live path (input hashing, staging, `sacct` polling, artifact `sha256sum` checks) is covered by tests with a simulated command runner, not by runs on a GPU cluster.
- **Illustrative measurements.** No openly licensed dataset covering all six characterization modalities for one core-shell series has been verified, so the tutorials use labelled synthetic or example measurements.
- **Simplified physics.** Corona electrostatics is a screened-charge proxy, not a binding free energy, and ligand charges come from a heuristic pKa table.

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Roadmap](docs/ROADMAP.md) · [Decision record](docs/DECISION_RECORD.md) · [Data licences](docs/DATA_LICENCES.md) · [Pilot feedback](docs/PILOT_FEEDBACK.md) · [TDD plan](docs/TDD_PLAN.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## Licence

- **Code:** [Apache-2.0](LICENSE).
- **Documentation, tutorials, figures (including the visual abstract), and evaluation task definitions:** [CC-BY-4.0](LICENSE-CC-BY-4.0).

Third-party dataset and software attributions are recorded in [NOTICE](NOTICE) and [docs/DATA_LICENCES.md](docs/DATA_LICENCES.md).

## Citations and data sources

If you build on this workbench, please credit the public resources it draws upon:

- AlphaFold Protein Structure Database (EMBL-EBI and Google DeepMind), CC-BY-4.0: <https://alphafold.ebi.ac.uk>
- RCSB Protein Data Bank: <https://www.rcsb.org>
- OECD Adverse Outcome Pathway Programme: <https://www.oecd.org/en/topics/sub-issues/testing-of-chemicals/adverse-outcome-pathways.html>
- RDKit (open-source cheminformatics): <https://www.rdkit.org>
- UniProt Consortium: <https://www.uniprot.org>

Cite each resource's primary publications as listed on its documentation pages. Machine-readable citation metadata for this software is provided in [CITATION.cff](CITATION.cff).
