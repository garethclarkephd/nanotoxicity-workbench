---
name: corona-structure-interface
description: Screen serum protein-corona interfaces with offline AFDB/PDB cache lookup and pH 7.4/5.0 Debye-Huckel electrostatics via screen_corona_interface, and plan VRAM-gated SSH+Docker or Slurm GPU folding/OpenMM relaxation jobs via plan_remote_gpu_worker.
license: Apache-2.0
---

# Protein-Corona Structure Interface and Remote GPU Worker Planning

## When to Use

Apply this skill when characterizing nanoparticle-protein corona interactions across physiological blood (`pH 7.4`) and endosomal/lysosomal (`pH 5.0`) conditions, or when preparing a remote GPU structure-prediction or relaxation job specification:

- Resolving local AlphaFold DB or RCSB PDB coordinate files from an offline cache directory (read-only, with SHA-256 verification and no network calls) across the six-protein serum panel: HSA (`P02768`, `1AO6`), transferrin (`P02787`, `3V83`), complement C3 (`P01024`, `2A73`), ApoA1 (`P02647`, `3R2P`), IgG1 Fc (`P01857`, `3AVE`), and fibrinogen alpha/beta/gamma (`P02671`/`P02675`/`P02679`, `3GHG`).
- Calculating the aqueous Debye-Huckel screening length (`kappa^-1`) and evaluating screened electrostatic attraction or repulsion between nanoparticle zeta potential and protein net charge at `pH 7.4` versus `pH 5.0`.
- Building deterministic dry-run `WorkerRequest` job plans for remote GPU folding (`boltz`, `chai`, `af2`) and optional short implicit-solvent OpenMM relaxation (`+openmm_relax`) through `SSHDockerWorkerAdapter` or `SlurmWorkerAdapter`, gated by `gpu_vram_gate`.

## Bound MCP Tools

- **Tool:** `screen_corona_interface`
  - **Backing module:** `nanotox_workbench.corona.interface`
  - **Core functions and types:**
    - `lookup_structure_cache(identifier, cache_dir, *, prefer_source="auto") -> StructureCacheResult`
    - `compute_debye_length_nm(ionic_strength_mol_l, *, temperature_c=25.0, relative_permittivity=78.36) -> float`
    - `estimate_protein_net_charge(isoelectric_point, ph, *, titration_slope=5.0) -> float`
    - `evaluate_electrostatic_interaction(zeta_potential_mv, protein_net_charge, *, ph=7.4, ionic_strength_mol_l=0.15, separation_nm=1.0, temperature_c=25.0, attraction_warn_threshold_kt=1.0) -> ElectrostaticInteractionResult`
    - `evaluate_ph_shift_electrostatics(zeta_potential_mv, *, zeta_potential_ph_50_mv=None, protein_id=None, protein_charge_ph_74=None, protein_charge_ph_50=None, isoelectric_point=None, ...) -> PhElectrostaticComparisonResult`
    - `screen_corona_interface(identifier, cache_dir, *, zeta_potential_mv, zeta_potential_ph_50_mv=None, ionic_strength_mol_l=0.15, separation_nm=1.0, temperature_c=25.0, protein_charge_ph_74=None, protein_charge_ph_50=None, isoelectric_point=None, prefer_source="auto") -> CoronaInterfaceResult`
- **Tool:** `plan_remote_gpu_worker`
  - **Backing modules:** `nanotox_workbench.workers.remote` and `nanotox_workbench.workers.spec`
  - **Core adapters, configs, and types:**
    - `SSHDockerWorkerAdapter(config: SSHDockerConfig)` and `SlurmWorkerAdapter(config: SlurmConfig)` providing `build_request(...) -> WorkerRequest`, `check_vram(request, *, available_vram_gb=None) -> VerificationCheck`, `build_spec(..., dry_run=True) -> SSHDockerExecutionSpec | SlurmBatchSpec`, and `run(request, *, dry_run=True, ...) -> RemoteDispatchResult`.
    - `FoldingTool` (`boltz`, `chai`, `af2`, default `min_vram_gb = 24.0` GB), `FoldingRuntimeOptions` (`seed=42`, `num_recycles=3`, `num_samples=1`), `OpenMMRelaxationConfig` (`OBC2`/`GBn2`/`HCT`, default `duration_ps=100.0`, `min_vram_gb=8.0` GB, `compute_delta_rmsd=True`), and `evaluate_vram_gate(required_vram_gb, available_vram_gb, *, tool_name="remote_gpu_worker") -> VerificationCheck`.
    - In dry-run mode (`dry_run=True`, the default), no SSH, Slurm, or network calls are made; `RemoteDispatchResult` records deterministic `spec_sha256`, sorted `input_sha256`, `expected_artifacts`, `executed=False`, and `provenance_badge=ProvenanceBadge.UNAVAILABLE`.
    - Live runs (`dry_run=False`) take opt-in lifecycle flags: `local_input_paths` (SHA-256-verified before any upload, then `mkdir -p` + `scp`), Slurm `stage_script` / `poll_completion` (`sacct` polling bounded by `timeout_s`), and `verify_artifacts` (`sha256sum`; parses `RemoteDispatchResult.relaxation_metrics` when relaxation is enabled). `mechanistic_model` requires status `ok` plus verified artifact digests.

### Implemented Methods and Equations

- **Debye-Huckel screening length:** `kappa^-1 = sqrt(eps_r * eps_0 * k_B * T / (2 * N_A * e^2 * I_SI))` with `I_SI = 1000 * ionic_strength_mol_l` (`mol/m^3`), giving ~`0.785 nm` at `0.15 mol/L` and `25 C`.
- **Screened electrostatic interaction proxy (`k_B T`):** `S = -(q_protein * zeta / V_T) * exp(-d / kappa^-1)` where `V_T = k_B T / e` (~`25.69 mV` at `25 C`). Positive `S` indicates `attraction`, negative `S` indicates `repulsion`, and `S == 0` is `neutral`. When panel or explicit charges are omitted, `estimate_protein_net_charge` evaluates `q(pH) = titration_slope * (pI - pH)`.
- **Provenance badges:** `measured` for a cached experimental PDB structure; `mechanistic_model` for a predicted AFDB structure, a Debye-Huckel electrostatic score, or an executed folding/OpenMM result; `unavailable` on `StructureCacheResult` or `RemoteDispatchResult` when a structure is missing locally or a job ran only as a dry-run plan (including `plan_remote_gpu_worker` MCP responses). Treat `S` strictly as a screened-charge proxy rather than a thermodynamic binding free energy, and never report a `delta_rmsd` value from an unexecuted dry-run plan.

## VerificationCheck Failure Modes and Guardrails

Inspect every returned `VerificationCheck` before drawing conclusions about adsorption, orientation, unfolding, or complement/immune activation:

1. **`corona_structure_cache_lookup`** (`status`: `pass` | `warn`)
   - **Mechanism:** Read-only local cache lookup of manifest-pinned AFDB/PDB coordinate files with SHA-256 verification.
   - **Trigger condition:** `WARN` (`status=not_available`, `provenance_badge=unavailable`) when the requested coordinate file is absent from `cache_dir`; do not infer 3D patch geometry or docking poses when uncached.
2. **`corona_electrostatic_screening`** (`status`: `pass` | `warn`)
   - **Mechanism:** Evaluates `S = -(q_protein * zeta / V_T) * exp(-d / kappa^-1)` at the specified pH and ionic strength.
   - **Trigger condition:** `WARN` when `interaction_score >= attraction_warn_threshold_kt` (default `1.0 k_B T`), indicating a favorable electrostatic driving force for protein adsorption or opsonin recruitment.
3. **`corona_ph_charge_reversal`** (`status`: `pass` | `warn`)
   - **Mechanism:** Compares screened electrostatic score sign and magnitude between blood `pH 7.4` and endosomal/lysosomal `pH 5.0`.
   - **Trigger condition:** `WARN` when the interaction sign reverses (`sign_flipped=True`) between `pH 7.4` and `pH 5.0` or when attraction reaches threshold at either pH, indicating potential pH-driven corona remodeling upon cellular uptake.
4. **`gpu_vram_gate`** (`status`: `pass` | `warn` | `fail`)
   - **Mechanism:** Compares `available_vram_gb` (or configured `target_vram_gb`) against `WorkerRequest.min_vram_gb`.
   - **Trigger condition:** `WARN` when target VRAM is unspecified (`None`); `FAIL` when `available_vram_gb < min_vram_gb`, recording `blocked_reason` in dry-run output and raising `VRAMGateError` if live execution is attempted.

### Scope Boundaries and Refusal Rules

- **Out-of-domain refusal:** Do not issue an unqualified binding, immunogenicity, or safety conclusion when an upstream applicability-domain check fails (`ProvenanceBadge.OUT_OF_DOMAIN`) or when required structural or relaxation outputs are `unavailable` or `not_modeled`.
- **Hyperthermia out of scope:** Magnetic hyperthermia `SAR` and `CEM43` are not calculated by corona screening or remote GPU workers and remain `not_modeled` (`requires_hyperthermia_data`).
- **Input validation (`ValueError`):** Rejects path-traversal tokens in identifiers, non-finite or non-positive ionic strength or separation distance, `pH` or `pI` outside `[0, 14]`, ambiguous charge inputs in `evaluate_ph_shift_electrostatics`, unrecognized `FoldingTool` names, and mismatched `WorkerRequest.backend` values.

## Worked-Procedure Checklist

1. Gather nanoparticle zeta potential (`mV`) at `pH 7.4` (and `pH 5.0` if measured), aqueous ionic strength (`mol/L`), temperature (`C`), and the local `cache_dir` path for AFDB/PDB coordinate files.
2. Invoke `screen_corona_interface` for each serum protein of interest (`hsa`, `transferrin`, `c3`, `apoa1`, `igg_fc`, `fibrinogen`, or an explicit UniProt/PDB accession) and report all returned `ProvenanceBadge` tags.
3. Check `corona_structure_cache_lookup`, `corona_electrostatic_screening` at `pH 7.4` and `pH 5.0`, and `corona_ph_charge_reversal` before interpreting adsorption tendencies or pH-dependent charge reversal.
4. When custom peptides, conjugates, or short implicit-solvent OpenMM relaxation plans are needed, call `plan_remote_gpu_worker` (`dry_run=True`) with SHA-256 input digests for the target `ssh_docker` or `slurm` backend.
5. Check `gpu_vram_gate` and `blocked_reason` on the dry-run plan: block job submission on `fail` (insufficient VRAM) or unverified `warn`, and present the output as an unexecuted job specification rather than a structural result.
6. Propagate corona metrics, checks, and provenance badges into downstream scorecard and AOP reporting while preserving OOD refusals and keeping hyperthermia `SAR`/`CEM43` marked `not_modeled`.
