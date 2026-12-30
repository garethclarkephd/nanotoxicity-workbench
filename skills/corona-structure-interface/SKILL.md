---
name: corona-structure-interface
description: Screen serum protein-corona interfaces with offline AFDB/PDB cache lookup and pH 7.4/5.0 Debye-Huckel electrostatics via screen_corona_interface, and plan VRAM-gated SSH+Docker or Slurm GPU folding/OpenMM relaxation jobs via plan_remote_gpu_worker.
license: Apache-2.0
---

# Protein-Corona Structure Interface and Remote GPU Worker Planning

## When to Use

Use this skill when evaluating nanoparticle-protein corona interfaces at blood (`pH 7.4`) and endosomal/lysosomal (`pH 5.0`) conditions, or when planning a remote GPU folding or relaxation job:

- Looking up verified local AFDB or RCSB PDB structures strictly read-only (no network I/O) with SHA-256 checksum reporting for the six-protein serum corona panel: HSA (`P02768`, `1AO6`), transferrin (`P02787`, `3V83`), complement C3 (`P01024`, `2A73`), ApoA1 (`P02647`, `3R2P`), IgG1 Fc (`P01857`, `3AVE`), and fibrinogen alpha/beta/gamma (`P02671`/`P02675`/`P02679`, `3GHG`).
- Computing aqueous Debye-Huckel screening lengths (`kappa^-1`) and comparing screened electrostatic attraction/repulsion between nanoparticle zeta potential and protein net charge at `pH 7.4` vs `pH 5.0`.
- Generating deterministic dry-run `WorkerRequest` execution plans for remote lab GPU folding (`boltz`, `chai`, `af2`) and optional short implicit-solvent OpenMM delta-RMSD relaxation (`+openmm_relax`) via `SSHDockerWorkerAdapter` or `SlurmWorkerAdapter` with a static `gpu_vram_gate` check.

## Bound MCP Tools

- **Tool:** `screen_corona_interface`
  - **Backing module:** `nanotox_workbench.corona.interface`
  - **Core functions and constants:**
    - `lookup_structure_cache(identifier, cache_dir, *, prefer_source="auto") -> StructureCacheResult`
    - `compute_debye_length_nm(ionic_strength_mol_l, *, temperature_c=25.0, relative_permittivity=78.36) -> float`
    - `estimate_protein_net_charge(isoelectric_point, ph, *, titration_slope=5.0) -> float`
    - `evaluate_electrostatic_interaction(zeta_potential_mv, protein_net_charge, *, ph=7.4, ionic_strength_mol_l=0.15, separation_nm=1.0, temperature_c=25.0, attraction_warn_threshold_kt=1.0) -> ElectrostaticInteractionResult`
    - `evaluate_ph_shift_electrostatics(zeta_potential_mv, *, zeta_potential_ph_50_mv=None, protein_id=None, protein_charge_ph_74=None, protein_charge_ph_50=None, isoelectric_point=None, ...) -> PhElectrostaticComparisonResult`
    - `screen_corona_interface(identifier, cache_dir, *, zeta_potential_mv, zeta_potential_ph_50_mv=None, ionic_strength_mol_l=0.15, separation_nm=1.0, temperature_c=25.0, protein_charge_ph_74=None, protein_charge_ph_50=None, isoelectric_point=None, prefer_source="auto") -> CoronaInterfaceResult`
- **Tool:** `plan_remote_gpu_worker`
  - **Backing modules:** `nanotox_workbench.workers.remote` and `nanotox_workbench.workers.spec`
  - **Core adapters, configs, and types:**
    - `SSHDockerWorkerAdapter(config: SSHDockerConfig)` and `SlurmWorkerAdapter(config: SlurmConfig)` exposing `build_request(...) -> WorkerRequest`, `check_vram(request, *, available_vram_gb=None) -> VerificationCheck`, `build_spec(..., dry_run=True) -> SSHDockerExecutionSpec | SlurmBatchSpec`, and `run(request, *, dry_run=True, ...) -> RemoteDispatchResult`.
    - `FoldingTool` (`boltz`, `chai`, `af2`, default `min_vram_gb = 24.0` GB), `FoldingRuntimeOptions` (`seed=42`, `num_recycles=3`, `num_samples=1`), `OpenMMRelaxationConfig` (`OBC2`/`GBn2`/`HCT`, default `duration_ps=100.0`, `min_vram_gb=8.0` GB, `compute_delta_rmsd=True`), and `evaluate_vram_gate(required_vram_gb, available_vram_gb, *, tool_name="remote_gpu_worker") -> VerificationCheck`.
    - Dry-run mode (`dry_run=True`) guarantees zero live SSH, Slurm, or network calls and returns `RemoteDispatchResult` with deterministic `spec_sha256`, sorted `input_sha256`, `expected_artifacts`, `executed=False`, and `provenance_badge=ProvenanceBadge.UNAVAILABLE`.

### Implemented Methods and Equations

- **Debye-Huckel screening length:** `kappa^-1 = sqrt(eps_r * eps_0 * k_B * T / (2 * N_A * e^2 * I_SI))` with `I_SI = 1000 * ionic_strength_mol_l` (`mol/m^3`), yielding ~`0.785 nm` at `0.15 mol/L` and `25 C`.
- **Screened electrostatic interaction proxy (`k_B T`):** `S = -(q_protein * zeta / V_T) * exp(-d / kappa^-1)` where `V_T = k_B T / e` (~`25.69 mV` at `25 C`); `S > 0` classifies as `attraction`, `S < 0` as `repulsion`, and `S == 0` as `neutral`. When panel or explicit charges are absent, `estimate_protein_net_charge` applies `q(pH) = titration_slope * (pI - pH)`.
- **ProvenanceBadge on every output:** `measured` for a cached experimental PDB structure; `mechanistic_model` for a predicted AFDB structure, an electrostatic score, or a completed folding or OpenMM run; `unavailable` for a cache miss or a dry-run plan. An electrostatic score is a screened-charge estimate, not a binding affinity, and a dry-run plan contains no `delta_rmsd`; report both as such. The `plan_remote_gpu_worker` MCP response labels the plan `not_modeled` rather than `unavailable`; either way it is a plan, not a result.

## VerificationCheck Failure Modes and Guardrails

Review every emitted `VerificationCheck` before making any binding, orientation, unfolding, or immune-activation claim:

1. **`corona_structure_cache_lookup`** (`status`: `pass` | `warn`)
   - **Mechanism:** Read-only local cache lookup of pinned AFDB/PDB files with SHA-256 verification.
   - **Trigger condition:** `WARN` (`status=not_available`, `provenance_badge=unavailable`) when the coordinate file is absent from `cache_dir`; do not impute 3D surface patches or docking descriptors.
2. **`corona_electrostatic_screening`** (`status`: `pass` | `warn`)
   - **Mechanism:** Evaluates `S = -(q_protein * zeta / V_T) * exp(-d / kappa^-1)` at a specified pH and ionic strength.
   - **Trigger condition:** `WARN` when `interaction_score >= attraction_warn_threshold_kt` (default `1.0 k_B T`), indicating electrostatic driving force for corona adsorption or opsonization.
3. **`corona_ph_charge_reversal`** (`status`: `pass` | `warn`)
   - **Mechanism:** Compares screened electrostatic score sign and magnitude at blood `pH 7.4` vs endosomal/lysosomal `pH 5.0`.
   - **Trigger condition:** `WARN` when interaction sign flips (`sign_flipped=True`) between `pH 7.4` and `pH 5.0` or attraction meets/exceeds threshold at either pH, flagging pH-driven corona remodeling or destabilization.
4. **`gpu_vram_gate`** (`status`: `pass` | `warn` | `fail`)
   - **Mechanism:** Compares `available_vram_gb` (or configured `target_vram_gb`) against `WorkerRequest.min_vram_gb`.
   - **Trigger condition:** `WARN` when target VRAM is unverified (`None`); `FAIL` when `available_vram_gb < min_vram_gb`, populating `blocked_reason` in dry-run and blocking live dispatch (`VRAMGateError`).

### Scope Boundaries and Refusal Rules

- **OOD refusal:** Never issue an unqualified binding, immunogenicity, or safety claim when an upstream applicability-domain check fails (`ProvenanceBadge.OUT_OF_DOMAIN`) or when required structural/MD outputs are `unavailable` or `not_modeled`.
- **Hyperthermia not modelled:** Magnetic hyperthermia `SAR` and `CEM43` are not modelled by corona screening or remote folding/relaxation workers and must remain explicitly `not_modeled` (`requires_hyperthermia_data`).
- **Input validation guards (`ValueError`):** Unsafe path or identifier traversal tokens, non-finite or non-positive ionic strength/separation, `pH` or `pI` outside `[0, 14]`, ambiguous charge specification in `evaluate_ph_shift_electrostatics`, unsupported `FoldingTool` names, or mismatched `WorkerRequest.backend`.

## Worked-Procedure Checklist

1. Confirm nanoparticle zeta potential (`mV`) at `pH 7.4` (and `pH 5.0` if measured), aqueous ionic strength (`mol/L`), temperature (`C`), and a read-only local `cache_dir` containing verified AFDB/PDB files.
2. Call `screen_corona_interface` for each target serum protein (`hsa`, `transferrin`, `c3`, `apoa1`, `igg_fc`, `fibrinogen`, or UniProt/PDB ID) and display every returned `ProvenanceBadge`.
3. Review all four `VerificationCheck` entries (`corona_structure_cache_lookup`, `corona_electrostatic_screening` at `pH 7.4` and `pH 5.0`, and `corona_ph_charge_reversal`) before stating any adsorption, opsonization, or pH-remodeling claim.
4. If custom engineered peptides, conjugates, or short implicit-solvent OpenMM delta-RMSD relaxation are required, call `plan_remote_gpu_worker` in dry-run mode (`dry_run=True`) using `SSHDockerWorkerAdapter` or `SlurmWorkerAdapter` with SHA-256-hashed inputs.
5. Inspect `gpu_vram_gate` and `blocked_reason` on the dry-run `RemoteDispatchResult`: halt live submission on `fail` (insufficient VRAM) or unverified `warn`, and keep dry-run plans badged `unavailable`.
6. Enforce OOD refusal for any downstream out-of-domain sample, explicitly state that hyperthermia `SAR`/`CEM43` is not modelled, and pass structured corona metrics and checks forward into toxicity scorecard and AOP reporting.
