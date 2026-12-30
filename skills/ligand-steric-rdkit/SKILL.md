---
name: ligand-steric-rdkit
description: Run deterministic RDKit ETKDGv3/MMFF94s conformer ensembles, de Gennes/Flory grafting regime classification, co-grafted steric burial, reactive SASA, and pH 7.4/5.0 charge estimates via analyze_ligand_sterics.
license: Apache-2.0
---

# Ligand Conformer, Flory Regime, and Steric Hindrance Analysis

## When to Use

Apply this skill when characterizing nanoparticle surface coatings, anchors, polymer spacers, or co-grafted targeting ligands from SMILES strings or `LigandSpec` records:

- Embedding reproducible 3D conformer ensembles (`ETKDGv3` with `MMFF94s` or `UFF` minimization) alongside 2D physicochemical descriptors (`molecular_weight_da`, `logp`, `tpsa_a2`, `hbd`, `hba`, `rotatable_bonds`, `formal_charge`, `heavy_atom_count`), steric `cone_angle_deg`, `excluded_footprint_nm2`, and SMARTS `reactive_alerts`.
- Classifying grafted polymer layers into `mushroom`, `transition`, or `brush` conformations from grafting density (`grafting_density_per_nm2`) and Flory radius (`R_F`).
- Quantifying how far a shorter co-grafted targeting peptide is recessed beneath a taller polymer spacer (`burial_ratio`, `accessible_fraction`).
- Calculating total, polar/apolar, and sterically accessible reactive solvent-accessible surface area (`rSASA`) in `A^2` and `nm^2`.
- Estimating Henderson-Hasselbalch net molecular charge at physiological (`pH 7.4`) and endosomal/lysosomal (`pH 5.0`) conditions.

## Bound MCP Tool

- **Tool:** `analyze_ligand_sterics` (validates a `LigandSpec` payload and calls `analyze_ligand_spec`, returning conformer descriptors, Flory regime classification, and `pH 7.4`/`5.0` charge estimates)
- **Backing module:** `nanotox_workbench.ligands.sterics`
- **Python module functions (including Python-only helpers for co-grafted burial and reactive SASA):**
  - `analyze_ligand_spec(ligand, *, n_conformers=10, seed=42, transition_tolerance=0.15) -> LigandSpecAnalysisResult` *(invoked by MCP tool)*
  - `analyze_ligand_conformers(smiles, n_conformers=10, seed=42) -> ConformerAnalysisResult`
  - `classify_flory_regime(grafting_density_per_nm2, *, flory_radius_nm=None, monomer_length_nm=None, degree_of_polymerization=None, flory_exponent=0.6, transition_tolerance=0.15) -> FloryRegimeResult`
  - `charge_estimate(smiles, ph=7.4) -> ChargeEstimateResult`
  - `compute_steric_burial(target_reach_nm, brush_height_nm, brush_grafting_density_per_nm2, *, brush_flory_radius_nm=None, transition_tolerance=0.15) -> StericBurialResult` *(Python API only)*
  - `compute_reactive_sasa(smiles, *, n_conformers=5, seed=42, accessible_fraction=1.0, probe_radius_a=1.4, reactive_smarts=None) -> ReactiveSASAResult` *(Python API only)*

### Implemented Methods and Equations

- **Conformer ensemble:** single-threaded `ETKDGv3` embedding with fixed `seed` (default `42`, retrying with `useRandomCoords=True` if distance-geometry embedding yields zero conformers), minimized with `MMFF94s` and falling back to `UFF` when `MMFF94s` lacks atom-type parameters. `end_to_end_distance_nm` measures the per-conformer maximum pairwise heavy-atom distance; `excluded_footprint_nm2 = pi * mean(radius_of_gyration_nm)^2`.
- **de Gennes / Flory scaling (`classify_flory_regime`):**
  - Mean anchor spacing: `D = grafting_density_per_nm2^(-1/2)`.
  - Flory radius: supplied directly as `flory_radius_nm` or evaluated as `R_F = monomer_length_nm * degree_of_polymerization^flory_exponent` (default `flory_exponent = 0.6`).
  - Regime boundaries relative to `transition_band = [1 - tol, 1 + tol]` (default `[0.85, 1.15]`): `D / R_F > 1 + tol` -> `mushroom`; within band -> `transition`; `D / R_F < 1 - tol` -> `brush`.
  - Layer height estimate: `H = R_F * (R_F / D)^((1 - nu) / nu)` for `D < R_F`, and `H = R_F` otherwise.
- **Co-grafted steric burial (`compute_steric_burial`):**
  - `recess_depth_nm = max(0, H - target_reach_nm)`
  - `surface_coverage_fraction = min(1, (R_F / D)^2)`
  - `burial_ratio = clamp((recess_depth_nm / H) * surface_coverage_fraction, 0, 1)`
  - `accessible_fraction = 1 - burial_ratio`
- **Reactive SASA (`compute_reactive_sasa`):** evaluates `rdFreeSASA.CalcSASA` on the lowest-energy conformer (`probe_radius_a = 1.4` Angstrom, periodic-table van der Waals radii). Unless custom `reactive_smarts` patterns are supplied, reactive atoms default to N, O, Si, P, S, and their attached hydrogens, yielding `accessible_reactive_sasa_nm2 = reactive_atom_sasa_nm2 * accessible_fraction`.
- **pH-dependent charge (`charge_estimate`, method `smarts_henderson_hasselbalch_v1`):** applies a priority-ordered, non-overlapping SMARTS pKa table with `q = -1 / (1 + 10^(pKa - pH))` for acidic sites and `q = +1 / (1 + 10^(pH - pKa))` for basic sites, summed with permanent formal charges.
- **Provenance:** all outputs carry `provenance_badge = ProvenanceBadge.MECHANISTIC_MODEL`, reflecting conformer geometry and heuristic SMARTS titration rather than experimental titration or calorimetry.

## Failure Modes and Validation Guards

`nanotox_workbench.ligands.sterics` reports quantitative steric and chemical diagnostics directly on its result models and raises `ValueError` on invalid physical inputs:

- **Brush burial of co-grafted targeting moieties (`burial_ratio > 0`, `accessible_fraction < 1`):** Increasing polymer molecular weight or grafting density drives the spacer into `FloryRegime.BRUSH` and extends `estimated_brush_height_nm`. Any co-grafted ligand with `target_reach_nm < brush_height_nm` becomes recessed (`recess_depth_nm > 0`), lowering its `accessible_reactive_sasa_nm2`.
- **Reactive or chelating SMARTS alerts (`ConformerAnalysisResult.reactive_alerts`):** Flags functional motifs that coordinate metal surfaces or react covalently (`thiol`, `silane`, `catechol`, `primary_amine`, `carboxylic_acid`, `guanidine`, `phosphonate`, `aldehyde`, `michael_acceptor`).
- **Force-field fallback or non-convergence (`force_field == "UFF"`, `mean_energy_kcal_mol is None`):** Signals that `MMFF94s` lacked parameters (as with trialkoxysilanes) or that minimization did not converge within `maxIters=500`.
- **pH protonation shift (`charge_ph_74` vs. `charge_ph_50`):** Tracks net charge sign or magnitude shifts between blood (`pH 7.4`) and lysosomal (`pH 5.0`) conditions; note in reports that values come from the offline `smarts_henderson_hasselbalch_v1` pKa table.
- **Input validation (`ValueError`):** Rejects empty or invalid SMILES, `n_conformers < 1`, failed `ETKDGv3` embedding, supplying both or neither of `flory_radius_nm` and `(monomer_length_nm, degree_of_polymerization)`, `flory_exponent` outside `(0, 1]`, `transition_tolerance` outside `[0, 1)`, `accessible_fraction` outside `[0, 1]`, `ph` outside `[0, 14]`, or malformed `reactive_smarts`.

## Worked-Procedure Checklist

1. Confirm canonical SMILES strings and grafting densities (`chains/nm^2`) for both the primary polymer spacer and any co-grafted functional ligand.
2. Call `analyze_ligand_sterics` with a fixed `seed` (default `42`) to compute conformer spans (`end_to_end_distance_nm`), `radius_of_gyration_nm`, `cone_angle_deg`, `excluded_footprint_nm2`, `force_field`, Flory regime metrics, `charge_ph_74`/`charge_ph_50`, and `reactive_alerts`.
3. Record `D`, `R_F`, `ratio_d_over_rf`, `regime`, and `estimated_brush_height_nm` for the spacer layer (or sweep grafting density in Python via `classify_flory_regime`).
4. For mixed coatings (such as a targeting peptide co-grafted with PEG), evaluate `compute_steric_burial` in Python using `target_reach_nm`, `brush_height_nm`, and `brush_grafting_density_per_nm2` to obtain `burial_ratio` and `accessible_fraction`.
5. Pass `accessible_fraction` to `compute_reactive_sasa` in Python when reporting `accessible_reactive_sasa_nm2`, and preserve the `mechanistic_model` provenance badge across all reported descriptors.
