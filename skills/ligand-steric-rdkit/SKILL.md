---
name: ligand-steric-rdkit
description: Run deterministic RDKit ETKDGv3/MMFF94s conformer ensembles, de Gennes/Flory grafting regime classification, co-grafted steric burial, reactive SASA, and pH 7.4/5.0 charge estimates via analyze_ligand_sterics.
license: Apache-2.0
---

# Ligand Conformer, Flory Regime, and Steric Hindrance Analysis

## When to Use

Use this skill when analysing nanoparticle surface coatings, anchors, polymer spacers, or bio-functional ligands from SMILES or `LigandSpec` records:

- Generating deterministic 3D conformer ensembles (`ETKDGv3` + `MMFF94s`/`UFF`) and 2D physicochemical descriptors (`molecular_weight_da`, `logp`, `tpsa_a2`, `hbd`, `hba`, `rotatable_bonds`, `formal_charge`, `heavy_atom_count`), steric `cone_angle_deg`, `excluded_footprint_nm2`, and SMARTS `reactive_alerts`.
- Classifying grafted polymer chains into `mushroom`, `transition`, or `brush` conformations from grafting density (`grafting_density_per_nm2`) and Flory radius (`R_F`).
- Estimating whether a shorter co-grafted targeting ligand is sterically buried beneath a taller polymer brush (`burial_ratio`, `accessible_fraction`).
- Computing total, polar/apolar, and sterically accessible reactive solvent-accessible surface area (`rSASA`) in `A^2` and `nm^2`.
- Estimating Henderson-Hasselbalch net molecular charge across physiological (`pH 7.4`) and endosomal/lysosomal (`pH 5.0`) conditions.

## Bound MCP Tool

- **Tool:** `analyze_ligand_sterics`
- **Backing module:** `nanotox_workbench.ligands.sterics`
- **Core functions and types:**
  - `analyze_ligand_conformers(smiles, n_conformers=10, seed=42) -> ConformerAnalysisResult`
  - `classify_flory_regime(grafting_density_per_nm2, *, flory_radius_nm=None, monomer_length_nm=None, degree_of_polymerization=None, flory_exponent=0.6, transition_tolerance=0.15) -> FloryRegimeResult`
  - `compute_steric_burial(target_reach_nm, brush_height_nm, brush_grafting_density_per_nm2, *, brush_flory_radius_nm=None, transition_tolerance=0.15) -> StericBurialResult`
  - `compute_reactive_sasa(smiles, *, n_conformers=5, seed=42, accessible_fraction=1.0, probe_radius_a=1.4, reactive_smarts=None) -> ReactiveSASAResult`
  - `charge_estimate(smiles, ph=7.4) -> ChargeEstimateResult`
  - `analyze_ligand_spec(ligand, *, n_conformers=10, seed=42, transition_tolerance=0.15) -> LigandSpecAnalysisResult`

### Implemented Methods and Equations

- **Deterministic conformer ensemble:** single-threaded `ETKDGv3` with fixed `seed` (default `42`; retries with `useRandomCoords=True` if standard embedding returns no conformers), optimized via `MMFF94s` (fallback to `UFF` if MMFF94s parameters are unavailable). `end_to_end_distance_nm` is the per-conformer maximum pairwise heavy-atom distance; `excluded_footprint_nm2 = pi * mean(radius_of_gyration_nm)^2`.
- **de Gennes / Flory scaling (`classify_flory_regime`):**
  - Anchor spacing: `D = grafting_density_per_nm2^(-1/2)`.
  - Flory radius: supplied directly as `flory_radius_nm` or computed as `R_F = monomer_length_nm * degree_of_polymerization^flory_exponent` (default `flory_exponent = 0.6`).
  - Regime against `transition_band = [1 - tol, 1 + tol]` (default `[0.85, 1.15]`): `D / R_F > 1 + tol` -> `mushroom`; inside band -> `transition`; `D / R_F < 1 - tol` -> `brush`.
  - Estimated height: `H = R_F * (R_F / D)^((1 - nu) / nu)` when `D < R_F`, else `H = R_F`.
- **Steric burial (`compute_steric_burial`):**
  - `recess_depth_nm = max(0, H - target_reach_nm)`
  - `surface_coverage_fraction = min(1, (R_F / D)^2)`
  - `burial_ratio = clamp((recess_depth_nm / H) * surface_coverage_fraction, 0, 1)`
  - `accessible_fraction = 1 - burial_ratio`
- **Reactive SASA (`compute_reactive_sasa`):** `rdFreeSASA.CalcSASA` on the lowest-energy conformer (`probe_radius_a = 1.4` Angstrom, periodic-table van der Waals radii); default reactive atoms are N, O, Si, P, S and their directly bonded hydrogens unless custom `reactive_smarts` are provided. `accessible_reactive_sasa_nm2 = reactive_atom_sasa_nm2 * accessible_fraction`.
- **Offline pH charge (`charge_estimate`, method `smarts_henderson_hasselbalch_v1`):** priority-ordered non-overlapping SMARTS pKa table applying `q = -1 / (1 + 10^(pKa - pH))` for acids and `q = +1 / (1 + 10^(pH - pKa))` for bases, plus preserved non-ionisable formal charges.
- **Provenance:** every result model returns `provenance_badge = ProvenanceBadge.MECHANISTIC_MODEL`, since all values come from conformer geometry and the offline pKa table rather than measurement.

## VerificationCheck Failure Modes and Guardrails

`nanotox_workbench.ligands.sterics` does not emit standalone `VerificationCheck` (`check_name`) objects directly; instead, `analyze_ligand_sterics` surfaces mechanistic steric/chemical risk flags and `ValueError` validation guards:

- **Brush burial of co-grafted targeting ligands (`burial_ratio > 0`, `accessible_fraction < 1`):** Higher polymer MW or grafting density pushes the layer into `FloryRegime.BRUSH` and increases `estimated_brush_height_nm`; a shorter co-grafted ligand (`target_reach_nm < brush_height_nm`) becomes recessed (`recess_depth_nm > 0`) and reduces `accessible_reactive_sasa_nm2`.
- **Reactive SMARTS alerts (`ConformerAnalysisResult.reactive_alerts`):** Flags matched reactive or chelating motifs (`thiol`, `silane`, `catechol`, `primary_amine`, `carboxylic_acid`, `guanidine`, `phosphonate`, `aldehyde`, `michael_acceptor`).
- **Force-field fallback and convergence (`force_field == "UFF"`, `mean_energy_kcal_mol is None`):** Indicates `MMFF94s` lacked parameters for the molecule (for example organosilanes) or optimization did not converge within `maxIters=500`.
- **pH protonation shift (`charge_ph_74` vs `charge_ph_50`):** Surfaces charge sign or magnitude shifts between physiological (`pH 7.4`) and endosomal/lysosomal (`pH 5.0`) environments; report that estimates come from the offline SMARTS Henderson-Hasselbalch table (`smarts_henderson_hasselbalch_v1`).
- **Input and embedding rejections (`ValueError`):** Empty or unparseable SMILES, `n_conformers < 1`, failed `ETKDGv3` embedding, providing both or neither of `flory_radius_nm` and `(monomer_length_nm, degree_of_polymerization)`, `flory_exponent` outside `(0, 1]`, `transition_tolerance` outside `[0, 1)`, `accessible_fraction` outside `[0, 1]`, `ph` outside `[0, 14]`, or invalid `reactive_smarts`.

## Worked-Procedure Checklist

1. Validate canonical ligand SMILES and grafting densities (`chains/nm^2`) for both background polymer spacers and any co-grafted targeting ligands.
2. Call `analyze_ligand_sterics` with a fixed `seed` (default `42`) to obtain conformer spans (`end_to_end_distance_nm`), `radius_of_gyration_nm`, `cone_angle_deg`, `excluded_footprint_nm2`, `force_field`, and `reactive_alerts`.
3. Classify the polymer spacer with `classify_flory_regime` using either `flory_radius_nm` or `(monomer_length_nm, degree_of_polymerization)` and record `D`, `R_F`, `ratio_d_over_rf`, `regime`, and `estimated_brush_height_nm`.
4. For co-grafted constructs (e.g., targeting peptide alongside PEG), run `compute_steric_burial` with `target_reach_nm`, `brush_height_nm`, and `brush_grafting_density_per_nm2` to quantify `burial_ratio` and `accessible_fraction`.
5. Pass `accessible_fraction` into `compute_reactive_sasa` to report `accessible_reactive_sasa_nm2`, and compare `charge_estimate` at `pH 7.4` and `pH 5.0`, retaining the `mechanistic_model` provenance badge on all outputs.
