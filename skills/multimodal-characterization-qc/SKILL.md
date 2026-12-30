---
name: multimodal-characterization-qc
description: Validate v0.1 FAIR characterization bundles (DLS/zeta, TEM, XRD, bioassay) and run deterministic Bragg wavelength, DLS-vs-TEM, and optical interference VerificationChecks via qc_characterization_bundle.
license: Apache-2.0
---

# Multimodal Characterization Quality Control and FAIR Bundle I/O

## When to Use

Use this skill when validating nanoparticle characterization records, or FAIR Parquet + `manifest.jsonld` bundles, across the v0.1 core modalities (`DLSZetaRecord`, `TEMRecord`, `XRDRecord`, `BioassayRecord`), including:

- Checking observed XRD `2-theta` peak positions against the declared X-ray source (`co_kalpha` vs `cu_kalpha`) via Bragg `d`-spacing back-calculation before phase matching or crystallite-size analysis.
- Auditing discrepancies between DLS hydrodynamic diameter (`Dh_nm`) and dry TEM core-plus-shell diameter (`d_TEM_nm + 2 * shell_thickness_nm`) before using diameters in downstream modeling.
- Auditing whether colorimetric (`MTT`, `LDH`, `hemolysis`) or fluorescent (`DCFH-DA`) bioassays include required cell-free nanoparticle optical interference controls.
- Writing or reading SHA-256-verified FAIR characterization bundles (`CharacterizationBundle`) with strict `DataOrigin` enforcement.

## Bound MCP Tool

- **Tool:** `qc_characterization_bundle`
- **Backing module:** `nanotox_workbench.characterization.qc`
- **Core functions and constants:**
  - `bragg_d_spacing_angstrom(two_theta_deg, wavelength_angstrom) -> float`
  - `bragg_two_theta_deg(d_spacing_angstrom, wavelength_angstrom) -> float`
  - `check_xrd_wavelength_consistency(observed_two_theta_deg, declared_source, reference_d_spacing_angstrom=MAGNETITE_FE3O4_311_D_ANGSTROM, *, tolerance_angstrom=0.05, reference_label="Fe3O4 (311) COD:9007644") -> VerificationCheck`
  - `check_dls_vs_tem_delta(dls_record, tem_record, *, max_delta_nm=20.0, max_ratio=1.5) -> VerificationCheck`
  - `check_bioassay_interference(record, *, has_absorbance_control=False, has_fluorescence_control=False) -> VerificationCheck`
  - `write_fair_bundle(bundle, bundle_dir, *, in_unit_test=False) -> Path`
  - `read_fair_bundle(bundle_dir, *, in_unit_test=False) -> CharacterizationBundle`
  - Reference constants: `XRD_WAVELENGTH_ANGSTROM` (`co_kalpha = 1.78897` Angstrom, `cu_kalpha = 1.5406` Angstrom), `MAGNETITE_FE3O4_A_ANGSTROM = 8.3941` Angstrom, `MAGNETITE_FE3O4_311_D_ANGSTROM = 8.3941 / sqrt(11)` Angstrom (~`2.5309` Angstrom).

### Implemented Equations

- **Bragg interplanar spacing:** `d = lambda / (2 * sin(radians(two_theta_deg) / 2))` (Angstrom), inverse `two_theta_deg = 2 * degrees(asin(lambda / (2 * d)))`.
- **Dry TEM total diameter and DLS delta:** `d_tem_total = d_TEM_nm + 2 * (shell_thickness_nm or 0.0)`, `delta_nm = Dh_nm - d_tem_total`, `ratio = Dh_nm / d_tem_total`.

## VerificationCheck Failure Modes

`qc_characterization_bundle` surfaces the following exact `VerificationCheck` `check_name` values emitted by `nanotox_workbench.characterization.qc`:

1. **`xrd_wavelength_consistency`** (`status`: `pass` | `fail`)
   - **Mechanism:** Back-calculates `d_obs` from `observed_two_theta_deg` and `XRD_WAVELENGTH_ANGSTROM[declared_source]` and compares against `reference_d_spacing_angstrom`.
   - **Trigger condition:** `|d_obs - d_ref| > tolerance_angstrom` (default `DEFAULT_XRD_D_TOLERANCE_ANGSTROM = 0.05` Angstrom).
   - **Failure mode surfaced:** Confusing `co_kalpha` (`1.78897` Angstrom) with `cu_kalpha` (`1.5406` Angstrom) shifts `Fe3O4 (311)` by ~`6 deg` `2-theta` (~`41.4 deg` vs ~`35.4 deg`), invalidating `d`-spacings, phase assignments, and Scherrer crystallite sizes. On `fail`, the check tests alternate sources in `XRD_WAVELENGTH_ANGSTROM` and reports any matching source in `measured_vs_threshold`.
2. **`dls_vs_tem_delta`** (`status`: `pass` | `warn`)
   - **Mechanism:** Compares DLS `Dh_nm` against dry `d_tem_total = d_TEM_nm + 2 * (shell_thickness_nm or 0.0)` by both absolute difference and ratio.
   - **Trigger condition:** `delta_nm > max_delta_nm` (default `DEFAULT_DLS_TEM_MAX_DELTA_NM = 20.0` nm), `ratio > max_ratio` (default `DEFAULT_DLS_TEM_MAX_RATIO = 1.5`), or `delta_nm < 0.0` (`Dh_nm < d_tem_total`).
   - **Failure mode surfaced:** A large excess `D_h` indicates a thick hydration layer, corona swelling, or aggregation. `D_h` is then not a dry core size and must not be used in SA/V or shell-dilution calculations. `D_h < d_tem_total` indicates a shape or sampling anomaly.
3. **`bioassay_interference`** (`status`: `pass` | `warn`)
   - **Mechanism:** Checks assay readout modality against supplied cell-free optical control flags (`COLORIMETRIC_ASSAYS`: `MTT`, `LDH`, `hemolysis`; `FLUORESCENT_ASSAYS`: `DCFH-DA`; bioluminescent `ATP` requires no optical control).
   - **Trigger condition:** `WARN` when a colorimetric assay has `has_absorbance_control=False` or `DCFH-DA` has `has_fluorescence_control=False`.
   - **Failure mode surfaced:** Nanoparticle light absorption, scattering, or fluorescence quenching biases raw viability/ROS readouts when cell-free interference controls are missing.

### Schema and FAIR Bundle Integrity Guards

- `XRDRecord` requires explicit `radiation_source` (`co_kalpha` or `cu_kalpha`), rejects a conflicting `wavelength_angstrom`, and enforces `two_theta_min_deg < two_theta_max_deg`.
- `BioassayRecord` requires non-empty `replicate_group_id` to preserve replicate grouping for downstream validation splits.
- `write_fair_bundle` and `read_fair_bundle` enforce `assert_origin_allowed` (rejecting `unit_test_synthetic` outside unit tests), require matching `data_origin` across bundle and records, block unsafe paths or unknown modality tables, and verify every Parquet table against its `sha256` digest in `manifest.jsonld`.

## Worked-Procedure Checklist

1. Validate modality records against the v0.1 schemas (`DLSZetaRecord`, `TEMRecord`, `XRDRecord`, `BioassayRecord`), confirming explicit `radiation_source`, non-empty `replicate_group_id`, and valid `data_origin`.
2. Call `qc_characterization_bundle` on the bundle or modality records (or load an existing bundle directory via `read_fair_bundle` so Parquet SHA-256 checksums are verified).
3. Inspect `xrd_wavelength_consistency`: if `fail`, halt phase matching and resolve the `co_kalpha` vs `cu_kalpha` mismatch (checking any alternate-source match noted in `measured_vs_threshold`).
4. Inspect `dls_vs_tem_delta`: if `warn`, do not substitute `Dh_nm` for dry core/shell dimensions and record suspected aggregation, corona swelling, or sampling bias.
5. Inspect `bioassay_interference`: if `warn`, flag affected `MTT`, `LDH`, `hemolysis`, or `DCFH-DA` endpoints as lacking cell-free optical interference controls.
6. Persist the validated records together with emitted `qc_checks` via `write_fair_bundle` so downstream analyses consume checksummed Parquet tables and `manifest.jsonld`.
