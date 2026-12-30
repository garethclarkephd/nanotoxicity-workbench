---
name: multimodal-characterization-qc
description: Validate v0.1 FAIR characterization bundles (DLS/zeta, TEM, XRD, bioassay) and run deterministic Bragg wavelength, DLS-vs-TEM, and optical interference VerificationChecks via qc_characterization_bundle.
license: Apache-2.0
---

# Multimodal Characterization Quality Control and FAIR Bundle I/O

## When to Use

Apply this skill when checking nanoparticle characterization records—or reading and writing FAIR Parquet + `manifest.jsonld` bundles—across the four `v0.1` core modalities (`DLSZetaRecord`, `TEMRecord`, `XRDRecord`, `BioassayRecord`):

- Verifying observed XRD `2-theta` peak positions against the declared X-ray anode (`co_kalpha` vs. `cu_kalpha`) by Bragg `d`-spacing back-calculation prior to phase indexing or Scherrer analysis.
- Comparing DLS hydrodynamic diameter (`Dh_nm`) against dry TEM total diameter (`d_TEM_nm + 2 * shell_thickness_nm`) before passing size metrics into geometric or magnetic models.
- Checking whether colorimetric (`MTT`, `LDH`, `hemolysis`) or fluorescent (`DCFH-DA`) bioassays include cell-free nanoparticle optical-interference controls.
- Reading or writing SHA-256-checksummed `CharacterizationBundle` directories in Python with enforced `DataOrigin` rules.

## Bound MCP Tool

- **Tool:** `qc_characterization_bundle` (runs `check_xrd_wavelength_consistency`, `check_dls_vs_tem_delta`, and `check_bioassay_interference` for whichever modality inputs are supplied, listing omitted checks in `skipped`)
- **Backing module:** `nanotox_workbench.characterization.qc`
- **Core functions and constants (including Python-only FAIR bundle I/O helpers):**
  - `check_xrd_wavelength_consistency(observed_two_theta_deg, declared_source, reference_d_spacing_angstrom=MAGNETITE_FE3O4_311_D_ANGSTROM, *, tolerance_angstrom=0.05, reference_label="Fe3O4 (311) COD:9007644") -> VerificationCheck`
  - `check_dls_vs_tem_delta(dls_record, tem_record, *, max_delta_nm=20.0, max_ratio=1.5) -> VerificationCheck`
  - `check_bioassay_interference(record, *, has_absorbance_control=False, has_fluorescence_control=False) -> VerificationCheck`
  - `bragg_d_spacing_angstrom(two_theta_deg, wavelength_angstrom) -> float` *(Python API helper)*
  - `bragg_two_theta_deg(d_spacing_angstrom, wavelength_angstrom) -> float` *(Python API helper)*
  - `write_fair_bundle(bundle, bundle_dir, *, in_unit_test=False) -> Path` *(Python API only)*
  - `read_fair_bundle(bundle_dir, *, in_unit_test=False) -> CharacterizationBundle` *(Python API only)*
  - Reference constants: `XRD_WAVELENGTH_ANGSTROM` (`co_kalpha = 1.78897` Angstrom, `cu_kalpha = 1.5406` Angstrom), `MAGNETITE_FE3O4_A_ANGSTROM = 8.3941` Angstrom, `MAGNETITE_FE3O4_311_D_ANGSTROM = 8.3941 / sqrt(11)` Angstrom (~`2.5309` Angstrom).

### Implemented Equations

- **Bragg interplanar spacing:** `d = lambda / (2 * sin(radians(two_theta_deg) / 2))` (Angstrom), with inverse `two_theta_deg = 2 * degrees(asin(lambda / (2 * d)))`.
- **Dry TEM diameter and DLS discrepancy:** `d_tem_total = d_TEM_nm + 2 * (shell_thickness_nm or 0.0)`, `delta_nm = Dh_nm - d_tem_total`, and `ratio = Dh_nm / d_tem_total`.

## VerificationCheck Failure Modes

`qc_characterization_bundle` emits three `VerificationCheck` diagnostics from `nanotox_workbench.characterization.qc`:

1. **`xrd_wavelength_consistency`** (`status`: `pass` | `fail`)
   - **Mechanism:** Back-calculates `d_obs` from `observed_two_theta_deg` and `XRD_WAVELENGTH_ANGSTROM[declared_source]`, comparing it against `reference_d_spacing_angstrom`.
   - **Trigger condition:** `|d_obs - d_ref| > tolerance_angstrom` (default `DEFAULT_XRD_D_TOLERANCE_ANGSTROM = 0.05` Angstrom).
   - **Diagnostic meaning:** Mixing up `co_kalpha` (`1.78897` Angstrom) and `cu_kalpha` (`1.5406` Angstrom) shifts the `Fe3O4 (311)` reflection by roughly `6 deg` in `2-theta` (~`41.4 deg` vs. ~`35.4 deg`), corrupting `d`-spacings, phase assignments, and Scherrer domain sizes. On `fail`, the check evaluates alternate anodes in `XRD_WAVELENGTH_ANGSTROM` and notes any matching source in `measured_vs_threshold`.
2. **`dls_vs_tem_delta`** (`status`: `pass` | `warn`)
   - **Mechanism:** Compares DLS `Dh_nm` against dry `d_tem_total = d_TEM_nm + 2 * (shell_thickness_nm or 0.0)` by absolute difference and ratio.
   - **Trigger condition:** `delta_nm > max_delta_nm` (default `DEFAULT_DLS_TEM_MAX_DELTA_NM = 20.0` nm), `ratio > max_ratio` (default `DEFAULT_DLS_TEM_MAX_RATIO = 1.5`), or `delta_nm < 0.0` (`Dh_nm < d_tem_total`).
   - **Diagnostic meaning:** Large positive excess in `Dh_nm` points to extended solvation layers, protein-corona adsorption, or colloidal aggregation; `Dh_nm` cannot then be substituted for dry core or shell dimensions in SA/V or VSM dilution formulas. Negative `delta_nm` indicates anisotropy, sampling bias, or mismatched batch records.
3. **`bioassay_interference`** (`status`: `pass` | `warn`)
   - **Mechanism:** Matches the assay optical readout (`COLORIMETRIC_ASSAYS`: `MTT`, `LDH`, `hemolysis`; `FLUORESCENT_ASSAYS`: `DCFH-DA`; bioluminescent `ATP` requires neither) against supplied cell-free control flags.
   - **Trigger condition:** `WARN` when a colorimetric assay specifies `has_absorbance_control=False` or `DCFH-DA` specifies `has_fluorescence_control=False`.
   - **Diagnostic meaning:** Nanoparticle absorbance, light scattering, or inner-filter fluorescence quenching distorts uncorrected cell-viability and ROS measurements unless cell-free particle blanks are subtracted.

### Schema and FAIR Bundle Integrity Guards

- `XRDRecord` requires an explicit `radiation_source` (`co_kalpha` or `cu_kalpha`), rejects inconsistent `wavelength_angstrom` overrides, and enforces `two_theta_min_deg < two_theta_max_deg`.
- `BioassayRecord` requires a non-empty `replicate_group_id` so synthesis-batch grouping survives into downstream cross-validation splits.
- `write_fair_bundle` and `read_fair_bundle` call `assert_origin_allowed` (blocking `unit_test_synthetic` payloads outside unit tests), require consistent `data_origin` across the bundle and its records, reject unsafe paths or unknown table names, and verify every Parquet file against its `sha256` digest in `manifest.jsonld`.

## Worked-Procedure Checklist

1. Validate characterization records against `DLSZetaRecord`, `TEMRecord`, `XRDRecord`, and `BioassayRecord`, confirming explicit `radiation_source`, non-empty `replicate_group_id`, and consistent `data_origin`.
2. Run `qc_characterization_bundle` on the modality inputs (or load an existing bundle in Python with `read_fair_bundle` to verify Parquet SHA-256 digests).
3. Check `xrd_wavelength_consistency`: if `fail`, stop phase indexing and reconcile the declared anode source against any alternate-wavelength match reported in `measured_vs_threshold`.
4. Check `dls_vs_tem_delta`: if `warn`, keep `Dh_nm` separate from dry core/shell geometry calculations and note potential aggregation, solvation swelling, or TEM sampling bias.
5. Check `bioassay_interference`: if `warn`, qualify `MTT`, `LDH`, `hemolysis`, or `DCFH-DA` endpoints as lacking cell-free nanoparticle optical blanks.
6. When persisting bundles from Python, save the validated records and `qc_checks` with `write_fair_bundle` so downstream workflows read checksum-verified Parquet tables and `manifest.jsonld`.
