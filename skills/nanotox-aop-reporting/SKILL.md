---
name: nanotox-aop-reporting
description: Run XPS/FTIR surface and VSM magnetometry QC via qc_xps_ftir and qc_vsm_magnetometry, aggregate provenance-badged toxicity scorecards via generate_toxicity_scorecard, and generate OECD AOP reports via generate_oecd_aop_report.
license: Apache-2.0
---

# Surface/Magnetic QC, Provenance-Badged Scorecards, and AOP Reporting

## When to Use

Use this skill when validating surface-spectroscopy (`XPSRecord`, `FTIRRecord`) or magnetometry (`VSMRecord`) data, assembling nanotoxicity endpoint scorecards, or generating an adverse outcome pathway report (`AOPGraph`, OECD framework):

- Auditing XPS adventitious C 1s charge calibration (`284.8 eV`), Beer-Lambert core-shell attenuation/patchy coverage, and magnetite `Fe2+/Fe3+` surface oxidation state, alongside FTIR free-vs-bound ligand wavenumber shifts (`ATR` vs `KBr`).
- Auditing VSM hysteresis loops (`Ms`, `Mr`, `Hc`) for superparamagnetic regime consistency and core-mass dilution of non-magnetic `SiO2` or `Au` shells on `Fe3O4` cores.
- Aggregating geometry, ligand sterics, characterization QC, MVA/AD, and corona outputs into a six-endpoint `EndpointScorecard` with mandatory `ProvenanceBadge` tags and strict OOD/critical-QC refusal guardrails.
- Mapping molecular initiating events (MIEs) through key events (KEs) to adverse outcomes (AOs) in an `AOPGraph` report. The graph follows the OECD AOP framework's structure; it is not an OECD-endorsed assessment and cites no AOP-Wiki identifiers.

## Bound MCP Tools

- **Tool:** `qc_xps_ftir`
  - **Backing modules:** `nanotox_workbench.schemas.surface_spectroscopy` (`XPSRecord`, `FTIRRecord`, `FTIRMode`) and `nanotox_workbench.characterization.xps_ftir`
  - **Core functions:** `beer_lambert_overlayer_thickness_nm`, `check_xps_c1s_calibration`, `check_xps_shell_attenuation`, `check_xps_fe_oxidation_ratio`, `check_ftir_ligand_binding` (each returning a structured `VerificationCheck`).
- **Tool:** `qc_vsm_magnetometry`
  - **Backing modules:** `nanotox_workbench.schemas.magnetometry` (`VSMRecord`, `MassNormalizationBasis`) and `nanotox_workbench.characterization.vsm`
  - **Core functions:** `analyze_vsm_hysteresis(record, ...) -> VSMHysteresisAnalysis`, `core_mass_fraction(core_diameter_nm, shell_thickness_nm, shell_material, ...) -> float`, `check_vsm_core_mass_dilution(record, *, core_diameter_nm, shell_thickness_nm, shell_material, ...) -> VerificationCheck`.
- **Tool:** `generate_toxicity_scorecard`
  - **Backing module:** `nanotox_workbench.toxicity.scorecard`
  - **Core function and types:** `build_endpoint_scorecard(...) -> EndpointScorecard` covering `fenton_ros_risk`, `cytotoxicity`, `membrane_disruption`, `corona_immune_activation`, `colloidal_aggregation_risk`, and `hyperthermia_safety`, with `ScorecardMetric`, `EndpointAssessment`, `RiskLevel`, and `SafetyVerdict` (`low_concern`, `moderate_concern`, `high_concern`, `insufficient_data`, `refused`).
- **Tool:** `generate_oecd_aop_report`
  - **Backing modules:** `nanotox_workbench.schemas.aop` (`AOPGraph`, `AOPNode`, `AOPEdge`, `AOPStage`) and `nanotox_workbench.toxicity.aop`
  - **Core functions:** `build_oecd_aop_graph(*, scorecard=None, sample_id=None, applicability_domain=None, qc_checks=None, out_of_domain=False, refusal_reason=None) -> AOPGraph`, `render_aop_markdown(graph) -> str`, `render_aop_mermaid(graph) -> str` mapping five pathways (`fenton_ros_cytotoxicity`, `lysosomal_inflammation`, `corona_immunotoxicity`, `colloidal_aggregation`, and always-`not_modeled` `hyperthermia_safety`) across `MIE`, `KE`, and `AO` stages without citing unverified AOP-Wiki IDs.

### Implemented Methods and Equations

- **XPS attenuation and stoichiometry:** `t_XPS = -lambda * cos(theta) * ln(I / I0)` with sampling depth `3 * lambda * cos(theta)` (`5%` consistency tolerance when `imfp_nm` is supplied), patchy-shell coverage `f = (1 - I / I0) / (1 - exp(-t_ref / (lambda * cos(theta))))`, adventitious C 1s charge reference pinned at `284.8 eV`, and stoichiometric magnetite `Fe2+/Fe3+ = 0.5`.
- **FTIR bound-vs-free ligand shift:** `Delta_nu = nu_bound - nu_free` tested against `max(min_shift_cm1, 2 * resolution_cm1)` plus `5.0 cm^-1` when `free_ligand_reference_mode` differs from `mode` or is unstated; `KBr` bands are screened against the adsorbed-water bend window (`1590-1670 cm^-1`).
- **VSM core-mass dilution:** `w_core = rho_c * r_c^3 / (rho_c * r_c^3 + rho_s * (r_t^3 - r_c^3))` (`Fe3O4 = 5.18`, `SiO2 = 2.20`, `Au = 19.32 g/cm^3`), expected total-mass saturation magnetization `Ms_total = w_core * Ms_core_ref` (`92 emu/g` at `T >= 250 K`, `98 emu/g` at `T < 250 K`, valid on `[1, 858) K`), and Stoner-Wohlfarth random-ensemble upper bound `Mr/Ms <= 0.866`.
- **Provenance and hyperthermia policy:** Report the `ProvenanceBadge` of every `ScorecardMetric` and `AOPGraph` evidence entry (`measured`, `mechanistic_model`, `calibrated_ml`, `out_of_domain`, `not_modeled`, `unavailable`); `not_modeled` and `unavailable` metrics set `value = None` rather than zero. Magnetic hyperthermia `SAR` (`W/g`) and `CEM43` (`min`) are **not modelled** by the workbench and are reported as `not_modeled` with `status_note = "requires_hyperthermia_data"` unless measured hyperthermia inputs are explicitly provided.

## VerificationCheck Failure Modes

Review every emitted `VerificationCheck` before making any toxicity, mechanistic AOP, or safety claim:

1. **`xps_c1s_calibration`** (`pass` | `warn` | `fail`): `WARN` for `|drift| > 0.1 eV` and `FAIL` for `|drift| > 0.5 eV` from `284.8 eV`; uncorrected charging invalidates Fe oxidation-state and bonding assignments.
2. **`xps_shell_attenuation`** (`pass` | `warn` | `fail`): `FAIL` when `I/I0 >= 1` or estimated coverage `f < 0.5`; `WARN` when `t_XPS` lies outside `+/-30%` of `reference_shell_thickness_nm` (patchy/pinhole exposure or excess overlayer).
3. **`xps_fe_oxidation_ratio`** (`pass` | `warn`): `WARN` when `|Fe2+/Fe3+ - 0.5| > 0.1`, flagging surface oxidation toward maghemite (`gamma-Fe2O3`) or a reduced surface that alters Fenton redox reactivity.
4. **`ftir_ligand_binding`** (`pass` | `warn`): `WARN` when `|nu_bound - nu_free|` falls below the resolution/mode-adjusted threshold (unbound/physisorbed ligand) or a `KBr` band overlaps `1590-1670 cm^-1`.
5. **`vsm_hysteresis_regime`** (`pass` | `warn`): `WARN` on mixed `Mr/Ms <= 0.05` vs `Hc <= 20 Oe` superparamagnetic indicators, `Mr/Ms > 0.866`, or `max_field_T < 1.0 T` (unsaturated loop biasing `Ms`).
6. **`vsm_core_mass_dilution`** (`pass` | `warn` | `fail`): `FAIL` when `Ms_total / (w_core * Ms_core_ref) > 1.10` (unphysical; typically core-mass normalization mislabelled as `total_np_mass`); `WARN` when ratio `< 0.50` or `T` lies outside `[1, 858) K`.
7. **`scorecard_verdict_guardrail`** (`pass` | `warn` | `fail`): `FAIL` issuing `SafetyVerdict.REFUSED` (`unqualified_verdict_allowed = False`) whenever Applicability Domain fails (`applicability_domain_hotelling_t2` FAIL, `n_ood > 0`, or `ProvenanceBadge.OUT_OF_DOMAIN`) or any critical upstream `VerificationCheck` has status `FAIL`; `WARN` with `SafetyVerdict.INSUFFICIENT_DATA` when no qualified modalities exist.
8. **`aop_ood_refusal_guardrail`** (`pass` | `warn`): `WARN` with `AOPGraph.out_of_domain = True` and `refused = True` when inputs fall outside the applicability domain, downgrading mechanistic/ML `AOPNode` and `AOPEdge` entries to `ProvenanceBadge.OUT_OF_DOMAIN` with `value = None` and suppressing confident causal claims.

### Schema and Refusal Guards

- `XPSRecord` pins `c1s_reference_eV == 284.8 eV`, requires binding energies below `photon_energy_eV`, and verifies `sampling_depth_nm` against `3 * imfp_nm * cos(emission_angle_deg)`. `FTIRRecord` requires both bands inside `[wavenumber_min_cm1, wavenumber_max_cm1]` and restricts `atr_crystal` to `ATR` mode. `VSMRecord` enforces `Mr_emu_per_g <= Ms_emu_per_g` and `Hc_Oe <= max_field_T * 10000`.
- **OOD refusal:** Whenever `verdict == SafetyVerdict.REFUSED`, `AOPGraph.refused` is `True`, or any endpoint/node carries `ProvenanceBadge.OUT_OF_DOMAIN`, refuse an unqualified safety verdict or causal AOP claim and list all `refusal_reasons` / `refusal_reason`. `AOPNode` and `AOPEdge` reject non-`None` numeric values/weights on `not_modeled` or `unavailable` entries.

## Worked-Procedure Checklist

1. Validate surface-spectroscopy (`XPSRecord`, `FTIRRecord`) and magnetometry (`VSMRecord`) payloads, including explicit `data_origin` and `mass_normalization_basis` (`total_np_mass` vs `magnetic_core_mass`).
2. Call `qc_xps_ftir` and `qc_vsm_magnetometry` and inspect all emitted `VerificationCheck` statuses (`xps_c1s_calibration`, `xps_shell_attenuation`, `xps_fe_oxidation_ratio`, `ftir_ligand_binding`, `vsm_hysteresis_regime`, `vsm_core_mass_dilution`); resolve any `fail` before continuing.
3. Call `generate_toxicity_scorecard` passing all available upstream geometry, steric, characterization QC (including XPS/FTIR/VSM checks), MVA/AD, and corona results without filling missing modalities with zeros.
4. Display the `ProvenanceBadge` of every reported metric and endpoint, review `scorecard_verdict_guardrail` and all upstream `VerificationCheck` entries, and enforce OOD refusal whenever `verdict == "refused"` or `unqualified_verdict_allowed` is `False`.
5. Call `generate_oecd_aop_report` to build the `AOPGraph` (and Markdown/Mermaid renderings), review `aop_ood_refusal_guardrail`, and retain per-node/edge `ProvenanceBadge` labels and refusal warnings without inventing AOP-Wiki IDs.
6. Explicitly report `hyperthermia_safety` (`SAR`, `CEM43`) as `not_modeled` (`requires_hyperthermia_data`) unless measured hyperthermia inputs are provided, and never infer thermal dose from VSM `Ms` alone.
