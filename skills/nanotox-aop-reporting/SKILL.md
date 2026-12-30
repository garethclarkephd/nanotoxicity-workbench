---
name: nanotox-aop-reporting
description: Run XPS/FTIR surface and VSM magnetometry QC via qc_xps_ftir and qc_vsm_magnetometry, aggregate provenance-badged toxicity scorecards via generate_toxicity_scorecard, and generate OECD AOP reports via generate_oecd_aop_report.
license: Apache-2.0
---

# Surface/Magnetic QC, Provenance-Badged Scorecards, and AOP Reporting

## When to Use

Apply this skill when validating surface-spectroscopy (`XPSRecord`, `FTIRRecord`) or magnetometry (`VSMRecord`) measurements, building six-endpoint nanotoxicity scorecards, or rendering an adverse outcome pathway (`AOPGraph`) report:

- Checking XPS adventitious C 1s charge referencing (`284.8 eV`), Beer-Lambert overlayer attenuation and shell coverage, and magnetite `Fe2+/Fe3+` surface stoichiometry alongside FTIR bound-versus-free ligand wavenumber shifts (`ATR` vs. `KBr`).
- Checking VSM hysteresis parameters (`Ms`, `Mr`, `Hc`) for superparamagnetic behavior and non-magnetic `SiO2` or `Au` shell core-mass dilution on `Fe3O4` cores.
- Combining geometry, ligand sterics, characterization QC, MVA/AD, and corona screening results into an `EndpointScorecard` with `ProvenanceBadge` tracking and automatic OOD or critical-QC refusal.
- Connecting molecular initiating events (MIEs), key events (KEs), and adverse outcomes (AOs) in an `AOPGraph` report (JSON, Markdown, and Mermaid). Reports adopt the MIE/KE/AO structure of the OECD AOP framework; they are not endorsed by the OECD and cite only verified AOP-Wiki metadata entries from `data/manifests/aop_wiki_refs.yaml` (`partial` for two pathways, `null` for three; no unverified or fabricated IDs).

## Bound MCP Tools

- **Tool:** `qc_xps_ftir`
  - **Backing modules:** `nanotox_workbench.schemas.surface_spectroscopy` (`XPSRecord`, `FTIRRecord`, `FTIRMode`) and `nanotox_workbench.characterization.xps_ftir`
  - **Core functions:** `beer_lambert_overlayer_thickness_nm`, `check_xps_c1s_calibration`, `check_xps_shell_attenuation`, `check_xps_fe_oxidation_ratio`, and `check_ftir_ligand_binding` (each returning a `VerificationCheck`).
- **Tool:** `qc_vsm_magnetometry`
  - **Backing modules:** `nanotox_workbench.schemas.magnetometry` (`VSMRecord`, `MassNormalizationBasis`) and `nanotox_workbench.characterization.vsm`
  - **Core functions:** `analyze_vsm_hysteresis(record, ...) -> VSMHysteresisAnalysis`, `core_mass_fraction(core_diameter_nm, shell_thickness_nm, shell_material, ...) -> float`, and `check_vsm_core_mass_dilution(record, *, core_diameter_nm, shell_thickness_nm, shell_material, ...) -> VerificationCheck`.
- **Tool:** `generate_toxicity_scorecard`
  - **Backing module:** `nanotox_workbench.toxicity.scorecard`
  - **Core function and types:** `build_endpoint_scorecard(...) -> EndpointScorecard` evaluating `fenton_ros_risk`, `cytotoxicity`, `membrane_disruption`, `corona_immune_activation`, `colloidal_aggregation_risk`, and `hyperthermia_safety`, using `ScorecardMetric`, `EndpointAssessment`, `RiskLevel`, and `SafetyVerdict` (`low_concern`, `moderate_concern`, `high_concern`, `insufficient_data`, `refused`).
- **Tool:** `generate_oecd_aop_report`
  - **Backing modules:** `nanotox_workbench.schemas.aop` (`AOPGraph`, `AOPNode`, `AOPEdge`, `AOPStage`, `AOPWikiRef`, `AOPWikiMappingType`) and `nanotox_workbench.toxicity.aop`
  - **Core functions:** `build_oecd_aop_graph(*, scorecard=None, sample_id=None, applicability_domain=None, qc_checks=None, out_of_domain=False, refusal_reason=None) -> AOPGraph`, `load_aop_wiki_refs() -> AOPWikiCatalog`, `render_aop_markdown(graph) -> str`, and `render_aop_mermaid(graph) -> str`, covering five pathways (`fenton_ros_cytotoxicity`, `lysosomal_inflammation`, `corona_immunotoxicity`, `colloidal_aggregation`, and `hyperthermia_safety`).

### Implemented Methods and Equations

- **XPS attenuation and stoichiometry:** `t_XPS = -lambda * cos(theta) * ln(I / I0)` with sampling depth `3 * lambda * cos(theta)` (`5%` tolerance when `imfp_nm` is supplied), patchy-shell coverage estimate `f = (1 - I / I0) / (1 - exp(-t_ref / (lambda * cos(theta))))`, adventitious C 1s reference at `284.8 eV`, and stoichiometric magnetite `Fe2+/Fe3+ = 0.5`.
- **FTIR bound-ligand shift:** `Delta_nu = nu_bound - nu_free` compared against `max(min_shift_cm1, 2 * resolution_cm1)`, plus a `5.0 cm^-1` cross-mode allowance when `free_ligand_reference_mode` differs from `mode` or is omitted; `KBr` pellet peaks are checked against the adsorbed-water bending band (`1590-1670 cm^-1`).
- **VSM core-mass dilution:** `w_core = rho_c * r_c^3 / (rho_c * r_c^3 + rho_s * (r_t^3 - r_c^3))` (`Fe3O4 = 5.18`, `SiO2 = 2.20`, `Au = 19.32 g/cm^3`), expected total-mass saturation magnetization `Ms_total = w_core * Ms_core_ref` (`92 emu/g` for `T >= 250 K`, `98 emu/g` for `T < 250 K`, valid on `[1, 858) K`), and the Stoner-Wohlfarth random-ensemble remanence ceiling `Mr/Ms <= 0.866`.
- **Provenance and hyperthermia policy:** Every `ScorecardMetric`, `AOPNode`, and `AOPEdge` carries one of six `ProvenanceBadge` values (`measured`, `mechanistic_model`, `calibrated_ml`, `out_of_domain`, `not_modeled`, `unavailable`), with `value = None` (never zero) on `not_modeled` and `unavailable` entries. Magnetic hyperthermia `SAR` (`W/g`) and `CEM43` (`min`) are not computed by the workbench and remain `not_modeled` (`status_note = "requires_hyperthermia_data"`) unless measured hyperthermia data are supplied directly.

## VerificationCheck Failure Modes

Check every emitted `VerificationCheck` before stating any endpoint risk level, AOP pathway link, or overall verdict:

1. **`xps_c1s_calibration`** (`pass` | `warn` | `fail`): `WARN` for `|drift| > 0.1 eV` and `FAIL` for `|drift| > 0.5 eV` from `284.8 eV`; uncorrected sample charging shifts Fe 2p multiplet and chemical-state assignments.
2. **`xps_shell_attenuation`** (`pass` | `warn` | `fail`): `FAIL` when `I/I0 >= 1` or estimated coverage `f < 0.5`; `WARN` when `t_XPS` departs by more than `+/-30%` from `reference_shell_thickness_nm` (indicating pinholes/patchiness or excess overlayer deposition).
3. **`xps_fe_oxidation_ratio`** (`pass` | `warn`): `WARN` when `|Fe2+/Fe3+ - 0.5| > 0.1`, indicating surface oxidation toward maghemite (`gamma-Fe2O3`) or excess reduction affecting Fenton redox activity.
4. **`ftir_ligand_binding`** (`pass` | `warn`): `WARN` when `|nu_bound - nu_free|` is smaller than the resolution- and mode-adjusted threshold (consistent with physisorbed or unbound ligand) or when a `KBr` peak falls inside `1590-1670 cm^-1`.
5. **`vsm_hysteresis_regime`** (`pass` | `warn`): `WARN` on inconsistent superparamagnetic criteria (`Mr/Ms <= 0.05` vs. `Hc <= 20 Oe`), `Mr/Ms > 0.866`, or `max_field_T < 1.0 T` (incomplete saturation underestimating `Ms`).
6. **`vsm_core_mass_dilution`** (`pass` | `warn` | `fail`): `FAIL` when `Ms_total / (w_core * Ms_core_ref) > 1.10` (exceeding bulk core magnetization, typically because core-normalized `Ms` was mislabelled as `total_np_mass`); `WARN` when the ratio falls below `0.50` or `T` lies outside `[1, 858) K`.
7. **`scorecard_verdict_guardrail`** (`pass` | `warn` | `fail`): `FAIL` setting `SafetyVerdict.REFUSED` (`unqualified_verdict_allowed = False`) whenever the applicability domain fails (`applicability_domain_hotelling_t2` FAIL, `n_ood > 0`, or `ProvenanceBadge.OUT_OF_DOMAIN`) or any critical upstream `VerificationCheck` fails; `WARN` setting `SafetyVerdict.INSUFFICIENT_DATA` if no qualified modalities are present.
8. **`aop_ood_refusal_guardrail`** (`pass` | `warn`): `WARN` setting `AOPGraph.out_of_domain = True` and `refused = True` on out-of-domain queries, relabelling mechanistic and ML `AOPNode`/`AOPEdge` entries `ProvenanceBadge.OUT_OF_DOMAIN` with `value = None`.

### Schema and Refusal Guards

- `XPSRecord` fixes `c1s_reference_eV == 284.8 eV`, requires binding energies below `photon_energy_eV`, and checks `sampling_depth_nm` against `3 * imfp_nm * cos(emission_angle_deg)`. `FTIRRecord` requires bands within `[wavenumber_min_cm1, wavenumber_max_cm1]` and limits `atr_crystal` to `ATR` mode. `VSMRecord` enforces `Mr_emu_per_g <= Ms_emu_per_g` and `Hc_Oe <= max_field_T * 10000`.
- **Refusal enforcement:** Whenever `verdict == SafetyVerdict.REFUSED`, `AOPGraph.refused` is `True`, or an endpoint/node carries `ProvenanceBadge.OUT_OF_DOMAIN`, decline to give an unqualified safety or causal AOP conclusion and report all `refusal_reasons` / `refusal_reason`. `AOPNode` and `AOPEdge` reject non-`None` numeric values on `not_modeled` and `unavailable` entries.

## Worked-Procedure Checklist

1. Validate `XPSRecord`, `FTIRRecord`, and `VSMRecord` inputs, verifying `data_origin` and explicit `mass_normalization_basis` (`total_np_mass` vs. `magnetic_core_mass`).
2. Run `qc_xps_ftir` and `qc_vsm_magnetometry`, inspect `xps_c1s_calibration`, `xps_shell_attenuation`, `xps_fe_oxidation_ratio`, `ftir_ligand_binding`, `vsm_hysteresis_regime`, and `vsm_core_mass_dilution`, and resolve any `fail` before downstream aggregation.
3. Call `generate_toxicity_scorecard` with the available geometry, sterics, characterization QC, MVA/AD, and corona outputs, leaving absent modalities omitted rather than zero-filled.
4. Report the `ProvenanceBadge` alongside every metric and endpoint, check `scorecard_verdict_guardrail`, and uphold refusal whenever `verdict == "refused"` or `unqualified_verdict_allowed` is `False`.
5. Call `generate_oecd_aop_report` to construct the `AOPGraph` and its Markdown/Mermaid views, check `aop_ood_refusal_guardrail`, preserve all node/edge `ProvenanceBadge` labels and the verified `aop_wiki_refs` / `pathway_refs` emitted from `data/manifests/aop_wiki_refs.yaml`, and never invent or cite unverified AOP-Wiki IDs.
6. Keep `hyperthermia_safety` (`SAR`, `CEM43`) marked `not_modeled` (`requires_hyperthermia_data`) unless measured hyperthermia inputs were supplied, and do not estimate thermal dose from static VSM `Ms`.
