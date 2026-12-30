---
name: np-geometry-heterogeneity
description: Compute polydisperse core-shell nanoparticle SA/V, SSA, surface atom fraction, heterogeneous shell exposed-core fraction, and mass/surface-area/particle-number dose conversions via analyze_np_geometry.
license: Apache-2.0
---

# Nanoparticle Geometry and Heterogeneity

## When to Use

Use this skill whenever an analysis requires deterministic nanoscale geometry or dose-metric conversion for bare or core-shell nanoparticles (`NanoparticleSpec`, `CoreDistribution`, `LayerSpec`), including:

- Computing ensemble surface-area-to-volume ratio (`A/V`) and specific surface area (`SSA`) for monodisperse, truncated log-normal, or empirical weighted radius distributions without introducing monodisperse mean-radius bias.
- Estimating the outermost atomic layer fraction (`surface_atom_fraction`) of a crystalline core from diameter and lattice/bulk atom densities.
- Quantifying exposed core surface fraction (`f_exposed`) beneath single or multilayer shells with partial coverage (`coverage_fraction`), open porosity (`porosity`, `open_porosity_fraction`), off-center eccentricity (`eccentricity_offset_nm`), or shell thickness variability (`thickness_sd_nm`) relative to a material-specific `pinhole_threshold_nm`.
- Converting nanoparticle doses between mass (`g`, `mg`, `ug`, `ng`), surface area (`m2`, `cm2`, `mm2`, `um2`, `nm2`), and particle number (`particles`).

## Bound FastMCP Tool

- **Tool:** `analyze_np_geometry`
- **Backing module:** `nanotox_workbench.geometry.core_shell`
- **Core functions and types:**
  - `compute_sav_polydisperse(radii, *, weights=None, density_g_cm3=None) -> SAVResult`
  - `compute_surface_atom_fraction(diameter_nm, surface_lattice_density_per_nm2, bulk_atom_density_per_nm3)`
  - `compute_exposed_core_fraction(layers, *, pinhole_threshold_nm, core_radius_nm=None, open_porosity_fraction=1.0) -> float`
  - `ParticleDoseBasis.from_core(radii, *, density_g_cm3, weights=None)` and `convert_dose_metrics(value, from_unit, to_unit, *, basis=None) -> float`

### Implemented Equations

- **Polydisperse SA/V and SSA:**
  - `A/V = 3 * <r^2> / <r^3>` (`nm^-1`), evaluated from closed-form truncated log-normal raw moments `<r^k>` (`k = 1..4`) or weighted empirical moments.
  - Reports `number_mean_radius_nm` (`<r>`), `surface_weighted_radius_nm` (`<r^3>/<r^2>`, Sauter `D[3,2]/2`), `volume_weighted_radius_nm` (`<r^4>/<r^3>`, De Brouckere `D[4,3]/2`), `volume_equivalent_radius_nm` (`<r^3>^(1/3)`), and `ssa_m2_per_g = 1e3 * (A/V) / density_g_cm3`.
- **Surface atom fraction:**
  - `delta = surface_lattice_density_per_nm2 / bulk_atom_density_per_nm3`
  - `F = 1 - max(0, 1 - 2 * delta / d)^3`
- **Exposed core fraction:**
  - Local eccentric shell thickness along the inner-surface normal at polar cosine `u = cos(theta)`: `t(u) = sqrt(R^2 - e^2 * (1 - u^2)) - r - e * u`, where `R = r + thickness_nm` and `e = ||eccentricity_offset_nm||`.
  - Thinning fraction `f_thin` integrates `P(t_local < pinhole_threshold_nm)` over `u in [-1, 1]` (exact closed form when `thickness_sd_nm == 0`; fixed 256-node Gauss-Legendre quadrature split at `u*` when `thickness_sd_nm > 0`).
  - Per-layer exposure: `f_exposed,i = 1 - coverage_fraction * (1 - f_thin) * (1 - porosity * open_porosity_fraction)`, multiplied across concentric layers (`f_exposed = prod_i f_exposed,i`; a bare core returns `1.0`).
- **Dose-metric basis (`ParticleDoseBasis.from_core`):**
  - `mass_per_particle_g = density_g_cm3 * (4 / 3) * pi * <r^3> * 1e-21`
  - `surface_area_per_particle_nm2 = 4 * pi * <r^2>`

## VerificationCheck Failure Modes and Guardrails

`nanotox_workbench.geometry.core_shell` does not emit standalone `VerificationCheck` (`check_name`) objects directly; instead, `analyze_np_geometry` surfaces deterministic audit metrics and strict schema/value validation failures:

- **Polydispersity SA/V bias audit (`SAVResult.naive_sa_to_volume_per_nm` vs `SAVResult.sa_to_volume_per_nm`):** Plugging the number-mean radius `<r>` into `3 / <r>` overestimates `A/V` and `SSA` for polydisperse ensembles (`<r^3>/<r^2> > <r>`). Compare `sa_to_volume_per_nm` against `naive_sa_to_volume_per_nm` and never report the naive value as the ensemble `A/V`.
- **Non-zero core exposure under nominal shells (`compute_exposed_core_fraction > 0`):** A nominal shell thickness greater than `pinhole_threshold_nm` still yields `f_exposed > 0` whenever `coverage_fraction < 1.0`, `porosity > 0` with `open_porosity_fraction > 0`, `||eccentricity_offset_nm|| > 0`, or `thickness_sd_nm > 0`.
- **Physical bound and schema rejections (`ValueError` / Pydantic validation):**
  - Non-positive or non-finite radii, densities, `pinhole_threshold_nm`, or lattice/bulk atom densities.
  - `CoreDistribution` violations: `min_radius_nm <= radius_nm <= max_radius_nm`, `sigma_ln == 0.0` required for `monodisperse`, `sigma_ln > 0.0` and `min_radius_nm < max_radius_nm` required for `lognormal`.
  - `LayerSpec` violations: `porosity` outside `[0, 1)`, `coverage_fraction` outside `(0, 1]`, or `thickness_sd_nm > 0` when `thickness_nm == 0`.
  - Eccentricity offset magnitude exceeding the outer shell radius (`inner_radius + thickness_nm`), or `open_porosity_fraction` outside `[0, 1]`.
  - Unknown dose unit outside `DOSE_UNITS`, negative/non-finite dose value, or cross-dimension conversion (`mass` / `surface_area` / `particle_number`) without a `ParticleDoseBasis`.
  - `DataOrigin` isolation: `NanoparticleSpec` rejects `unit_test_synthetic` layers inside a `real_public` or `user_lab` specification.

## Worked-Procedure Checklist

1. Verify that input core radii and shell thicknesses are dry particle dimensions in `nm` (never substitute hydrodynamic diameters `D_h` into core SA/V or mass equations).
2. Construct the core distribution (`monodisperse`, truncated `lognormal` with `radius_nm`, `sigma_ln`, `min_radius_nm`, `max_radius_nm`, or an empirical weighted radius array) and ordered `LayerSpec` stack (innermost layer first).
3. Invoke `analyze_np_geometry` with the core/shell specification and material densities (`density_g_cm3`) plus an explicit, assay-justified `pinhole_threshold_nm` when shell exposure is evaluated.
4. Inspect `SAVResult`: report `sa_to_volume_per_nm`, `ssa_m2_per_g`, and `surface_weighted_radius_nm`, and note the gap against `naive_sa_to_volume_per_nm` whenever the ensemble is polydisperse.
5. Report `f_exposed` alongside the active heterogeneity terms (`coverage_fraction`, `porosity`, `open_porosity_fraction`, `eccentricity_offset_nm`, `thickness_sd_nm`) without claiming zero exposure unless all sealing terms hold.
6. When converting doses across mass, surface area, and particle number, construct `ParticleDoseBasis.from_core` from the exact polydisperse radius moments and state both source and target units from `DOSE_UNITS`.
