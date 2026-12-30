---
name: np-geometry-heterogeneity
description: Compute polydisperse core-shell nanoparticle SA/V, SSA, surface atom fraction, heterogeneous shell exposed-core fraction, and mass/surface-area/particle-number dose conversions via analyze_np_geometry.
license: Apache-2.0
---

# Nanoparticle Geometry and Heterogeneity

## When to Use

Apply this skill when evaluating nanoscale geometry, shell defects, or cross-metric dose conversions for bare or layered core-shell nanoparticles (`NanoparticleSpec`, `CoreDistribution`, `LayerSpec`):

- Computing ensemble surface-area-to-volume ratio (`A/V`) and specific surface area (`SSA`) across monodisperse, truncated log-normal, or weighted empirical radius distributions without introducing mean-radius substitution bias.
- Estimating the outermost atomic layer fraction (`surface_atom_fraction`) of a crystalline core from its diameter and surface/bulk atomic densities.
- Quantifying exposed core surface fraction (`f_exposed`) beneath single or concentric shells exhibiting partial coverage (`coverage_fraction`), open porosity (`porosity`, `open_porosity_fraction`), off-center core displacement (`eccentricity_offset_nm`), or shell thickness spread (`thickness_sd_nm`) relative to a critical `pinhole_threshold_nm`.
- Converting administered doses across mass (`g`, `mg`, `ug`, `ng`), surface area (`m2`, `cm2`, `mm2`, `um2`, `nm2`), and particle count (`particles`).

## Bound MCP Tool

- **Tool:** `analyze_np_geometry` (evaluates `compute_sav_polydisperse` on `core_radii_nm` and optional `weights`/`density_g_cm3`, plus `compute_exposed_core_fraction` when `layers` and `pinhole_threshold_nm` are supplied)
- **Backing module:** `nanotox_workbench.geometry.core_shell`
- **Python module functions and types (including Python-only helpers for surface-atom fraction and dose conversion):**
  - `compute_sav_polydisperse(radii, *, weights=None, density_g_cm3=None) -> SAVResult` *(invoked by MCP tool)*
  - `compute_exposed_core_fraction(layers, *, pinhole_threshold_nm, core_radius_nm=None, open_porosity_fraction=1.0) -> float` *(invoked by MCP tool)*
  - `compute_surface_atom_fraction(diameter_nm, surface_lattice_density_per_nm2, bulk_atom_density_per_nm3)` *(Python API only)*
  - `ParticleDoseBasis.from_core(radii, *, density_g_cm3, weights=None)` and `convert_dose_metrics(value, from_unit, to_unit, *, basis=None) -> float` *(Python API only)*

### Implemented Equations

- **Polydisperse SA/V and SSA:**
  - `A/V = 3 * <r^2> / <r^3>` (`nm^-1`), evaluated from analytical truncated log-normal raw moments `<r^k>` (`k = 1..4`) or weighted empirical moments.
  - Returns `number_mean_radius_nm` (`<r>`), `surface_weighted_radius_nm` (`<r^3>/<r^2>`, Sauter `D[3,2]/2`), `volume_weighted_radius_nm` (`<r^4>/<r^3>`, De Brouckere `D[4,3]/2`), `volume_equivalent_radius_nm` (`<r^3>^(1/3)`), and `ssa_m2_per_g = 1e3 * (A/V) / density_g_cm3`.
- **Surface atom fraction:**
  - `delta = surface_lattice_density_per_nm2 / bulk_atom_density_per_nm3`
  - `F = 1 - max(0, 1 - 2 * delta / d)^3`
- **Exposed core fraction:**
  - Local eccentric shell thickness along the inner-surface normal at polar cosine `u = cos(theta)`: `t(u) = sqrt(R^2 - e^2 * (1 - u^2)) - r - e * u`, with `R = r + thickness_nm` and `e = ||eccentricity_offset_nm||`.
  - Local thinning probability `f_thin` integrates `P(t_local < pinhole_threshold_nm)` over `u in [-1, 1]` (closed form when `thickness_sd_nm == 0`; 256-node Gauss-Legendre quadrature split at `u*` when `thickness_sd_nm > 0`).
  - Per-layer core exposure `f_exposed,i = 1 - coverage_fraction * (1 - f_thin) * (1 - porosity * open_porosity_fraction)`, compounded across concentric shells (`f_exposed = prod_i f_exposed,i`; `1.0` for an uncoated core).
- **Dose-metric basis (`ParticleDoseBasis.from_core`):**
  - `mass_per_particle_g = density_g_cm3 * (4 / 3) * pi * <r^3> * 1e-21`
  - `surface_area_per_particle_nm2 = 4 * pi * <r^2>`

## Failure Modes and Validation Guards

`nanotox_workbench.geometry.core_shell` reports moment-bias diagnostics directly on `SAVResult` and enforces physical bounds via Pydantic and `ValueError` checks:

- **Polydispersity SA/V bias (`SAVResult.naive_sa_to_volume_per_nm` vs. `SAVResult.sa_to_volume_per_nm`):** Substituting the arithmetic mean radius `<r>` into `3 / <r>` overstates `A/V` and `SSA` whenever size spread is present (`<r^3>/<r^2> > <r>` by Jensen's inequality). Report `sa_to_volume_per_nm` as the ensemble ratio and compare it against `naive_sa_to_volume_per_nm` to quantify the bias.
- **Core exposure beneath nominally thick shells (`compute_exposed_core_fraction > 0`):** Even when nominal `thickness_nm` exceeds `pinhole_threshold_nm`, `f_exposed` remains positive whenever `coverage_fraction < 1.0`, `porosity > 0` with `open_porosity_fraction > 0`, `||eccentricity_offset_nm|| > 0` thins one side below threshold, or `thickness_sd_nm > 0`.
- **Physical bound and schema rejections (`ValueError` / Pydantic validation):**
  - Non-positive or non-finite radii, densities, `pinhole_threshold_nm`, or atomic densities.
  - `CoreDistribution` constraints: `min_radius_nm <= radius_nm <= max_radius_nm`, `sigma_ln == 0.0` for `monodisperse`, and `sigma_ln > 0.0` with `min_radius_nm < max_radius_nm` for `lognormal`.
  - `LayerSpec` constraints: `porosity` outside `[0, 1)`, `coverage_fraction` outside `(0, 1]`, or `thickness_sd_nm > 0` when `thickness_nm == 0`.
  - Eccentricity magnitude exceeding outer shell radius (`inner_radius + thickness_nm`), or `open_porosity_fraction` outside `[0, 1]`.
  - Unrecognized unit outside `DOSE_UNITS`, negative or non-finite dose quantity, or cross-dimension dose conversion (`mass` / `surface_area` / `particle_number`) without a `ParticleDoseBasis`.
  - `DataOrigin` isolation: `NanoparticleSpec` rejects `unit_test_synthetic` layers inside a `real_public` or `user_lab` particle specification.

## Worked-Procedure Checklist

1. Confirm that core radii and shell thicknesses represent dry structural dimensions in `nm` (do not pass DLS hydrodynamic diameters `D_h` into dry core SA/V or mass formulas).
2. Define the core size distribution (`monodisperse`, truncated `lognormal` with `radius_nm`, `sigma_ln`, `min_radius_nm`, `max_radius_nm`, or weighted empirical radii) and ordered `LayerSpec` stack from inner to outer layer.
3. Call `analyze_np_geometry` with the core radii, `density_g_cm3`, shell `layers`, and a physically motivated `pinhole_threshold_nm`.
4. Report `sa_to_volume_per_nm`, `ssa_m2_per_g`, and `surface_weighted_radius_nm` from `SAVResult`, noting the difference from `naive_sa_to_volume_per_nm` on polydisperse samples.
5. Report `f_exposed` together with the contributing defect parameters (`coverage_fraction`, `porosity`, `open_porosity_fraction`, `eccentricity_offset_nm`, `thickness_sd_nm`), claiming zero core exposure only when all four defect channels vanish.
6. For cross-dimension dose conversions in Python, build `ParticleDoseBasis.from_core` from the polydisperse radius moments and pass explicit source and target units from `DOSE_UNITS` to `convert_dose_metrics`.
