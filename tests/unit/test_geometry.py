# new-file: geometry module has no existing tests
"""Unit tests for core-shell geometry, polydispersity and dose-metric invariants.

Every array and layer in this file is synthetic (unit_test_synthetic provenance).
"""

import math

import numpy as np
import pytest

from nanotox_workbench.geometry import (
    DOSE_UNITS,
    ParticleDoseBasis,
    SAVResult,
    compute_exposed_core_fraction,
    compute_sav_polydisperse,
    compute_surface_atom_fraction,
    convert_dose_metrics,
)
from nanotox_workbench.schemas.nanoparticle import (
    CoreDistribution,
    DataOrigin,
    DistributionKind,
    LayerSpec,
    NanoparticleSpec,
)


def _layer(**overrides: object) -> LayerSpec:
    payload: dict[str, object] = {
        "material": "SiO2",
        "density_g_cm3": 2.2,
        "thickness_nm": 4.0,
        "thickness_sd_nm": 0.0,
        "porosity": 0.0,
        "eccentricity_offset_nm": (0.0, 0.0, 0.0),
        "coverage_fraction": 1.0,
        "data_origin": DataOrigin.UNIT_TEST_SYNTHETIC,
    }
    payload.update(overrides)
    return LayerSpec(**payload)


def _brute_force_thinned_fraction(
    core_radius: float, thickness: float, offset: float, threshold: float
) -> float:
    """Fraction of core surface whose radial distance to the outer sphere is < threshold."""
    u = np.linspace(-1.0, 1.0, 400_001)
    outer = core_radius + thickness
    local = np.sqrt(outer**2 - offset**2 * (1.0 - u**2)) - core_radius - offset * u
    return float(np.mean(local < threshold))


# --------------------------------------------------------------------------- SA/V


class TestSurfaceToVolume:
    def test_uniform_sphere_limit_is_three_over_r(self) -> None:
        result = compute_sav_polydisperse(np.full(50, 7.5))
        assert isinstance(result, SAVResult)
        assert result.sa_to_volume_per_nm == pytest.approx(3.0 / 7.5, rel=1e-12)
        assert result.number_mean_radius_nm == pytest.approx(7.5)
        assert result.surface_weighted_radius_nm == pytest.approx(7.5)
        assert result.volume_weighted_radius_nm == pytest.approx(7.5)
        assert result.volume_equivalent_radius_nm == pytest.approx(7.5)
        assert result.naive_sa_to_volume_per_nm == pytest.approx(result.sa_to_volume_per_nm)

    def test_monodisperse_core_distribution_matches_three_over_r(self) -> None:
        core = CoreDistribution(radius_nm=5.0)
        result = compute_sav_polydisperse(core)
        assert result.sa_to_volume_per_nm == pytest.approx(0.6, rel=1e-12)

    def test_specific_surface_area_matches_six_over_rho_d_for_monodisperse(self) -> None:
        radius_nm, density = 5.0, 5.2
        result = compute_sav_polydisperse(np.array([radius_nm]), density_g_cm3=density)
        diameter_m = 2.0 * radius_nm * 1e-9
        expected_m2_per_g = 6.0 / (density * 1e6 * diameter_m)
        assert result.ssa_m2_per_g == pytest.approx(expected_m2_per_g, rel=1e-12)

    def test_ssa_is_none_without_density(self) -> None:
        assert compute_sav_polydisperse(np.array([3.0, 4.0])).ssa_m2_per_g is None

    def test_explicit_moment_ratio_for_discrete_sample(self) -> None:
        radii = np.array([2.0, 4.0, 8.0])
        counts = np.array([5.0, 3.0, 1.0])
        result = compute_sav_polydisperse(radii, weights=counts)
        r2 = np.sum(counts * radii**2) / counts.sum()
        r3 = np.sum(counts * radii**3) / counts.sum()
        r4 = np.sum(counts * radii**4) / counts.sum()
        assert result.mean_r2_nm2 == pytest.approx(r2)
        assert result.mean_r3_nm3 == pytest.approx(r3)
        assert result.sa_to_volume_per_nm == pytest.approx(3.0 * r2 / r3)
        assert result.number_mean_radius_nm == pytest.approx(np.sum(counts * radii) / 9.0)
        assert result.surface_weighted_radius_nm == pytest.approx(r3 / r2)
        assert result.volume_weighted_radius_nm == pytest.approx(r4 / r3)
        assert result.volume_equivalent_radius_nm == pytest.approx(r3 ** (1.0 / 3.0))

    def test_lognormal_jensen_inequality(self) -> None:
        core = CoreDistribution(
            distribution=DistributionKind.LOGNORMAL,
            radius_nm=6.0,
            sigma_ln=0.35,
            min_radius_nm=1.0,
            max_radius_nm=40.0,
        )
        result = compute_sav_polydisperse(core)
        ratio = result.mean_r2_nm2 / result.mean_r3_nm3
        inverse_mean = 1.0 / result.number_mean_radius_nm
        assert not math.isclose(ratio, inverse_mean, rel_tol=1e-3)
        assert ratio < inverse_mean
        assert result.sa_to_volume_per_nm < result.naive_sa_to_volume_per_nm
        assert (
            result.number_mean_radius_nm
            < result.surface_weighted_radius_nm
            < result.volume_weighted_radius_nm
        )

    def test_wide_truncation_converges_to_analytic_lognormal_moments(self) -> None:
        median, sigma = 6.0, 0.25
        core = CoreDistribution(
            distribution=DistributionKind.LOGNORMAL,
            radius_nm=median,
            sigma_ln=sigma,
            min_radius_nm=median * math.exp(-12 * sigma),
            max_radius_nm=median * math.exp(12 * sigma),
        )
        result = compute_sav_polydisperse(core)

        def moment(k: int) -> float:
            return median**k * math.exp(k * k * sigma * sigma / 2.0)

        assert result.number_mean_radius_nm == pytest.approx(moment(1), rel=1e-10)
        assert result.mean_r2_nm2 == pytest.approx(moment(2), rel=1e-10)
        assert result.mean_r3_nm3 == pytest.approx(moment(3), rel=1e-10)
        assert result.sa_to_volume_per_nm == pytest.approx(
            3.0 * math.exp(-2.5 * sigma**2) / median, rel=1e-10
        )

    def test_lognormal_matches_dense_sampled_truncated_pdf(self) -> None:
        core = CoreDistribution(
            distribution=DistributionKind.LOGNORMAL,
            radius_nm=5.0,
            sigma_ln=0.3,
            min_radius_nm=3.0,
            max_radius_nm=9.0,
        )
        x = np.linspace(math.log(3.0), math.log(9.0), 200_001)
        radii = np.exp(x)
        pdf_ln = np.exp(-((x - math.log(5.0)) ** 2) / (2 * 0.3**2))
        sampled = compute_sav_polydisperse(radii, weights=pdf_ln)
        analytic = compute_sav_polydisperse(core)
        assert analytic.sa_to_volume_per_nm == pytest.approx(sampled.sa_to_volume_per_nm, rel=1e-5)
        assert analytic.number_mean_radius_nm == pytest.approx(
            sampled.number_mean_radius_nm, rel=1e-5
        )

    @pytest.mark.parametrize(
        ("radii", "weights"),
        [
            (np.array([]), None),
            (np.array([1.0, -2.0]), None),
            (np.array([1.0, np.nan]), None),
            (np.array([[1.0, 2.0]]), None),
            (np.array([1.0, 2.0]), np.array([1.0])),
            (np.array([1.0, 2.0]), np.array([0.0, 0.0])),
            (np.array([1.0, 2.0]), np.array([1.0, -1.0])),
        ],
    )
    def test_invalid_inputs_raise(self, radii: np.ndarray, weights: np.ndarray | None) -> None:
        with pytest.raises(ValueError):
            compute_sav_polydisperse(radii, weights=weights)

    def test_invalid_density_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_sav_polydisperse(np.array([2.0]), density_g_cm3=0.0)


# ------------------------------------------------------------ surface atom fraction


class TestSurfaceAtomFraction:
    def test_large_particle_asymptote(self) -> None:
        surface_density, bulk_density = 10.0, 80.0
        diameter = 5000.0
        fraction = compute_surface_atom_fraction(diameter, surface_density, bulk_density)
        assert fraction == pytest.approx(
            6.0 * surface_density / (bulk_density * diameter), rel=1e-3
        )

    def test_exact_shell_counting_value(self) -> None:
        fraction = compute_surface_atom_fraction(10.0, 12.0, 60.0)
        layer = 12.0 / 60.0
        assert fraction == pytest.approx(1.0 - (1.0 - 2.0 * layer / 10.0) ** 3)

    def test_tiny_cluster_is_all_surface(self) -> None:
        assert compute_surface_atom_fraction(0.2, 15.0, 50.0) == pytest.approx(1.0)

    def test_monotonically_decreasing_in_diameter_and_bounded(self) -> None:
        diameters = np.linspace(0.5, 100.0, 300)
        fractions = compute_surface_atom_fraction(diameters, 14.0, 85.0)
        assert isinstance(fractions, np.ndarray)
        assert np.all(fractions >= 0.0) and np.all(fractions <= 1.0)
        assert np.all(np.diff(fractions) <= 0.0)

    def test_increases_with_surface_lattice_density(self) -> None:
        low = compute_surface_atom_fraction(8.0, 8.0, 80.0)
        high = compute_surface_atom_fraction(8.0, 16.0, 80.0)
        assert high > low

    @pytest.mark.parametrize(
        ("diameter", "surface", "bulk"),
        [(0.0, 10.0, 80.0), (5.0, 0.0, 80.0), (5.0, 10.0, -1.0), (math.inf, 10.0, 80.0)],
    )
    def test_invalid_inputs_raise(self, diameter: float, surface: float, bulk: float) -> None:
        with pytest.raises(ValueError):
            compute_surface_atom_fraction(diameter, surface, bulk)


# -------------------------------------------------------------- exposed core fraction


class TestExposedCoreFraction:
    def test_zero_porosity_uniform_shell_is_fully_protected(self) -> None:
        f = compute_exposed_core_fraction(_layer(), core_radius_nm=6.0, pinhole_threshold_nm=1.0)
        assert f == 0.0

    def test_bare_core_is_fully_exposed(self) -> None:
        assert (
            compute_exposed_core_fraction((), core_radius_nm=6.0, pinhole_threshold_nm=1.0) == 1.0
        )

    def test_patchy_coverage_exposes_gap_fraction(self) -> None:
        f = compute_exposed_core_fraction(
            _layer(coverage_fraction=0.7), core_radius_nm=6.0, pinhole_threshold_nm=1.0
        )
        assert f == pytest.approx(0.3)

    def test_open_porosity_exposes_core(self) -> None:
        f = compute_exposed_core_fraction(
            _layer(porosity=0.08), core_radius_nm=6.0, pinhole_threshold_nm=1.0
        )
        assert f == pytest.approx(0.08)
        half_open = compute_exposed_core_fraction(
            _layer(porosity=0.08),
            core_radius_nm=6.0,
            pinhole_threshold_nm=1.0,
            open_porosity_fraction=0.5,
        )
        assert half_open == pytest.approx(0.04)

    def test_shell_thinner_than_threshold_is_fully_exposed(self) -> None:
        f = compute_exposed_core_fraction(
            _layer(thickness_nm=0.5), core_radius_nm=6.0, pinhole_threshold_nm=1.0
        )
        assert f == 1.0

    def test_zero_thickness_layer_is_fully_exposed(self) -> None:
        f = compute_exposed_core_fraction(
            _layer(thickness_nm=0.0), core_radius_nm=6.0, pinhole_threshold_nm=1.0
        )
        assert f == 1.0

    def test_small_eccentricity_keeps_minimum_thickness_above_threshold(self) -> None:
        f = compute_exposed_core_fraction(
            _layer(eccentricity_offset_nm=(1.5, 1.5, 0.0)),
            core_radius_nm=6.0,
            pinhole_threshold_nm=1.0,
        )
        assert f == 0.0

    def test_eccentricity_at_exact_threshold_boundary(self) -> None:
        f = compute_exposed_core_fraction(
            _layer(eccentricity_offset_nm=(0.0, 0.0, 3.0)),
            core_radius_nm=6.0,
            pinhole_threshold_nm=1.0,
        )
        assert f == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("offset", [3.2, 3.5, 4.0, 6.0, 9.0])
    def test_eccentric_thinning_matches_brute_force(self, offset: float) -> None:
        f = compute_exposed_core_fraction(
            _layer(eccentricity_offset_nm=(offset, 0.0, 0.0)),
            core_radius_nm=6.0,
            pinhole_threshold_nm=1.0,
        )
        expected = _brute_force_thinned_fraction(6.0, 4.0, offset, 1.0)
        assert f == pytest.approx(expected, abs=1e-4)
        assert 0.0 < f < 1.0

    def test_eccentric_exposure_is_direction_independent(self) -> None:
        values = [
            compute_exposed_core_fraction(
                _layer(eccentricity_offset_nm=vec), core_radius_nm=6.0, pinhole_threshold_nm=1.0
            )
            for vec in [(3.6, 0.0, 0.0), (0.0, -3.6, 0.0), (2.4, 2.4, 1.2)]
        ]
        assert values[0] == pytest.approx(values[1])
        assert values[0] == pytest.approx(values[2])

    def test_exposure_non_decreasing_with_eccentricity(self) -> None:
        offsets = np.linspace(0.0, 9.5, 60)
        values = [
            compute_exposed_core_fraction(
                _layer(eccentricity_offset_nm=(float(e), 0.0, 0.0)),
                core_radius_nm=6.0,
                pinhole_threshold_nm=1.0,
            )
            for e in offsets
        ]
        assert np.all(np.diff(values) >= -1e-12)

    def test_offset_outside_outer_sphere_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_exposed_core_fraction(
                _layer(eccentricity_offset_nm=(10.5, 0.0, 0.0)),
                core_radius_nm=6.0,
                pinhole_threshold_nm=1.0,
            )

    def test_combined_mechanisms_use_independent_survival(self) -> None:
        layer = _layer(
            coverage_fraction=0.9,
            porosity=0.1,
            eccentricity_offset_nm=(3.5, 0.0, 0.0),
        )
        f = compute_exposed_core_fraction(layer, core_radius_nm=6.0, pinhole_threshold_nm=1.0)
        thinned = _brute_force_thinned_fraction(6.0, 4.0, 3.5, 1.0)
        expected = 1.0 - 0.9 * (1.0 - thinned) * (1.0 - 0.1)
        assert f == pytest.approx(expected, abs=1e-4)

    def test_multiple_layers_multiply_per_layer_exposure(self) -> None:
        inner = _layer(coverage_fraction=0.8)
        outer = _layer(material="Au", density_g_cm3=19.3, thickness_nm=2.0, porosity=0.25)
        f = compute_exposed_core_fraction(
            (inner, outer), core_radius_nm=6.0, pinhole_threshold_nm=1.0
        )
        assert f == pytest.approx(0.2 * 0.25)

    def test_thickness_variability_raises_exposure_near_threshold(self) -> None:
        sharp = compute_exposed_core_fraction(
            _layer(thickness_nm=1.3), core_radius_nm=6.0, pinhole_threshold_nm=1.0
        )
        rough = compute_exposed_core_fraction(
            _layer(thickness_nm=1.3, thickness_sd_nm=0.3),
            core_radius_nm=6.0,
            pinhole_threshold_nm=1.0,
        )
        assert sharp == 0.0
        assert rough == pytest.approx(0.5 * math.erfc((1.3 - 1.0) / (0.3 * math.sqrt(2))), rel=1e-6)

    def test_nanoparticle_spec_input_uses_core_median_radius(self) -> None:
        spec = NanoparticleSpec(
            name="synthetic-core-shell",
            core_material="Fe3O4",
            core_density_g_cm3=5.2,
            core=CoreDistribution(radius_nm=6.0),
            layers=(_layer(coverage_fraction=0.6),),
            data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        )
        assert compute_exposed_core_fraction(spec, pinhole_threshold_nm=1.0) == pytest.approx(0.4)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"core_radius_nm": 6.0, "pinhole_threshold_nm": 0.0},
            {"core_radius_nm": -1.0, "pinhole_threshold_nm": 1.0},
            {"core_radius_nm": 6.0, "pinhole_threshold_nm": 1.0, "open_porosity_fraction": 1.5},
            {"pinhole_threshold_nm": 1.0},
        ],
    )
    def test_invalid_arguments_raise(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(ValueError):
            compute_exposed_core_fraction(_layer(), **kwargs)

    def test_output_bounded_over_parameter_grid(self) -> None:
        for coverage in (0.05, 0.5, 1.0):
            for porosity in (0.0, 0.3, 0.95):
                for offset in (0.0, 2.0, 5.0, 9.9):
                    for sd in (0.0, 1.0):
                        f = compute_exposed_core_fraction(
                            _layer(
                                coverage_fraction=coverage,
                                porosity=porosity,
                                eccentricity_offset_nm=(offset, 0.0, 0.0),
                                thickness_sd_nm=sd,
                            ),
                            core_radius_nm=6.0,
                            pinhole_threshold_nm=1.0,
                        )
                        assert 0.0 <= f <= 1.0


# ------------------------------------------------------------------- dose metrics


class TestDoseMetrics:
    def test_basis_from_monodisperse_core(self) -> None:
        basis = ParticleDoseBasis.from_core(np.array([5.0]), density_g_cm3=5.2)
        volume_cm3 = 4.0 / 3.0 * math.pi * (5.0e-7) ** 3
        assert basis.mass_per_particle_g == pytest.approx(5.2 * volume_cm3, rel=1e-12)
        assert basis.surface_area_per_particle_nm2 == pytest.approx(4.0 * math.pi * 25.0)

    def test_basis_from_lognormal_uses_number_weighted_moments(self) -> None:
        core = CoreDistribution(
            distribution=DistributionKind.LOGNORMAL,
            radius_nm=6.0,
            sigma_ln=0.3,
            min_radius_nm=1.0,
            max_radius_nm=40.0,
        )
        sav = compute_sav_polydisperse(core)
        basis = ParticleDoseBasis.from_core(core, density_g_cm3=5.2)
        assert basis.surface_area_per_particle_nm2 == pytest.approx(4 * math.pi * sav.mean_r2_nm2)
        assert basis.mass_per_particle_g == pytest.approx(
            5.2 * 4.0 / 3.0 * math.pi * sav.mean_r3_nm3 * 1e-21
        )

    def test_mass_to_number_and_area(self) -> None:
        basis = ParticleDoseBasis(mass_per_particle_g=1e-18, surface_area_per_particle_nm2=300.0)
        n = convert_dose_metrics(1.0, "ug", "particles", basis=basis)
        assert n == pytest.approx(1e-6 / 1e-18)
        area_cm2 = convert_dose_metrics(1.0, "ug", "cm2", basis=basis)
        assert area_cm2 == pytest.approx(1e12 * 300.0 * 1e-14)

    def test_round_trip_mass_area_number_mass(self) -> None:
        basis = ParticleDoseBasis.from_core(np.array([4.0, 6.0, 9.0]), density_g_cm3=5.2)
        start = 12.5
        area = convert_dose_metrics(start, "ug", "cm2", basis=basis)
        number = convert_dose_metrics(area, "cm2", "particles", basis=basis)
        back = convert_dose_metrics(number, "particles", "ug", basis=basis)
        assert back == pytest.approx(start, rel=1e-12)

    @pytest.mark.parametrize(
        ("src", "dst", "factor"),
        [
            ("g", "mg", 1e3),
            ("mg", "ug", 1e3),
            ("ug", "ng", 1e3),
            ("m2", "cm2", 1e4),
            ("cm2", "mm2", 1e2),
            ("um2", "nm2", 1e6),
        ],
    )
    def test_same_dimension_conversion_needs_no_basis(
        self, src: str, dst: str, factor: float
    ) -> None:
        assert convert_dose_metrics(2.0, src, dst) == pytest.approx(2.0 * factor)

    def test_cross_dimension_without_basis_raises(self) -> None:
        with pytest.raises(ValueError, match="basis"):
            convert_dose_metrics(1.0, "ug", "particles")

    def test_unknown_unit_raises(self) -> None:
        with pytest.raises(ValueError, match="unit"):
            convert_dose_metrics(1.0, "ppm", "ug")

    def test_negative_or_nonfinite_value_raises(self) -> None:
        with pytest.raises(ValueError):
            convert_dose_metrics(-1.0, "ug", "mg")
        with pytest.raises(ValueError):
            convert_dose_metrics(math.nan, "ug", "mg")

    def test_invalid_basis_raises(self) -> None:
        with pytest.raises(ValueError):
            ParticleDoseBasis(mass_per_particle_g=0.0, surface_area_per_particle_nm2=1.0)

    def test_supported_units_cover_three_dimensions(self) -> None:
        assert set(DOSE_UNITS.values()) == {"mass", "surface_area", "particle_number"}


def test_zero_thickness_shell_leaves_core_fully_exposed() -> None:
    layer = LayerSpec(
        material="SiO2",
        density_g_cm3=2.2,
        thickness_nm=0.0,
        eccentricity_offset_nm=(4.0, 0.0, 0.0),
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )
    frac = compute_exposed_core_fraction(layer, core_radius_nm=6.0, pinhole_threshold_nm=1.0)
    assert frac == pytest.approx(1.0)


def test_multilayer_per_layer_pinhole_threshold_documented_behavior() -> None:
    """Document current per-layer (non-cumulative) pinhole_threshold_nm semantics."""
    thin_a = LayerSpec(
        material="SiO2",
        density_g_cm3=2.2,
        thickness_nm=0.3,
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )
    thin_b = LayerSpec(
        material="Au",
        density_g_cm3=19.3,
        thickness_nm=0.3,
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )
    frac = compute_exposed_core_fraction(
        [thin_a, thin_b],
        core_radius_nm=6.0,
        pinhole_threshold_nm=0.5,
    )
    assert frac == pytest.approx(1.0)


def test_geometry_seeded_property_invariants() -> None:
    """Seeded random sweep verifying SA/V positivity, shell bounds, and dose round-trips."""
    rng = np.random.default_rng(2026)
    for _ in range(100):
        r_core = float(rng.uniform(1.0, 50.0))
        thickness = float(rng.uniform(0.2, 12.0))
        porosity = float(rng.uniform(0.0, 0.9))
        coverage = float(rng.uniform(0.05, 1.0))
        ecc = float(rng.uniform(0.0, 0.95 * thickness))
        density = float(rng.uniform(1.5, 20.0))

        sav = compute_sav_polydisperse([r_core], density_g_cm3=density)
        assert sav.sa_to_volume_per_nm == pytest.approx(3.0 / r_core, rel=1e-10)
        assert sav.ssa_m2_per_g is not None and sav.ssa_m2_per_g > 0.0

        layer = LayerSpec(
            material="SiO2",
            density_g_cm3=2.2,
            thickness_nm=thickness,
            porosity=porosity,
            coverage_fraction=coverage,
            eccentricity_offset_nm=(ecc, 0.0, 0.0),
            data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        )
        frac = compute_exposed_core_fraction(layer, core_radius_nm=r_core, pinhole_threshold_nm=0.5)
        assert 0.0 <= frac <= 1.0

        mass_ug = float(rng.uniform(0.1, 500.0))
        basis = ParticleDoseBasis(
            mass_per_particle_g=(4.0 / 3.0) * math.pi * (r_core * 1e-7) ** 3 * density,
            surface_area_per_particle_nm2=4.0 * math.pi * r_core**2,
        )
        area = convert_dose_metrics(mass_ug, "ug", "cm2", basis=basis)
        num = convert_dose_metrics(area, "cm2", "particles", basis=basis)
        back = convert_dose_metrics(num, "particles", "ug", basis=basis)
        assert back == pytest.approx(mass_ug, rel=1e-9)
