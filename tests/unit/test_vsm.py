# new-file: unit tests for VSM magnetometry QC
"""Unit tests for the VSM schema, hysteresis regime analysis, and core-mass dilution check.

All values are synthetic unit-test fixtures tagged ``DataOrigin.UNIT_TEST_SYNTHETIC``.
"""

import math

import pytest
from pydantic import ValidationError

from nanotox_workbench.characterization.vsm import (
    MAGNETITE_CURIE_TEMPERATURE_K,
    MAGNETITE_DENSITY_G_PER_CM3,
    MAGNETITE_MS_0K_EMU_PER_G,
    MAGNETITE_MS_300K_EMU_PER_G,
    SHELL_DENSITY_G_PER_CM3,
    ShellMaterial,
    analyze_vsm_hysteresis,
    check_vsm_core_mass_dilution,
    core_mass_fraction,
)
from nanotox_workbench.schemas.magnetometry import MassNormalizationBasis, VSMRecord
from nanotox_workbench.schemas.verification import CheckStatus, DataOrigin, VerificationCheck


def _record(**overrides: object) -> VSMRecord:
    fields: dict[str, object] = {
        "data_origin": DataOrigin.UNIT_TEST_SYNTHETIC,
        "temperature_K": 300.0,
        "max_field_T": 2.0,
        "mass_normalization_basis": MassNormalizationBasis.TOTAL_NP_MASS,
        "Ms_emu_per_g": 60.0,
        "Mr_emu_per_g": 0.5,
        "Hc_Oe": 5.0,
    }
    fields.update(overrides)
    return VSMRecord.model_validate(fields)


# --- schema ---------------------------------------------------------------------------------


def test_record_accepts_valid_values_and_enum_strings() -> None:
    rec = _record(mass_normalization_basis="magnetic_core_mass")
    assert rec.mass_normalization_basis is MassNormalizationBasis.MAGNETIC_CORE_MASS
    assert {b.value for b in MassNormalizationBasis} == {"total_np_mass", "magnetic_core_mass"}


@pytest.mark.parametrize(
    "field", ["temperature_K", "max_field_T", "Ms_emu_per_g", "Mr_emu_per_g", "Hc_Oe"]
)
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_record_rejects_non_finite(field: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        _record(**{field: bad})


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("temperature_K", 0.0),
        ("max_field_T", 0.0),
        ("Ms_emu_per_g", 0.0),
        ("Mr_emu_per_g", -0.1),
        ("Hc_Oe", -1.0),
    ],
)
def test_record_rejects_out_of_range(field: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        _record(**{field: bad})


def test_record_rejects_remanence_above_saturation_and_unknown_basis() -> None:
    with pytest.raises(ValidationError, match="cannot exceed"):
        _record(Ms_emu_per_g=10.0, Mr_emu_per_g=10.5)
    with pytest.raises(ValidationError):
        _record(mass_normalization_basis="volume")
    with pytest.raises(ValidationError):
        _record(extra_field=1.0)


def test_record_requires_data_origin() -> None:
    assert _record().data_origin is DataOrigin.UNIT_TEST_SYNTHETIC
    with pytest.raises(ValidationError, match="data_origin"):
        VSMRecord.model_validate(
            {
                "temperature_K": 300.0,
                "max_field_T": 2.0,
                "mass_normalization_basis": "total_np_mass",
                "Ms_emu_per_g": 60.0,
                "Mr_emu_per_g": 0.5,
                "Hc_Oe": 5.0,
            }
        )
    with pytest.raises(ValidationError):
        _record(data_origin="simulated")


def test_record_rejects_coercivity_above_max_field() -> None:
    # 0.5 T = 5000 Oe.
    assert _record(max_field_T=0.5, Hc_Oe=5000.0).Hc_Oe == 5000.0
    with pytest.raises(ValidationError, match="coercive field"):
        _record(max_field_T=0.5, Hc_Oe=5000.1)


def test_record_is_frozen() -> None:
    rec = _record()
    with pytest.raises(ValidationError):
        rec.Ms_emu_per_g = 1.0  # type: ignore[misc]


# --- hysteresis regime ----------------------------------------------------------------------


def test_superparamagnetic_loop_passes() -> None:
    result = analyze_vsm_hysteresis(_record(Ms_emu_per_g=60.0, Mr_emu_per_g=0.6, Hc_Oe=4.0))
    assert result.remanence_ratio == pytest.approx(0.01)
    assert result.superparamagnetic is True
    assert isinstance(result.check, VerificationCheck)
    assert result.check.check_name == "vsm_hysteresis_regime"
    assert result.check.status is CheckStatus.PASS
    assert "superparamagnetic" in result.check.measured_vs_threshold


def test_blocked_loop_is_not_superparamagnetic() -> None:
    result = analyze_vsm_hysteresis(
        _record(temperature_K=10.0, Ms_emu_per_g=80.0, Mr_emu_per_g=28.0, Hc_Oe=300.0)
    )
    assert result.remanence_ratio == pytest.approx(0.35)
    assert result.superparamagnetic is False
    assert result.check.status is CheckStatus.PASS
    assert "blocked/ferrimagnetic" in result.check.measured_vs_threshold


def test_mixed_signature_warns() -> None:
    result = analyze_vsm_hysteresis(_record(Ms_emu_per_g=60.0, Mr_emu_per_g=0.3, Hc_Oe=150.0))
    assert result.superparamagnetic is False
    assert result.check.status is CheckStatus.WARN
    assert "mixed signature" in result.check.measured_vs_threshold


def test_remanence_above_stoner_wohlfarth_limit_warns() -> None:
    result = analyze_vsm_hysteresis(_record(Ms_emu_per_g=50.0, Mr_emu_per_g=47.0, Hc_Oe=500.0))
    assert result.remanence_ratio == pytest.approx(0.94)
    assert result.check.status is CheckStatus.WARN
    assert "Stoner-Wohlfarth" in result.check.measured_vs_threshold


def test_unsaturated_loop_warns() -> None:
    result = analyze_vsm_hysteresis(_record(max_field_T=0.5))
    assert result.superparamagnetic is True
    assert result.check.status is CheckStatus.WARN
    assert "underestimated" in result.check.measured_vs_threshold


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spm_max_remanence_ratio": 0.0},
        {"spm_max_remanence_ratio": 1.0},
        {"spm_max_coercivity_Oe": math.nan},
        {"saturation_field_T": -1.0},
    ],
)
def test_hysteresis_rejects_bad_thresholds(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        analyze_vsm_hysteresis(_record(), **kwargs)


# --- core mass fraction ---------------------------------------------------------------------


def test_core_mass_fraction_matches_hand_calculation() -> None:
    # Fe3O4@SiO2, d_core = 10 nm, t = 5 nm -> r_c = 5, r_t = 10.
    core = MAGNETITE_DENSITY_G_PER_CM3 * 5.0**3
    shell = SHELL_DENSITY_G_PER_CM3[ShellMaterial.SIO2] * (10.0**3 - 5.0**3)
    assert core_mass_fraction(10.0, 5.0, "SiO2") == pytest.approx(core / (core + shell))
    assert core_mass_fraction(10.0, 0.0, ShellMaterial.AU) == pytest.approx(1.0)


def test_gold_shell_dilutes_more_than_silica_at_equal_thickness() -> None:
    w_si = core_mass_fraction(10.0, 2.0, ShellMaterial.SIO2)
    w_au = core_mass_fraction(10.0, 2.0, ShellMaterial.AU)
    assert 0.0 < w_au < w_si < 1.0


@pytest.mark.parametrize(
    ("d_core", "t_shell", "material"),
    [(0.0, 1.0, "SiO2"), (10.0, -1.0, "SiO2"), (10.0, math.inf, "Au"), (10.0, 1.0, "Ag")],
)
def test_core_mass_fraction_rejects_bad_inputs(
    d_core: float, t_shell: float, material: str
) -> None:
    with pytest.raises(ValueError):
        core_mass_fraction(d_core, t_shell, material)


# --- core mass dilution check ---------------------------------------------------------------


def test_silica_shell_total_mass_ms_within_bound_passes() -> None:
    w = core_mass_fraction(10.0, 5.0, ShellMaterial.SIO2)
    expected = w * MAGNETITE_MS_300K_EMU_PER_G
    check = check_vsm_core_mass_dilution(
        _record(Ms_emu_per_g=0.85 * expected),
        core_diameter_nm=10.0,
        shell_thickness_nm=5.0,
        shell_material=ShellMaterial.SIO2,
    )
    assert check.check_name == "vsm_core_mass_dilution"
    assert check.status is CheckStatus.PASS
    assert "Fe3O4@SiO2" in check.measured_vs_threshold
    assert f"w_core={w:.4f}" in check.measured_vs_threshold


def test_gold_shell_core_normalized_value_labelled_total_fails() -> None:
    check = check_vsm_core_mass_dilution(
        _record(Ms_emu_per_g=88.0),
        core_diameter_nm=10.0,
        shell_thickness_nm=2.0,
        shell_material="Au",
    )
    assert check.status is CheckStatus.FAIL
    assert "core-mass normalization" in check.measured_vs_threshold


def test_total_mass_ms_above_bound_but_not_core_like_fails_generic() -> None:
    w = core_mass_fraction(10.0, 5.0, ShellMaterial.SIO2)
    check = check_vsm_core_mass_dilution(
        _record(Ms_emu_per_g=1.5 * w * MAGNETITE_MS_300K_EMU_PER_G),
        core_diameter_nm=10.0,
        shell_thickness_nm=5.0,
        shell_material=ShellMaterial.SIO2,
    )
    assert check.status is CheckStatus.FAIL
    assert "physical upper bound" in check.measured_vs_threshold


def test_total_mass_ms_far_below_bound_warns() -> None:
    w = core_mass_fraction(10.0, 5.0, ShellMaterial.SIO2)
    check = check_vsm_core_mass_dilution(
        _record(Ms_emu_per_g=0.3 * w * MAGNETITE_MS_300K_EMU_PER_G),
        core_diameter_nm=10.0,
        shell_thickness_nm=5.0,
        shell_material=ShellMaterial.SIO2,
    )
    assert check.status is CheckStatus.WARN
    assert "dead layer" in check.measured_vs_threshold


def test_core_mass_basis_checked_against_undiluted_reference() -> None:
    ok = check_vsm_core_mass_dilution(
        _record(mass_normalization_basis="magnetic_core_mass", Ms_emu_per_g=80.0),
        core_diameter_nm=10.0,
        shell_thickness_nm=2.0,
        shell_material=ShellMaterial.AU,
    )
    assert ok.status is CheckStatus.PASS
    assert "basis=magnetic_core_mass" in ok.measured_vs_threshold
    assert "Ms_core=80.00 emu/g" in ok.measured_vs_threshold

    too_high = check_vsm_core_mass_dilution(
        _record(mass_normalization_basis="magnetic_core_mass", Ms_emu_per_g=110.0),
        core_diameter_nm=10.0,
        shell_thickness_nm=2.0,
        shell_material=ShellMaterial.AU,
    )
    assert too_high.status is CheckStatus.FAIL


def test_low_temperature_uses_zero_kelvin_reference() -> None:
    check = check_vsm_core_mass_dilution(
        _record(temperature_K=5.0, Ms_emu_per_g=20.0),
        core_diameter_nm=10.0,
        shell_thickness_nm=5.0,
        shell_material=ShellMaterial.SIO2,
    )
    assert f"Ms_core_ref={MAGNETITE_MS_0K_EMU_PER_G:.1f}" in check.measured_vs_threshold


def test_dilution_payload_documents_bulk_reference() -> None:
    warm = check_vsm_core_mass_dilution(
        _record(Ms_emu_per_g=20.0),
        core_diameter_nm=10.0,
        shell_thickness_nm=5.0,
        shell_material=ShellMaterial.SIO2,
    )
    assert "bulk Fe3O4 at T >= 250 K (92 emu/g)" in warm.measured_vs_threshold
    assert "98 emu/g below 250 K" in warm.scientific_rationale
    assert "92 emu/g at or above" in warm.scientific_rationale
    edge = check_vsm_core_mass_dilution(
        _record(temperature_K=250.0, Ms_emu_per_g=20.0),
        core_diameter_nm=10.0,
        shell_thickness_nm=5.0,
        shell_material=ShellMaterial.SIO2,
    )
    assert f"Ms_core_ref={MAGNETITE_MS_300K_EMU_PER_G:.1f}" in edge.measured_vs_threshold


@pytest.mark.parametrize(
    ("temperature", "fragment"),
    [(MAGNETITE_CURIE_TEMPERATURE_K, "Curie temperature"), (900.0, "Curie"), (0.5, "below 1 K")],
)
def test_dilution_warns_outside_reference_temperature_range(
    temperature: float, fragment: str
) -> None:
    w = core_mass_fraction(10.0, 5.0, ShellMaterial.SIO2)
    check = check_vsm_core_mass_dilution(
        _record(temperature_K=temperature, Ms_emu_per_g=0.85 * w * MAGNETITE_MS_300K_EMU_PER_G),
        core_diameter_nm=10.0,
        shell_thickness_nm=5.0,
        shell_material=ShellMaterial.SIO2,
        core_reference_Ms_emu_per_g=MAGNETITE_MS_300K_EMU_PER_G,
    )
    assert check.status is CheckStatus.WARN
    assert fragment in check.measured_vs_threshold


def test_dilution_temperature_guard_keeps_fail() -> None:
    check = check_vsm_core_mass_dilution(
        _record(temperature_K=900.0, Ms_emu_per_g=88.0),
        core_diameter_nm=10.0,
        shell_thickness_nm=2.0,
        shell_material=ShellMaterial.AU,
    )
    assert check.status is CheckStatus.FAIL
    assert "Curie" in check.measured_vs_threshold


def test_custom_reference_and_shell_density_are_used() -> None:
    check = check_vsm_core_mass_dilution(
        _record(Ms_emu_per_g=20.0),
        core_diameter_nm=10.0,
        shell_thickness_nm=5.0,
        shell_material=ShellMaterial.SIO2,
        core_reference_Ms_emu_per_g=80.0,
        shell_density_g_per_cm3=2.0,
    )
    w = core_mass_fraction(10.0, 5.0, "SiO2", shell_density_g_per_cm3=2.0)
    assert "Ms_core_ref=80.0" in check.measured_vs_threshold
    assert f"expected Ms_total={w * 80.0:.2f}" in check.measured_vs_threshold


@pytest.mark.parametrize(
    "kwargs",
    [
        {"upper_tolerance": -0.1},
        {"min_ratio": 0.0},
        {"min_ratio": 1.0},
        {"core_reference_Ms_emu_per_g": math.nan},
        {"shell_density_g_per_cm3": 0.0},
    ],
)
def test_dilution_rejects_bad_parameters(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        check_vsm_core_mass_dilution(
            _record(),
            core_diameter_nm=10.0,
            shell_thickness_nm=5.0,
            shell_material=ShellMaterial.SIO2,
            **kwargs,
        )
