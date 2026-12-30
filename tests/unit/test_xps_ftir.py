# new-file: unit tests for XPS and FTIR QC extractors
"""Unit tests for XPS/FTIR surface-spectroscopy schemas and QC checks.

All records and values are synthetic unit-test fixtures tagged
``DataOrigin.UNIT_TEST_SYNTHETIC``; no network or file I/O is used.
"""

import math

import pytest
from pydantic import ValidationError

from nanotox_workbench.characterization.xps_ftir import (
    beer_lambert_overlayer_thickness_nm,
    check_ftir_ligand_binding,
    check_xps_c1s_calibration,
    check_xps_fe_oxidation_ratio,
    check_xps_shell_attenuation,
)
from nanotox_workbench.schemas.surface_spectroscopy import (
    C1S_ADVENTITIOUS_REFERENCE_EV,
    FTIRMode,
    FTIRRecord,
    XPSRecord,
)
from nanotox_workbench.schemas.verification import CheckStatus, DataOrigin, VerificationCheck

_EXPECTED_KEYS = {
    "check_name",
    "status",
    "mechanism",
    "trigger_condition",
    "scientific_rationale",
    "measured_vs_threshold",
}


def _assert_complete(check: VerificationCheck, name: str) -> None:
    assert isinstance(check, VerificationCheck)
    assert check.check_name == name
    assert set(check.model_dump(mode="json")) == _EXPECTED_KEYS
    for field in _EXPECTED_KEYS - {"check_name", "status"}:
        assert getattr(check, field)


def _make_xps(**overrides: object) -> XPSRecord:
    fields: dict[str, object] = {
        "data_origin": DataOrigin.UNIT_TEST_SYNTHETIC,
        "pass_energy_eV": 20.0,
        "sampling_depth_nm": 6.0,
        "imfp_nm": 2.0,
        "c1s_observed_eV": 284.8,
        "core_peak_area": 100.0 * math.exp(-1.0),
        "core_reference_peak_area": 100.0,
        "fe2_peak_area": 50.0,
        "fe3_peak_area": 100.0,
    }
    fields.update(overrides)
    return XPSRecord(**fields)  # type: ignore[arg-type]


def _make_ftir(**overrides: object) -> FTIRRecord:
    fields: dict[str, object] = {
        "data_origin": DataOrigin.UNIT_TEST_SYNTHETIC,
        "mode": FTIRMode.ATR,
        "wavenumber_min_cm1": 400.0,
        "wavenumber_max_cm1": 4000.0,
        "resolution_cm1": 4.0,
        "n_scans": 64,
        "atr_crystal": "diamond",
        "ligand_name": "oleic acid",
        "band_assignment": "C=O stretch",
        "free_ligand_band_cm1": 1710.0,
        "bound_ligand_band_cm1": 1560.0,
        "free_ligand_reference_mode": FTIRMode.ATR,
    }
    fields.update(overrides)
    return FTIRRecord(**fields)  # type: ignore[arg-type]


# --- schemas -----------------------------------------------------------------


def test_xps_record_defaults_pin_c1s_reference() -> None:
    record = _make_xps()
    assert record.c1s_reference_eV == C1S_ADVENTITIOUS_REFERENCE_EV == 284.8
    assert record.emission_angle_deg == 0.0


def test_xps_record_rejects_non_standard_c1s_reference() -> None:
    with pytest.raises(ValidationError, match="c1s_reference_eV"):
        _make_xps(c1s_reference_eV=285.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_xps_record_rejects_non_finite(bad: float) -> None:
    with pytest.raises(ValidationError):
        _make_xps(sampling_depth_nm=bad)
    with pytest.raises(ValidationError):
        _make_xps(core_peak_area=bad)


def test_xps_record_rejects_binding_energy_above_photon_energy() -> None:
    with pytest.raises(ValidationError, match="photon_energy_eV"):
        _make_xps(c1s_observed_eV=1500.0)


def test_xps_record_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        _make_xps(unexpected=1.0)


def test_xps_effective_imfp_derived_from_sampling_depth() -> None:
    record = _make_xps(imfp_nm=None, sampling_depth_nm=3.0, emission_angle_deg=60.0)
    assert record.effective_imfp_nm == pytest.approx(2.0)
    assert _make_xps().effective_imfp_nm == pytest.approx(2.0)


def test_xps_record_rejects_sampling_depth_inconsistent_with_imfp() -> None:
    # 3 * 2.0 nm * cos(60 deg) = 3.0 nm, not 10 nm.
    with pytest.raises(ValidationError, match="sampling_depth_nm"):
        _make_xps(sampling_depth_nm=10.0, imfp_nm=2.0, emission_angle_deg=60.0)
    consistent = _make_xps(sampling_depth_nm=3.0, imfp_nm=2.0, emission_angle_deg=60.0)
    assert consistent.effective_imfp_nm == pytest.approx(2.0)


def test_ftir_mode_enum_values() -> None:
    assert {m.value for m in FTIRMode} == {"ATR", "KBr"}
    assert FTIRMode("KBr") is FTIRMode.KBR


def test_ftir_record_rejects_band_outside_window() -> None:
    with pytest.raises(ValidationError, match="outside the acquisition window"):
        _make_ftir(wavenumber_min_cm1=1600.0)


def test_ftir_record_rejects_inverted_window() -> None:
    with pytest.raises(ValidationError, match="wavenumber_min_cm1"):
        _make_ftir(wavenumber_min_cm1=4000.0, wavenumber_max_cm1=400.0)


def test_ftir_record_rejects_atr_crystal_for_kbr() -> None:
    with pytest.raises(ValidationError, match="atr_crystal"):
        _make_ftir(mode=FTIRMode.KBR)


def test_ftir_record_rejects_non_finite_band() -> None:
    with pytest.raises(ValidationError):
        _make_ftir(bound_ligand_band_cm1=math.nan)


# --- Beer-Lambert shell attenuation ----------------------------------------


def test_beer_lambert_thickness_with_emission_angle() -> None:
    t = beer_lambert_overlayer_thickness_nm(math.exp(-1.0), 2.0, 60.0)
    assert t == pytest.approx(1.0)
    assert beer_lambert_overlayer_thickness_nm(1.0, 2.0) == 0.0


def test_beer_lambert_unattenuated_returns_positive_zero() -> None:
    zero = beer_lambert_overlayer_thickness_nm(1.0, 2.0)
    assert zero == 0.0
    assert math.copysign(1.0, zero) == 1.0


@pytest.mark.parametrize("ratio", [0.0, 1.5, math.nan])
def test_beer_lambert_rejects_invalid_ratio(ratio: float) -> None:
    with pytest.raises(ValueError, match="intensity_ratio"):
        beer_lambert_overlayer_thickness_nm(ratio, 2.0)


def test_shell_attenuation_passes_for_uniform_shell() -> None:
    check = check_xps_shell_attenuation(_make_xps(), 2.0)
    _assert_complete(check, "xps_shell_attenuation")
    assert check.status is CheckStatus.PASS
    assert "t_XPS=2.00 nm" in check.measured_vs_threshold


def test_shell_attenuation_warns_moderately_patchy_shell() -> None:
    check = check_xps_shell_attenuation(_make_xps(core_peak_area=60.0), 2.0)
    assert check.status is CheckStatus.WARN
    assert "patchy" in check.measured_vs_threshold
    assert "f=0.63" in check.measured_vs_threshold


def test_shell_attenuation_fails_low_coverage() -> None:
    check = check_xps_shell_attenuation(_make_xps(core_peak_area=70.0), 2.0)
    assert check.status is CheckStatus.FAIL
    assert "f=0.47" in check.measured_vs_threshold


def test_shell_attenuation_warns_excess_overlayer() -> None:
    check = check_xps_shell_attenuation(_make_xps(core_peak_area=10.0), 2.0)
    assert check.status is CheckStatus.WARN
    assert "excess overlayer" in check.measured_vs_threshold


def test_shell_attenuation_fails_when_unattenuated() -> None:
    check = check_xps_shell_attenuation(_make_xps(core_peak_area=100.0), 2.0)
    assert check.status is CheckStatus.FAIL
    assert "unattenuated" in check.measured_vs_threshold


def test_shell_attenuation_beyond_sampling_depth() -> None:
    thick = check_xps_shell_attenuation(_make_xps(core_peak_area=1.0), 6.0)
    assert thick.status is CheckStatus.PASS
    assert "beyond sampling depth" in thick.measured_vs_threshold
    thin = check_xps_shell_attenuation(_make_xps(core_peak_area=1.0), 1.0)
    assert thin.status is CheckStatus.WARN


def test_shell_attenuation_low_coverage_fails_inside_thickness_window() -> None:
    # t_XPS = 0.36 nm lies inside [0.35, 0.65] nm, but f = 0.745 < 0.75.
    record = _make_xps(core_peak_area=100.0 * math.exp(-0.18))
    check = check_xps_shell_attenuation(record, 0.5, min_coverage_fraction=0.75)
    assert check.status is CheckStatus.FAIL
    assert "t_XPS=0.36 nm" in check.measured_vs_threshold
    assert "patchy" in check.measured_vs_threshold
    assert check_xps_shell_attenuation(record, 0.5).status is CheckStatus.PASS


@pytest.mark.parametrize("bad", [1.0, 1.5])
def test_shell_attenuation_rejects_rel_tolerance_of_one_or_more(bad: float) -> None:
    with pytest.raises(ValueError, match="rel_tolerance"):
        check_xps_shell_attenuation(_make_xps(), 2.0, rel_tolerance=bad)


def test_shell_attenuation_tiny_reference_thickness_has_no_division_error() -> None:
    check = check_xps_shell_attenuation(_make_xps(), 1e-17)
    assert check.status is CheckStatus.WARN
    assert "coverage f=1.00" in check.measured_vs_threshold


def test_shell_attenuation_requires_peak_areas() -> None:
    with pytest.raises(ValueError, match="core_peak_area"):
        check_xps_shell_attenuation(_make_xps(core_peak_area=None), 2.0)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_shell_attenuation_rejects_bad_reference(bad: float) -> None:
    with pytest.raises(ValueError, match="reference_shell_thickness_nm"):
        check_xps_shell_attenuation(_make_xps(), bad)


# --- Fe2+/Fe3+ ratio ---------------------------------------------------------


def test_fe_ratio_passes_for_magnetite() -> None:
    check = check_xps_fe_oxidation_ratio(_make_xps())
    _assert_complete(check, "xps_fe_oxidation_ratio")
    assert check.status is CheckStatus.PASS


def test_fe_ratio_warns_surface_oxidation() -> None:
    check = check_xps_fe_oxidation_ratio(_make_xps(fe2_peak_area=10.0))
    assert check.status is CheckStatus.WARN
    assert "maghemite" in check.measured_vs_threshold


def test_fe_ratio_warns_fe2_excess() -> None:
    check = check_xps_fe_oxidation_ratio(_make_xps(fe2_peak_area=90.0))
    assert check.status is CheckStatus.WARN
    assert "Fe2+ excess" in check.measured_vs_threshold


def test_fe_ratio_requires_areas() -> None:
    with pytest.raises(ValueError, match="fe2_peak_area"):
        check_xps_fe_oxidation_ratio(_make_xps(fe2_peak_area=None))


def test_fe3_area_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        _make_xps(fe3_peak_area=0.0)


# --- C 1s calibration drift --------------------------------------------------


@pytest.mark.parametrize(
    ("observed", "expected"),
    [
        (284.8, CheckStatus.PASS),
        (284.88, CheckStatus.PASS),
        (285.1, CheckStatus.WARN),
        (284.5, CheckStatus.WARN),
        (286.2, CheckStatus.FAIL),
    ],
)
def test_c1s_calibration_drift(observed: float, expected: CheckStatus) -> None:
    check = check_xps_c1s_calibration(_make_xps(c1s_observed_eV=observed))
    _assert_complete(check, "xps_c1s_calibration")
    assert check.status is expected


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (284.7, 284.9, CheckStatus.PASS),
        (284.3, 285.3, CheckStatus.WARN),
    ],
)
def test_c1s_calibration_boundaries_are_symmetric(
    low: float, high: float, expected: CheckStatus
) -> None:
    below = check_xps_c1s_calibration(_make_xps(c1s_observed_eV=low))
    above = check_xps_c1s_calibration(_make_xps(c1s_observed_eV=high))
    assert below.status is above.status is expected


def test_c1s_calibration_requires_observed_peak() -> None:
    with pytest.raises(ValueError, match="c1s_observed_eV"):
        check_xps_c1s_calibration(_make_xps(c1s_observed_eV=None))


def test_c1s_calibration_rejects_inverted_thresholds() -> None:
    with pytest.raises(ValueError, match="fail_drift_eV"):
        check_xps_c1s_calibration(_make_xps(), warn_drift_eV=0.5, fail_drift_eV=0.2)


# --- FTIR ligand binding ----------------------------------------------------


def test_ftir_binding_passes_for_carboxylate_shift() -> None:
    check = check_ftir_ligand_binding(_make_ftir())
    _assert_complete(check, "ftir_ligand_binding")
    assert check.status is CheckStatus.PASS
    assert "shift=-150.0 cm-1 red shift" in check.measured_vs_threshold


def test_ftir_binding_shift_sign_is_bound_minus_free() -> None:
    blue = check_ftir_ligand_binding(
        _make_ftir(free_ligand_band_cm1=1560.0, bound_ligand_band_cm1=1600.0)
    )
    assert "shift=+40.0 cm-1 blue shift" in blue.measured_vs_threshold
    assert "|nu_bound - nu_free|" in blue.trigger_condition


def test_ftir_binding_warns_without_shift() -> None:
    check = check_ftir_ligand_binding(_make_ftir(bound_ligand_band_cm1=1706.0))
    assert check.status is CheckStatus.WARN
    assert "no resolvable shift" in check.measured_vs_threshold


def test_ftir_binding_resolution_raises_threshold() -> None:
    record = _make_ftir(bound_ligand_band_cm1=1698.0, resolution_cm1=8.0)
    assert check_ftir_ligand_binding(record).status is CheckStatus.WARN
    sharp = _make_ftir(bound_ligand_band_cm1=1698.0, resolution_cm1=2.0)
    assert check_ftir_ligand_binding(sharp).status is CheckStatus.PASS


def test_ftir_binding_mode_mismatch_adds_allowance() -> None:
    same = _make_ftir(bound_ligand_band_cm1=1697.0)
    assert check_ftir_ligand_binding(same).status is CheckStatus.PASS
    mismatch = _make_ftir(bound_ligand_band_cm1=1697.0, free_ligand_reference_mode=FTIRMode.KBR)
    assert check_ftir_ligand_binding(mismatch).status is CheckStatus.WARN
    unstated = _make_ftir(bound_ligand_band_cm1=1697.0, free_ligand_reference_mode=None)
    check = check_ftir_ligand_binding(unstated)
    assert check.status is CheckStatus.WARN
    assert "unstated" in check.measured_vs_threshold


def test_ftir_binding_warns_kbr_water_overlap() -> None:
    record = _make_ftir(
        mode=FTIRMode.KBR,
        atr_crystal=None,
        free_ligand_reference_mode=FTIRMode.KBR,
        free_ligand_band_cm1=1710.0,
        bound_ligand_band_cm1=1640.0,
    )
    check = check_ftir_ligand_binding(record)
    assert check.status is CheckStatus.WARN
    assert "adsorbed-water" in check.measured_vs_threshold


def test_ftir_water_window_checks_free_band_against_reference_mode() -> None:
    record = _make_ftir(
        mode=FTIRMode.ATR,
        free_ligand_reference_mode=FTIRMode.KBR,
        free_ligand_band_cm1=1640.0,
        bound_ligand_band_cm1=1550.0,
    )
    check = check_ftir_ligand_binding(record)
    assert check.status is CheckStatus.WARN
    assert "adsorbed-water" in check.measured_vs_threshold


def test_ftir_water_window_checks_bound_band_only_for_kbr_sample() -> None:
    record = _make_ftir(
        mode=FTIRMode.KBR,
        atr_crystal=None,
        free_ligand_reference_mode=FTIRMode.ATR,
        free_ligand_band_cm1=1640.0,
        bound_ligand_band_cm1=1550.0,
    )
    check = check_ftir_ligand_binding(record)
    assert check.status is CheckStatus.PASS
    assert "adsorbed-water" not in check.measured_vs_threshold


def test_ftir_binding_rejects_bad_min_shift() -> None:
    with pytest.raises(ValueError, match="min_shift_cm1"):
        check_ftir_ligand_binding(_make_ftir(), min_shift_cm1=0.0)
