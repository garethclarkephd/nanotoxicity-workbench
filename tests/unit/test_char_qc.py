"""Unit tests for multimodal characterization QC guardrails and FAIR bundle I/O.

All records and values in this module are synthetic unit-test fixtures tagged
with ``DataOrigin.UNIT_TEST_SYNTHETIC``.
"""

import json
import math
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from nanotox_workbench.characterization import (
    MAGNETITE_FE3O4_311_D_ANGSTROM,
    MAGNETITE_FE3O4_A_ANGSTROM,
    CharacterizationBundle,
    bragg_d_spacing_angstrom,
    bragg_two_theta_deg,
    check_bioassay_interference,
    check_dls_vs_tem_delta,
    check_xrd_wavelength_consistency,
    read_fair_bundle,
    write_fair_bundle,
)
from nanotox_workbench.schemas.characterization import (
    XRD_WAVELENGTH_ANGSTROM,
    AssayType,
    BioassayRecord,
    DLSAnalysisMethod,
    DLSZetaRecord,
    DoseMetric,
    RadiationSource,
    TEMRecord,
    XRDRecord,
)
from nanotox_workbench.schemas.verification import CheckStatus, DataOrigin, VerificationCheck


def _make_dls(
    *,
    dh_nm: float = 28.0,
    pdi: float = 0.14,
    data_origin: DataOrigin = DataOrigin.UNIT_TEST_SYNTHETIC,
) -> DLSZetaRecord:
    return DLSZetaRecord(
        data_origin=data_origin,
        solvent="water",
        viscosity_mPa_s=0.89,
        refractive_index=1.333,
        temperature_C=25.0,
        pH=7.4,
        ionic_strength_mM=150.0,
        scattering_angle_deg=173.0,
        analysis_method=DLSAnalysisMethod.CUMULANT,
        Dh_nm=dh_nm,
        PDI=pdi,
        zeta_mV=-18.5,
        instrument_metadata={
            "model": "synthetic-dls-01",
            "attenuator": 7,
            "temperature_ctrl": True,
            "runs": 3.0,
            "note": None,
        },
        units={"Dh_nm": "nm", "zeta_mV": "mV"},
        uncertainty={"Dh_nm": 1.2, "zeta_mV": 0.9},
        qc_flags=["baseline_ok"],
    )


def _make_tem(
    *,
    d_tem_nm: float = 20.0,
    shell_thickness_nm: float | None = None,
    data_origin: DataOrigin = DataOrigin.UNIT_TEST_SYNTHETIC,
) -> TEMRecord:
    return TEMRecord(
        data_origin=data_origin,
        accelerating_voltage_kV=200.0,
        pixel_calibration_nm_per_px=0.12,
        stained=False,
        n_particles_counted=150,
        d_TEM_nm=d_tem_nm,
        shell_thickness_nm=shell_thickness_nm,
        aspect_ratio=1.06,
    )


def _make_xrd(
    *,
    source: RadiationSource = RadiationSource.CO_KALPHA,
    data_origin: DataOrigin = DataOrigin.UNIT_TEST_SYNTHETIC,
) -> XRDRecord:
    return XRDRecord(
        data_origin=data_origin,
        radiation_source=source,
        two_theta_min_deg=20.0,
        two_theta_max_deg=80.0,
        step_size_deg=0.02,
    )


def _make_bioassay(
    *,
    assay_type: AssayType = AssayType.MTT,
    data_origin: DataOrigin = DataOrigin.UNIT_TEST_SYNTHETIC,
) -> BioassayRecord:
    return BioassayRecord(
        data_origin=data_origin,
        cell_line="TEST-CELL-1",
        serum_percent=10.0,
        assay_type=assay_type,
        dose_metric=DoseMetric.MASS,
        exposure_time_h=24.0,
        replicate_group_id="batch-syn-01",
        biological_replicate_id="bio-1",
        technical_replicate_id="tech-1",
    )


def _assert_complete_verification_check(check: VerificationCheck) -> None:
    assert isinstance(check, VerificationCheck)
    assert check.check_name
    assert isinstance(check.status, CheckStatus)
    assert check.mechanism
    assert check.trigger_condition
    assert check.scientific_rationale
    assert check.measured_vs_threshold
    dumped = check.model_dump(mode="json")
    assert set(dumped) == {
        "check_name",
        "status",
        "mechanism",
        "trigger_condition",
        "scientific_rationale",
        "measured_vs_threshold",
    }
    assert dumped["status"] in {"pass", "warn", "fail"}


def test_bragg_round_trip_magnetite_311_positions() -> None:
    """COD:9007644 Fe3O4 (311) reflection falls near 41.4 deg (Co) and 35.4 deg (Cu)."""
    expected_d = MAGNETITE_FE3O4_A_ANGSTROM / math.sqrt(11.0)
    assert MAGNETITE_FE3O4_311_D_ANGSTROM == pytest.approx(expected_d, rel=1e-9)

    two_theta_co = bragg_two_theta_deg(
        MAGNETITE_FE3O4_311_D_ANGSTROM,
        XRD_WAVELENGTH_ANGSTROM[RadiationSource.CO_KALPHA],
    )
    two_theta_cu = bragg_two_theta_deg(
        MAGNETITE_FE3O4_311_D_ANGSTROM,
        XRD_WAVELENGTH_ANGSTROM[RadiationSource.CU_KALPHA],
    )

    assert two_theta_co == pytest.approx(41.39, abs=0.05)
    assert two_theta_cu == pytest.approx(35.44, abs=0.05)

    assert bragg_d_spacing_angstrom(
        two_theta_co, XRD_WAVELENGTH_ANGSTROM[RadiationSource.CO_KALPHA]
    ) == pytest.approx(MAGNETITE_FE3O4_311_D_ANGSTROM, rel=1e-9)
    assert bragg_d_spacing_angstrom(
        two_theta_cu, XRD_WAVELENGTH_ANGSTROM[RadiationSource.CU_KALPHA]
    ) == pytest.approx(MAGNETITE_FE3O4_311_D_ANGSTROM, rel=1e-9)


@pytest.mark.parametrize(
    ("peak_deg", "correct_source", "wrong_source"),
    [
        (41.39, RadiationSource.CO_KALPHA, RadiationSource.CU_KALPHA),
        (35.44, RadiationSource.CU_KALPHA, RadiationSource.CO_KALPHA),
    ],
)
def test_xrd_wavelength_consistency_detects_co_cu_mismatch(
    peak_deg: float,
    correct_source: RadiationSource,
    wrong_source: RadiationSource,
) -> None:
    """Correct K-alpha source passes; swapped Co/Cu K-alpha source fails and is flagged."""
    passed = check_xrd_wavelength_consistency(peak_deg, correct_source)
    failed = check_xrd_wavelength_consistency(peak_deg, wrong_source)

    _assert_complete_verification_check(passed)
    _assert_complete_verification_check(failed)

    assert passed.check_name == "xrd_wavelength_consistency"
    assert passed.status is CheckStatus.PASS

    assert failed.check_name == "xrd_wavelength_consistency"
    assert failed.status is CheckStatus.FAIL
    assert correct_source.value in failed.measured_vs_threshold


def test_xrd_wavelength_consistency_rejects_unphysical_inputs() -> None:
    """Out-of-range 2-theta or non-positive d-spacing/tolerance raise ValueError."""
    with pytest.raises(ValueError, match="two_theta"):
        check_xrd_wavelength_consistency(0.0, RadiationSource.CO_KALPHA)
    with pytest.raises(ValueError, match="two_theta"):
        check_xrd_wavelength_consistency(180.0, RadiationSource.CU_KALPHA)
    with pytest.raises(ValueError, match="d_spacing"):
        check_xrd_wavelength_consistency(
            41.39, RadiationSource.CO_KALPHA, reference_d_spacing_angstrom=-1.0
        )
    with pytest.raises(ValueError, match="tolerance"):
        check_xrd_wavelength_consistency(41.39, RadiationSource.CO_KALPHA, tolerance_angstrom=0.0)
    with pytest.raises(ValueError, match="wavelength"):
        bragg_d_spacing_angstrom(40.0, 0.0)


def test_dls_vs_tem_delta_warns_when_exceeding_threshold() -> None:
    """DLS hydrodynamic diameter far above TEM dry diameter emits a warning."""
    tem_bare = _make_tem(d_tem_nm=15.0, shell_thickness_nm=None)
    dls_close = _make_dls(dh_nm=20.0)
    dls_ratio_high = _make_dls(dh_nm=30.0)

    check_pass = check_dls_vs_tem_delta(dls_close, tem_bare)
    check_warn = check_dls_vs_tem_delta(dls_ratio_high, tem_bare)

    _assert_complete_verification_check(check_pass)
    _assert_complete_verification_check(check_warn)

    assert check_pass.check_name == "dls_vs_tem_delta"
    assert check_pass.status is CheckStatus.PASS
    assert check_warn.status is CheckStatus.WARN


def test_dls_vs_tem_delta_accounts_for_shell_and_large_absolute_delta() -> None:
    """TEM shell thickness enters dry diameter; large absolute delta warns even at low ratio."""
    tem_coated = _make_tem(d_tem_nm=20.0, shell_thickness_nm=5.0)  # total dry = 30 nm
    check_coated_ok = check_dls_vs_tem_delta(_make_dls(dh_nm=38.0), tem_coated)
    assert check_coated_ok.status is CheckStatus.PASS

    tem_large = _make_tem(d_tem_nm=100.0)
    check_delta_warn = check_dls_vs_tem_delta(_make_dls(dh_nm=130.0), tem_large)
    assert check_delta_warn.status is CheckStatus.WARN

    check_inverted_warn = check_dls_vs_tem_delta(_make_dls(dh_nm=12.0), _make_tem(d_tem_nm=20.0))
    assert check_inverted_warn.status is CheckStatus.WARN


@pytest.mark.parametrize("assay_type", [AssayType.MTT, AssayType.LDH, AssayType.HEMOLYSIS])
def test_bioassay_interference_colorimetric_requires_absorbance_control(
    assay_type: AssayType,
) -> None:
    """Colorimetric assays warn when absorbance interference control is absent."""
    record = _make_bioassay(assay_type=assay_type)
    missing = check_bioassay_interference(record, has_absorbance_control=False)
    present = check_bioassay_interference(record, has_absorbance_control=True)

    _assert_complete_verification_check(missing)
    _assert_complete_verification_check(present)

    assert missing.check_name == "bioassay_interference"
    assert missing.status is CheckStatus.WARN
    assert present.status is CheckStatus.PASS


def test_bioassay_interference_fluorescent_and_luminescent() -> None:
    """Fluorescent assays require fluorescence control; luminescent ATP passes."""
    dcfh = _make_bioassay(assay_type=AssayType.DCFH_DA)
    warn_check = check_bioassay_interference(
        dcfh, has_absorbance_control=True, has_fluorescence_control=False
    )
    pass_check = check_bioassay_interference(dcfh, has_fluorescence_control=True)

    _assert_complete_verification_check(warn_check)
    _assert_complete_verification_check(pass_check)
    assert warn_check.status is CheckStatus.WARN
    assert pass_check.status is CheckStatus.PASS

    atp_check = check_bioassay_interference(_make_bioassay(assay_type=AssayType.ATP))
    _assert_complete_verification_check(atp_check)
    assert atp_check.status is CheckStatus.PASS


def test_fair_bundle_round_trip_parquet_and_jsonld(tmp_path: Path) -> None:
    """Bundle writes Parquet tables + JSON-LD manifest and restores validated records."""
    dls = _make_dls(dh_nm=32.0)
    tem = _make_tem(d_tem_nm=18.0, shell_thickness_nm=2.0)
    xrd = _make_xrd(source=RadiationSource.CO_KALPHA)
    bio = _make_bioassay(assay_type=AssayType.MTT)
    checks = [
        check_xrd_wavelength_consistency(41.39, xrd.radiation_source),
        check_dls_vs_tem_delta(dls, tem),
        check_bioassay_interference(bio, has_absorbance_control=False),
    ]
    bundle = CharacterizationBundle(
        bundle_id="syn-bundle-001",
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        dls_zeta=[dls],
        tem=[tem],
        xrd=[xrd],
        bioassay=[bio],
        qc_checks=checks,
    )

    bundle_dir = tmp_path / "fair_bundle"
    manifest_path = write_fair_bundle(bundle, bundle_dir, in_unit_test=True)

    assert manifest_path.name == "manifest.jsonld"
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "@context" in manifest
    assert manifest["@type"] == "nanotox:CharacterizationBundle"
    assert manifest["data_origin"] == DataOrigin.UNIT_TEST_SYNTHETIC.value
    assert set(manifest["tables"]) == {"dls_zeta", "tem", "xrd", "bioassay"}
    for info in manifest["tables"].values():
        table_path = bundle_dir / info["path"]
        assert table_path.is_file()
        assert pq.read_table(table_path).num_rows == info["row_count"] == 1

    restored = read_fair_bundle(bundle_dir, in_unit_test=True)
    assert restored == bundle
    assert restored.xrd[0].wavelength_angstrom == pytest.approx(1.78897)


def test_fair_bundle_enforces_origin_and_checksum_integrity(tmp_path: Path) -> None:
    """Bundle I/O blocks synthetic data outside unit tests and rejects corrupted tables."""
    bundle = CharacterizationBundle(
        bundle_id="syn-bundle-guard",
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        xrd=[_make_xrd(source=RadiationSource.CU_KALPHA)],
    )
    bundle_dir = tmp_path / "guarded_bundle"

    with pytest.raises(ValueError, match="unit_test_synthetic"):
        write_fair_bundle(bundle, bundle_dir, in_unit_test=False)

    write_fair_bundle(bundle, bundle_dir, in_unit_test=True)
    with pytest.raises(ValueError, match="unit_test_synthetic"):
        read_fair_bundle(bundle_dir, in_unit_test=False)

    # Corrupt the parquet table to verify SHA-256 tamper detection.
    xrd_parquet = bundle_dir / "xrd.parquet"
    xrd_parquet.write_bytes(xrd_parquet.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="checksum"):
        read_fair_bundle(bundle_dir, in_unit_test=True)


def test_fair_bundle_rejects_mismatched_record_origin(tmp_path: Path) -> None:
    """A record whose data_origin differs from the bundle manifest must be rejected."""
    bundle = CharacterizationBundle(
        bundle_id="syn-bundle-mismatch",
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        tem=[_make_tem(data_origin=DataOrigin.USER_LAB)],
    )
    with pytest.raises(ValueError, match="data_origin"):
        write_fair_bundle(bundle, tmp_path / "mismatch_bundle", in_unit_test=True)


def test_dls_vs_tem_rejects_non_finite_sizes() -> None:
    with pytest.raises(ValueError, match="finite"):
        check_dls_vs_tem_delta(_make_dls(dh_nm=math.inf), _make_tem(d_tem_nm=math.inf))


def test_bragg_two_theta_rejects_sin_theta_of_one() -> None:
    with pytest.raises(ValueError):
        bragg_two_theta_deg(1.5406 / 2.0, 1.5406)


@pytest.mark.parametrize(
    "bad_path",
    ["", ".", "../evil.parquet", "sub/table.parquet", "C:\\evil.parquet"],
)
def test_fair_bundle_rejects_unsafe_table_paths(tmp_path: Path, bad_path: str) -> None:
    """Manifest table paths escaping bundle directory must be rejected."""
    bundle_dir = tmp_path / "traversal_bundle"
    bundle_dir.mkdir()
    manifest = {
        "schema_version": "1",
        "bundle_id": "bad",
        "data_origin": "unit_test_synthetic",
        "tables": {"tem": {"path": bad_path, "sha256": "0" * 64}},
    }
    (bundle_dir / "manifest.jsonld").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe table path"):
        read_fair_bundle(bundle_dir, in_unit_test=True)


def test_fair_bundle_error_paths(tmp_path: Path) -> None:
    """Exercise missing manifest, malformed JSON, bad schema, unknown table, missing parquet."""
    with pytest.raises(FileNotFoundError, match="missing bundle manifest"):
        read_fair_bundle(tmp_path / "does_not_exist", in_unit_test=True)

    d = tmp_path / "bad_manifest"
    d.mkdir()
    mp = d / "manifest.jsonld"

    mp.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError):
        read_fair_bundle(d, in_unit_test=True)

    mp.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        read_fair_bundle(d, in_unit_test=True)

    mp.write_text(json.dumps({"bundle_id": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="data_origin"):
        read_fair_bundle(d, in_unit_test=True)

    mp.write_text(
        json.dumps({"data_origin": "unit_test_synthetic", "tables": []}), encoding="utf-8"
    )
    with pytest.raises(TypeError, match="JSON object"):
        read_fair_bundle(d, in_unit_test=True)

    mp.write_text(
        json.dumps({"data_origin": "unit_test_synthetic", "tables": {"bogus": {}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown modality"):
        read_fair_bundle(d, in_unit_test=True)

    mp.write_text(
        json.dumps(
            {"data_origin": "unit_test_synthetic", "tables": {"tem": {"path": "tem.parquet"}}}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid manifest entry"):
        read_fair_bundle(d, in_unit_test=True)

    mp.write_text(
        json.dumps(
            {
                "data_origin": "unit_test_synthetic",
                "tables": {"tem": {"path": "tem.parquet", "sha256": "0" * 64}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="missing parquet"):
        read_fair_bundle(d, in_unit_test=True)
