# new-file: tests the characterization schemas module, distinct from verification schemas
"""Unit tests for mandatory validation in the v0.1 characterization schemas."""

import pytest
from pydantic import ValidationError

from nanotox_workbench.schemas.characterization import (
    PHASE2_MODALITY_REGISTRY,
    XRD_WAVELENGTH_ANGSTROM,
    BioassayRecord,
    RadiationSource,
    XRDRecord,
)
from nanotox_workbench.schemas.verification import DataOrigin


def _xrd_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "radiation_source": RadiationSource.CU_KALPHA,
        "two_theta_min_deg": 10.0,
        "two_theta_max_deg": 80.0,
        "step_size_deg": 0.02,
        "data_origin": DataOrigin.REAL_PUBLIC,
    }
    payload.update(overrides)
    return payload


def _bioassay_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "cell_line": "A549",
        "serum_percent": 10.0,
        "assay_type": "MTT",
        "dose_metric": "mass",
        "exposure_time_h": 24.0,
        "replicate_group_id": "rg-001",
        "data_origin": DataOrigin.USER_LAB,
    }
    payload.update(overrides)
    return payload


def test_xrd_without_radiation_source_raises() -> None:
    """XRD records must declare the radiation source explicitly; no default allowed."""
    payload = _xrd_payload()
    del payload["radiation_source"]
    with pytest.raises(ValidationError):
        XRDRecord.model_validate(payload)


def test_xrd_with_invalid_radiation_source_raises() -> None:
    """Only the co_kalpha and cu_kalpha radiation sources are accepted."""
    with pytest.raises(ValidationError):
        XRDRecord.model_validate(_xrd_payload(radiation_source="mo_kalpha"))


def test_bioassay_without_replicate_group_id_raises() -> None:
    """Bioassay records must carry a replicate group id; no default allowed."""
    payload = _bioassay_payload()
    del payload["replicate_group_id"]
    with pytest.raises(ValidationError):
        BioassayRecord.model_validate(payload)


def test_bioassay_with_empty_replicate_group_id_raises() -> None:
    """An empty or whitespace-only replicate group id must be rejected."""
    with pytest.raises(ValidationError):
        BioassayRecord.model_validate(_bioassay_payload(replicate_group_id="   "))


def test_xrd_wavelength_mapping_matches_kalpha_values() -> None:
    """Co K-alpha maps to 1.78897 Angstrom and Cu K-alpha to 1.5406 Angstrom."""
    assert XRD_WAVELENGTH_ANGSTROM[RadiationSource.CO_KALPHA] == pytest.approx(1.78897)
    assert XRD_WAVELENGTH_ANGSTROM[RadiationSource.CU_KALPHA] == pytest.approx(1.5406)

    cobalt = XRDRecord.model_validate(_xrd_payload(radiation_source=RadiationSource.CO_KALPHA))
    copper = XRDRecord.model_validate(_xrd_payload(radiation_source=RadiationSource.CU_KALPHA))
    assert cobalt.wavelength_angstrom == pytest.approx(1.78897)
    assert copper.wavelength_angstrom == pytest.approx(1.5406)


def test_phase2_registry_keys_are_exactly_the_reserved_nine() -> None:
    """Phase 2 registry reserves exactly the nine listed modality keys."""
    assert set(PHASE2_MODALITY_REGISTRY) == {
        "nta",
        "sem",
        "hrs",
        "tpm",
        "hplc",
        "flow_cytometry",
        "confocal_zstack",
        "mri",
        "magnetic_hyperthermia",
    }
