"""Unit tests for verification schemas, provenance badges, and data-origin rules."""

import pytest
from pydantic import ValidationError

from nanotox_workbench.schemas.verification import (
    CheckStatus,
    DataOrigin,
    ProvenanceBadge,
    VerificationCheck,
    assert_origin_allowed,
    badge_is_qualified,
)


def _valid_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "check_name": "dls_vs_tem_delta",
        "status": CheckStatus.WARN,
        "mechanism": "Relative hydrodynamic-to-dry diameter ratio check",
        "trigger_condition": "D_h / d_TEM > 1.5 in dispersion buffer",
        "scientific_rationale": "Excessive ratio indicates colloidal aggregation.",
        "measured_vs_threshold": "D_h/d_TEM = 2.10 dimensionless (bound <= 1.50)",
    }
    payload.update(overrides)
    return payload


def test_missing_mechanism_raises_validation_error() -> None:
    """Missing required mechanism field must raise ValidationError."""
    payload = _valid_payload()
    payload.pop("mechanism")
    with pytest.raises(ValidationError):
        VerificationCheck.model_validate(payload)


def test_status_json_serialization() -> None:
    """JSON-mode dump must serialize CheckStatus enum to its lowercase string."""
    check = VerificationCheck.model_validate(_valid_payload(status=CheckStatus.WARN))
    assert check.model_dump(mode="json")["status"] == "warn"


def test_check_name_pattern_rejects_non_snake_case() -> None:
    """Non-snake_case check_name values such as 'Bad Name' must be rejected."""
    with pytest.raises(ValidationError):
        VerificationCheck.model_validate(_valid_payload(check_name="Bad Name"))


def test_extra_forbid_and_frozen_and_non_empty() -> None:
    """Model must forbid extra keys, reject blank text, and enforce immutability."""
    with pytest.raises(ValidationError):
        VerificationCheck.model_validate(_valid_payload(unexpected_field="x"))
    with pytest.raises(ValidationError):
        VerificationCheck.model_validate(_valid_payload(mechanism="   "))
    check = VerificationCheck.model_validate(_valid_payload())
    with pytest.raises(ValidationError):
        check.status = CheckStatus.FAIL


def test_assert_origin_allowed_enforces_unit_test_boundary() -> None:
    """Synthetic origin must fail outside unit tests and pass inside unit tests."""
    with pytest.raises(ValueError, match="unit_test_synthetic"):
        assert_origin_allowed(DataOrigin.UNIT_TEST_SYNTHETIC, in_unit_test=False)
    assert_origin_allowed(DataOrigin.UNIT_TEST_SYNTHETIC, in_unit_test=True)
    assert_origin_allowed(DataOrigin.REAL_PUBLIC, in_unit_test=False)
    assert_origin_allowed(DataOrigin.USER_LAB, in_unit_test=False)


def test_badge_is_qualified_truth_table() -> None:
    """Only measured, mechanistic_model, and calibrated_ml badges are qualified."""
    expected = {
        ProvenanceBadge.MEASURED: True,
        ProvenanceBadge.MECHANISTIC_MODEL: True,
        ProvenanceBadge.CALIBRATED_ML: True,
        ProvenanceBadge.OUT_OF_DOMAIN: False,
        ProvenanceBadge.NOT_MODELED: False,
        ProvenanceBadge.UNAVAILABLE: False,
    }
    assert {badge: badge_is_qualified(badge) for badge in ProvenanceBadge} == expected
