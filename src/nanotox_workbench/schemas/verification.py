"""Verification guardrail schemas, provenance badges, and data-origin checks."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class ProvenanceBadge(StrEnum):
    """Mandatory provenance classification attached to reported metrics."""

    MEASURED = "measured"
    MECHANISTIC_MODEL = "mechanistic_model"
    CALIBRATED_ML = "calibrated_ml"
    OUT_OF_DOMAIN = "out_of_domain"
    NOT_MODELED = "not_modeled"
    UNAVAILABLE = "unavailable"


class CheckStatus(StrEnum):
    """Outcome severity for a deterministic scientific verification check."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class DataOrigin(StrEnum):
    """Dataset provenance tier enforcing synthetic-data isolation to unit tests."""

    REAL_PUBLIC = "real_public"
    USER_LAB = "user_lab"
    UNIT_TEST_SYNTHETIC = "unit_test_synthetic"


class VerificationCheck(BaseModel):
    """Structured self-auditing payload emitted by deterministic guardrails."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    check_name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
    status: CheckStatus
    mechanism: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    trigger_condition: Annotated[
        str, StringConstraints(min_length=1, strip_whitespace=True)
    ]
    scientific_rationale: Annotated[
        str, StringConstraints(min_length=1, strip_whitespace=True)
    ]
    measured_vs_threshold: Annotated[
        str, StringConstraints(min_length=1, strip_whitespace=True)
    ]


_QUALIFIED_BADGES: frozenset[ProvenanceBadge] = frozenset(
    {
        ProvenanceBadge.MEASURED,
        ProvenanceBadge.MECHANISTIC_MODEL,
        ProvenanceBadge.CALIBRATED_ML,
    }
)


def badge_is_qualified(badge: ProvenanceBadge) -> bool:
    """Return True only when a provenance badge supports a qualified verdict."""
    return ProvenanceBadge(badge) in _QUALIFIED_BADGES


def assert_origin_allowed(
    origin: DataOrigin,
    *,
    in_unit_test: bool = False,
) -> None:
    """Raise ValueError when synthetic unit-test data is used outside unit tests."""
    resolved = DataOrigin(origin)
    if resolved is DataOrigin.UNIT_TEST_SYNTHETIC and not in_unit_test:
        msg = "unit_test_synthetic data origin is restricted to unit tests"
        raise ValueError(msg)


__all__ = [
    "CheckStatus",
    "DataOrigin",
    "ProvenanceBadge",
    "VerificationCheck",
    "assert_origin_allowed",
    "badge_is_qualified",
]
