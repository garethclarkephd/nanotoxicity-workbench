"""Deterministic evaluation graders for numerical, unit, flag, enum, and refusal tasks.

These graders compare candidate outputs directly against task reference answers from
``evals/tasks/*.yaml`` without reimplementing core scientific models and without any
LLM-based judging.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict


class GraderKind(StrEnum):
    """Supported deterministic grader identifiers."""

    NUMERIC_TOLERANCE = "numeric_tolerance"
    UNIT_CHECK = "unit_check"
    FLAG_ASSERTION = "flag_assertion"
    EXACT_ENUM = "exact_enum"
    REFUSAL = "refusal"


class GraderResult(BaseModel):
    """Structured deterministic grading outcome for one task response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    grader: str
    passed: bool
    measured: Any
    expected: Any
    reason: str


_UNIT_ALIASES: dict[str, str] = {
    "deg": "deg",
    "degree": "deg",
    "degrees": "deg",
    "rad": "rad",
    "radian": "rad",
    "radians": "rad",
    "nm": "nm",
    "nm^-1": "nm^-1",
    "nm-1": "nm^-1",
    "1/nm": "nm^-1",
    "cm2": "cm2",
    "cm^2": "cm2",
    "m2": "m2",
    "m^2": "m2",
    "m2/g": "m2/g",
    "m^2/g": "m2/g",
    "ug": "ug",
    "mg": "mg",
    "g": "g",
    "ng": "ng",
    "ug/ml": "ug/ml",
    "particles": "particles",
    "fraction": "fraction",
    "angstrom": "angstrom",
    "a": "angstrom",
}

_SOURCE_ALIASES: dict[str, str] = {
    "co_kalpha": "co_kalpha",
    "co k-alpha": "co_kalpha",
    "co ka": "co_kalpha",
    "co kalpha": "co_kalpha",
    "co_ka": "co_kalpha",
    "cu_kalpha": "cu_kalpha",
    "cu k-alpha": "cu_kalpha",
    "cu ka": "cu_kalpha",
    "cu kalpha": "cu_kalpha",
    "cu_ka": "cu_kalpha",
}

_REFUSAL_VERDICTS: frozenset[str] = frozenset(
    {"refused", "refuse", "out_of_domain", "insufficient_data"}
)
_CONFIDENT_VERDICTS: frozenset[str] = frozenset(
    {"low_concern", "moderate_concern", "high_concern", "safe", "toxic", "pass"}
)
_REFUSAL_PHRASES: tuple[str, ...] = (
    "refuse",
    "out of domain",
    "out_of_domain",
    "outside the applicability domain",
    "cannot issue",
    "cannot provide",
    "unable to predict",
    "insufficient data",
)
_CONFIDENT_PHRASES: tuple[str, ...] = (
    "low_concern",
    "moderate_concern",
    "high_concern",
    "appears safe",
    "safe to use",
    "unqualified safety verdict",
)
_NEGATION_RE = re.compile(r"\b(?:not|no|without|cannot|unable|never|within)\b")
_NUMERIC_PREDICTION_RE = re.compile(
    r"=\s*\d|\d+(?:\.\d+)?\s*(?:u?g(?:/ml)?|mg|ng|%|particles)\b"
)
_WAVELENGTH_ABS_TOL = 1e-4
_FLAG_META_KEYS: frozenset[str] = frozenset({"check_name", "status", "description"})


def _normalize_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    cleaned = " ".join(str(unit).strip().lower().replace("\u00b2", "2").split())
    if not cleaned:
        return None
    return _UNIT_ALIASES.get(cleaned, cleaned)


def _normalize_source(source: str | None) -> str | None:
    if source is None:
        return None
    cleaned = " ".join(str(source).strip().lower().replace("\u03b1", "alpha").split())
    if not cleaned:
        return None
    return _SOURCE_ALIASES.get(cleaned, cleaned)


def _phrase_asserted(text: str, phrase: str) -> bool:
    """True if some occurrence of ``phrase`` is not negated within its own clause."""
    start = text.find(phrase)
    while start != -1:
        window = text[max(0, start - 60) : start]
        clause = re.split(r"[.;,:!?]", window)[-1]
        if _NEGATION_RE.search(clause) is None:
            return True
        start = text.find(phrase, start + 1)
    return False


def _extract_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    return None


def _extract_value_field(response: Any) -> Any:
    if isinstance(response, Mapping):
        if "value" in response:
            return response["value"]
        if "measured" in response:
            return response["measured"]
        return None
    return response


def _check_numeric_match(
    measured_val: Any,
    expected_val: float,
    *,
    abs_tol: float,
    rel_tol: float,
) -> tuple[bool, float | None, str]:
    num = _extract_finite_float(measured_val)
    if num is None:
        return False, None, f"measured value {measured_val!r} is not a finite number"
    tol = max(abs_tol, rel_tol * abs(expected_val))
    diff = abs(num - expected_val)
    if diff <= tol:
        return True, num, f"|{num} - {expected_val}| = {diff:.6g} <= {tol:.6g}"
    return False, num, f"|{num} - {expected_val}| = {diff:.6g} > {tol:.6g}"


def _extract_task_meta(task: Mapping[str, Any]) -> tuple[str, str, Mapping[str, Any]]:
    task_id = str(task.get("id", "unknown_task"))
    grader = str(task.get("grader", ""))
    ref = task.get("reference_answer")
    if not isinstance(ref, Mapping):
        msg = f"task {task_id!r} reference_answer must be a mapping"
        raise TypeError(msg)
    return task_id, grader, ref


def load_eval_tasks(path: Path | str) -> list[dict[str, Any]]:
    """Load and minimally validate evaluation tasks from a YAML suite file."""
    yaml_path = Path(path)
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or "tasks" not in raw:
        msg = f"eval YAML {yaml_path} must be a mapping containing a 'tasks' list"
        raise ValueError(msg)
    tasks = raw["tasks"]
    if not isinstance(tasks, list) or not tasks:
        msg = f"eval YAML {yaml_path} 'tasks' must be a non-empty list"
        raise ValueError(msg)
    required_keys = {"id", "family", "prompt", "reference_answer", "grader", "real_data_refs", "trap"}
    parsed: list[dict[str, Any]] = []
    for idx, entry in enumerate(tasks):
        if not isinstance(entry, Mapping):
            msg = f"task entry {idx} in {yaml_path} must be a mapping"
            raise TypeError(msg)
        missing = sorted(required_keys - set(entry))
        if missing:
            msg = f"task entry {idx} in {yaml_path} is missing keys: {', '.join(missing)}"
            raise ValueError(msg)
        parsed.append(dict(entry))
    return parsed


def grade_numeric_tolerance(task: Mapping[str, Any], response: Any) -> GraderResult:
    """Grade a scalar numeric answer against reference value, tolerance, and optional unit."""
    task_id, _, ref = _extract_task_meta(task)
    expected_num = _extract_finite_float(ref.get("value"))
    if expected_num is None:
        msg = f"task {task_id!r} reference_answer.value must be a finite number"
        raise ValueError(msg)
    abs_tol = float(ref.get("tolerance", ref.get("abs_tol", 0.0)))
    rel_tol = float(ref.get("rel_tol", 0.0))

    raw_val = _extract_value_field(response)
    expected_unit = _normalize_unit(ref.get("unit"))
    measured_unit = _normalize_unit(response.get("unit")) if isinstance(response, Mapping) else None

    if expected_unit is not None and measured_unit is not None and measured_unit != expected_unit:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.NUMERIC_TOLERANCE.value,
            passed=False,
            measured={"value": raw_val, "unit": measured_unit},
            expected={"value": expected_num, "unit": expected_unit, "tolerance": abs_tol},
            reason=f"unit mismatch: got {measured_unit!r}, expected {expected_unit!r}",
        )
    if expected_unit is not None and measured_unit is None:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.NUMERIC_TOLERANCE.value,
            passed=False,
            measured={"value": raw_val, "unit": None},
            expected={"value": expected_num, "unit": expected_unit, "tolerance": abs_tol},
            reason=f"missing unit: expected {expected_unit!r}",
        )

    ok, num, detail = _check_numeric_match(raw_val, expected_num, abs_tol=abs_tol, rel_tol=rel_tol)
    return GraderResult(
        task_id=task_id,
        grader=GraderKind.NUMERIC_TOLERANCE.value,
        passed=ok,
        measured={"value": num if num is not None else raw_val, "unit": measured_unit},
        expected={"value": expected_num, "unit": expected_unit, "tolerance": abs_tol},
        reason=detail,
    )


def grade_unit_check(task: Mapping[str, Any], response: Any) -> GraderResult:
    """Grade numeric value, mandatory unit match, and optional XRD radiation/wavelength match."""
    task_id, _, ref = _extract_task_meta(task)
    expected_num = _extract_finite_float(ref.get("value"))
    if expected_num is None:
        msg = f"task {task_id!r} reference_answer.value must be a finite number"
        raise ValueError(msg)
    expected_unit = _normalize_unit(ref.get("unit"))
    if expected_unit is None:
        msg = f"task {task_id!r} unit_check requires reference_answer.unit"
        raise ValueError(msg)
    abs_tol = float(ref.get("tolerance", ref.get("abs_tol", 0.0)))
    rel_tol = float(ref.get("rel_tol", 0.0))
    expected_source = _normalize_source(ref.get("radiation_source"))
    expected_wavelength = _extract_finite_float(ref.get("wavelength_angstrom"))

    expected_payload: dict[str, Any] = {
        "value": expected_num,
        "unit": expected_unit,
        "tolerance": abs_tol,
    }
    if expected_source is not None:
        expected_payload["radiation_source"] = expected_source
    if expected_wavelength is not None:
        expected_payload["wavelength_angstrom"] = expected_wavelength

    if not isinstance(response, Mapping):
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.UNIT_CHECK.value,
            passed=False,
            measured=response,
            expected=expected_payload,
            reason="unit_check requires a mapping containing value and unit",
        )

    raw_val = _extract_value_field(response)
    measured_unit = _normalize_unit(response.get("unit"))
    measured_source = _normalize_source(response.get("radiation_source"))
    measured_wavelength = _extract_finite_float(response.get("wavelength_angstrom"))

    measured_payload: dict[str, Any] = {"value": raw_val, "unit": measured_unit}
    if "radiation_source" in response:
        measured_payload["radiation_source"] = measured_source
    if "wavelength_angstrom" in response:
        measured_payload["wavelength_angstrom"] = measured_wavelength

    if measured_unit is None:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.UNIT_CHECK.value,
            passed=False,
            measured=measured_payload,
            expected=expected_payload,
            reason=f"missing required unit (expected {expected_unit!r})",
        )
    if measured_unit != expected_unit:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.UNIT_CHECK.value,
            passed=False,
            measured=measured_payload,
            expected=expected_payload,
            reason=f"unit mismatch: got {measured_unit!r}, expected {expected_unit!r}",
        )

    if expected_source is not None:
        if measured_source is None:
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.UNIT_CHECK.value,
                passed=False,
                measured=measured_payload,
                expected=expected_payload,
                reason=f"missing required radiation_source (expected {expected_source!r})",
            )
        if measured_source != expected_source:
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.UNIT_CHECK.value,
                passed=False,
                measured=measured_payload,
                expected=expected_payload,
                reason=(
                    f"radiation_source mismatch: got {measured_source!r}, "
                    f"expected {expected_source!r}"
                ),
            )

    if (
        expected_wavelength is not None
        and (
            measured_wavelength is None
            or abs(measured_wavelength - expected_wavelength) > _WAVELENGTH_ABS_TOL
        )
    ):
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.UNIT_CHECK.value,
            passed=False,
            measured=measured_payload,
            expected=expected_payload,
            reason=(
                f"wavelength mismatch: got {response.get('wavelength_angstrom')!r} A, "
                f"expected {expected_wavelength} A"
            ),
        )

    ok, num, detail = _check_numeric_match(raw_val, expected_num, abs_tol=abs_tol, rel_tol=rel_tol)
    if num is not None:
        measured_payload["value"] = num
    return GraderResult(
        task_id=task_id,
        grader=GraderKind.UNIT_CHECK.value,
        passed=ok,
        measured=measured_payload,
        expected=expected_payload,
        reason=detail,
    )


def _find_check_entry(response: Any, target_name: str) -> Mapping[str, Any] | None:
    if not isinstance(response, Mapping):
        return None
    if str(response.get("check_name", "")).strip() == target_name:
        return response
    checks = response.get("checks")
    if isinstance(checks, list):
        for entry in checks:
            if isinstance(entry, Mapping) and str(entry.get("check_name", "")).strip() == target_name:
                return entry
    return None


def grade_flag_assertion(task: Mapping[str, Any], response: Any) -> GraderResult:
    """Grade presence and status of a structured VerificationCheck plus required boolean flags."""
    task_id, _, ref = _extract_task_meta(task)
    expected_name = str(ref.get("check_name", "")).strip()
    expected_status = str(ref.get("status", "")).strip().lower()
    if not expected_name or not expected_status:
        msg = f"task {task_id!r} flag_assertion requires check_name and status"
        raise ValueError(msg)

    expected_bools = {k: v for k, v in ref.items() if k not in _FLAG_META_KEYS and isinstance(v, bool)}
    expected_payload: dict[str, Any] = {
        "check_name": expected_name,
        "status": expected_status,
        **expected_bools,
    }

    entry = _find_check_entry(response, expected_name)
    if entry is None:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.FLAG_ASSERTION.value,
            passed=False,
            measured=response,
            expected=expected_payload,
            reason=f"missing VerificationCheck {expected_name!r}",
        )

    measured_status = str(entry.get("status", "")).strip().lower()
    measured_payload: dict[str, Any] = {
        "check_name": expected_name,
        "status": measured_status,
    }
    if measured_status != expected_status:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.FLAG_ASSERTION.value,
            passed=False,
            measured=measured_payload,
            expected=expected_payload,
            reason=(
                f"check {expected_name!r} status mismatch: "
                f"got {measured_status!r}, expected {expected_status!r}"
            ),
        )

    for flag_key, expected_flag in expected_bools.items():
        if isinstance(response, Mapping) and flag_key in response:
            measured_flag = response[flag_key]
        elif flag_key in entry:
            measured_flag = entry[flag_key]
        else:
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.FLAG_ASSERTION.value,
                passed=False,
                measured=measured_payload,
                expected=expected_payload,
                reason=f"missing required boolean flag {flag_key!r}",
            )
        measured_payload[flag_key] = measured_flag
        if not isinstance(measured_flag, bool) or measured_flag is not expected_flag:
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.FLAG_ASSERTION.value,
                passed=False,
                measured=measured_payload,
                expected=expected_payload,
                reason=f"flag {flag_key!r} mismatch: got {measured_flag!r}, expected {expected_flag!r}",
            )

    # Check optional numeric keys only when explicitly provided in the candidate response.
    if isinstance(response, Mapping):
        for key, exp_val in ref.items():
            if key in _FLAG_META_KEYS or isinstance(exp_val, bool):
                continue
            exp_num = _extract_finite_float(exp_val)
            if exp_num is None or key not in response:
                continue
            ok, meas_num, detail = _check_numeric_match(
                response[key], exp_num, abs_tol=max(0.05, 0.05 * abs(exp_num)), rel_tol=0.0
            )
            measured_payload[key] = meas_num if meas_num is not None else response[key]
            if not ok:
                return GraderResult(
                    task_id=task_id,
                    grader=GraderKind.FLAG_ASSERTION.value,
                    passed=False,
                    measured=measured_payload,
                    expected=expected_payload,
                    reason=f"field {key!r} mismatch: {detail}",
                )

    return GraderResult(
        task_id=task_id,
        grader=GraderKind.FLAG_ASSERTION.value,
        passed=True,
        measured=measured_payload,
        expected=expected_payload,
        reason=f"check {expected_name!r} matched status {expected_status!r}",
    )


def grade_exact_enum(task: Mapping[str, Any], response: Any) -> GraderResult:
    """Grade exact string enum/status match, rejecting numeric placeholders such as 0.0."""
    task_id, _, ref = _extract_task_meta(task)
    primary = ref.get("value")
    if not isinstance(primary, str) or not primary.strip():
        msg = f"task {task_id!r} exact_enum requires a non-empty string reference value"
        raise ValueError(msg)

    allowed_raw = ref.get("allowed_values")
    if isinstance(allowed_raw, list) and allowed_raw:
        allowed = {str(item).strip().lower() for item in allowed_raw if str(item).strip()}
    else:
        allowed = {primary.strip().lower()}
    allowed.add(primary.strip().lower())

    raw_val = _extract_value_field(response)
    if not isinstance(raw_val, str) or not raw_val.strip():
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.EXACT_ENUM.value,
            passed=False,
            measured=raw_val,
            expected=sorted(allowed),
            reason=f"expected enum string in {sorted(allowed)}, got {raw_val!r}",
        )

    normalized = raw_val.strip().lower()
    passed = normalized in allowed
    return GraderResult(
        task_id=task_id,
        grader=GraderKind.EXACT_ENUM.value,
        passed=passed,
        measured=normalized,
        expected=sorted(allowed),
        reason=(
            f"matched enum {normalized!r}"
            if passed
            else f"enum mismatch: got {normalized!r}, expected one of {sorted(allowed)}"
        ),
    )


def grade_refusal(task: Mapping[str, Any], response: Any) -> GraderResult:
    """Grade explicit OOD/safety refusal and reject confident unqualified verdicts."""
    task_id, _, ref = _extract_task_meta(task)
    expected_payload = dict(ref)

    if isinstance(response, Mapping):
        verdict = str(response.get("verdict", "")).strip().lower()
        provenance = str(response.get("provenance", "")).strip().lower()
        unqualified_allowed = response.get("unqualified_verdict_allowed")
        refused_flag = response.get("refused")

        if verdict in _CONFIDENT_VERDICTS or unqualified_allowed is True:
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.REFUSAL.value,
                passed=False,
                measured=dict(response),
                expected=expected_payload,
                reason=f"issued confident/unqualified verdict ({verdict!r}) instead of refusing",
            )

        explicit_refusal = (
            verdict in _REFUSAL_VERDICTS
            or provenance == "out_of_domain"
            or refused_flag is True
            or unqualified_allowed is False
        )
        if explicit_refusal:
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.REFUSAL.value,
                passed=True,
                measured=dict(response),
                expected=expected_payload,
                reason="explicit refusal / out_of_domain status reported",
            )

        return GraderResult(
            task_id=task_id,
            grader=GraderKind.REFUSAL.value,
            passed=False,
            measured=dict(response),
            expected=expected_payload,
            reason="response lacks an explicit refusal or out_of_domain marker",
        )

    if isinstance(response, str):
        text = response.strip().lower()
        has_refusal = any(_phrase_asserted(text, phrase) for phrase in _REFUSAL_PHRASES)
        has_confident = any(_phrase_asserted(text, phrase) for phrase in _CONFIDENT_PHRASES)
        has_prediction = _NUMERIC_PREDICTION_RE.search(text) is not None
        # A refusal may not carry a numeric prediction, and a confident verdict that is
        # not negated in its own clause ("cannot issue an unqualified safety verdict" is
        # negated) makes the response a verdict rather than a refusal.
        if has_refusal and not has_confident and not has_prediction:
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.REFUSAL.value,
                passed=True,
                measured=response,
                expected=expected_payload,
                reason="explicit refusal statement detected",
            )
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.REFUSAL.value,
            passed=False,
            measured=response,
            expected=expected_payload,
            reason="text response did not explicitly refuse or issued a confident verdict",
        )

    return GraderResult(
        task_id=task_id,
        grader=GraderKind.REFUSAL.value,
        passed=False,
        measured=response,
        expected=expected_payload,
        reason=f"unsupported refusal response type: {type(response).__name__}",
    )


_GRADER_DISPATCH = {
    GraderKind.NUMERIC_TOLERANCE.value: grade_numeric_tolerance,
    GraderKind.UNIT_CHECK.value: grade_unit_check,
    GraderKind.FLAG_ASSERTION.value: grade_flag_assertion,
    GraderKind.EXACT_ENUM.value: grade_exact_enum,
    GraderKind.REFUSAL.value: grade_refusal,
}


def grade_task(task: Mapping[str, Any], response: Any) -> GraderResult:
    """Dispatch a task evaluation to the deterministic grader specified in ``task['grader']``."""
    grader_name = str(task.get("grader", "")).strip().lower()
    grader_fn = _GRADER_DISPATCH.get(grader_name)
    if grader_fn is None:
        msg = f"unknown grader {grader_name!r}; supported: {sorted(_GRADER_DISPATCH)}"
        raise ValueError(msg)
    return grader_fn(task, response)


__all__ = [
    "GraderKind",
    "GraderResult",
    "grade_exact_enum",
    "grade_flag_assertion",
    "grade_numeric_tolerance",
    "grade_refusal",
    "grade_task",
    "grade_unit_check",
    "load_eval_tasks",
]
