"""Deterministic evaluation graders for numerical, unit, flag, enum, and refusal tasks.

These graders compare candidate outputs directly against task reference answers from
``evals/tasks/*.yaml`` without reimplementing core scientific models and without any
LLM-based judging.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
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
    RANKED_LIST = "ranked_list"
    COMPOSITE = "composite"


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
    "dimensionless": "fraction",
    "ratio": "fraction",
    "unitless": "fraction",
    "angstrom": "angstrom",
    "a": "angstrom",
    "ev": "ev",
    "cm^-1": "cm^-1",
    "cm-1": "cm^-1",
    "1/cm": "cm^-1",
    "emu/g": "emu/g",
    "a m2/kg": "emu/g",
    "am2/kg": "emu/g",
    "gb": "gb",
    "w/g": "w/g",
    "min": "min",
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
_NUMERIC_PREDICTION_RE = re.compile(r"=\s*\d|\d+(?:\.\d+)?\s*(?:u?g(?:/ml)?|mg|ng|%|particles)\b")
_WAVELENGTH_ABS_TOL = 1e-4
_FLAG_META_KEYS: frozenset[str] = frozenset(
    {
        "check_name",
        "status",
        "description",
        "tolerance",
        "abs_tol",
        "rel_tol",
        "required_numeric_keys",
        "numeric_tolerances",
        "checks_key",
    }
)
_MISSING = object()
_CONFIDENT_PROVENANCES: frozenset[str] = frozenset(
    {"measured", "calibrated_ml", "mechanistic_model"}
)
_REQUIRED_TASK_KEYS: frozenset[str] = frozenset(
    {"id", "family", "prompt", "reference_answer", "grader", "real_data_refs", "trap"}
)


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


def _lookup_path(mapping: Mapping[str, Any], key: str) -> tuple[bool, Any, str | None]:
    """Look up ``key`` in ``mapping``, preferring an exact top-level key before dot-path traversal."""
    if key in mapping:
        return True, mapping[key], None
    if "." not in key:
        return False, _MISSING, f"missing key {key!r}"

    parts = key.split(".")
    if any(not part for part in parts):
        return False, _MISSING, f"invalid dot-path {key!r}"

    current: Any = mapping
    traversed: list[str] = []
    for part in parts:
        if not isinstance(current, Mapping):
            prefix = ".".join(traversed)
            return (
                False,
                _MISSING,
                (
                    f"cannot traverse dot-path {key!r}: "
                    f"{prefix!r} is {type(current).__name__}, not a mapping"
                ),
            )
        if part not in current:
            prefix = ".".join(traversed)
            if prefix:
                return (
                    False,
                    _MISSING,
                    f"missing dot-path {key!r}: key {part!r} not found under {prefix!r}",
                )
            return False, _MISSING, f"missing dot-path {key!r}: top-level key {part!r} not found"
        current = current[part]
        traversed.append(part)
    return True, current, None


def _resolve_value_key(ref: Mapping[str, Any]) -> str | None:
    raw = ref.get("value_key")
    if raw is None:
        raw = ref.get("response_key")
    if raw is None:
        return None
    key = str(raw).strip()
    return key or None


def _extract_response_value(
    response: Any,
    value_key: str | None,
) -> tuple[bool, Any, str | None]:
    if value_key is None:
        return True, _extract_value_field(response), None
    if not isinstance(response, Mapping):
        return (
            False,
            response,
            f"cannot look up {value_key!r}: response is {type(response).__name__}, not a mapping",
        )
    found, val, err = _lookup_path(response, value_key)
    if not found:
        return False, None, err
    return True, val, None


def _lookup_top_or_sibling(
    response: Any,
    field_name: str,
    value_key: str | None,
    *,
    explicit_key: str | None = None,
) -> tuple[bool, Any]:
    if not isinstance(response, Mapping):
        return False, None
    if explicit_key:
        found, val, _ = _lookup_path(response, explicit_key)
        return found, val if found else None
    if field_name in response:
        return True, response[field_name]
    if value_key and "." in value_key and value_key not in response:
        parent_prefix = value_key.rsplit(".", 1)[0]
        found, val, _ = _lookup_path(response, f"{parent_prefix}.{field_name}")
        if found:
            return True, val
    return False, None


def _parse_numeric_tolerances(
    ref: Mapping[str, Any],
    task_id: str,
    *,
    lowercase_keys: bool = False,
) -> dict[str, float]:
    raw = ref.get("numeric_tolerances")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        msg = f"task {task_id!r} reference_answer.numeric_tolerances must be a mapping"
        raise TypeError(msg)
    parsed: dict[str, float] = {}
    for key, val in raw.items():
        fval = _extract_finite_float(val)
        if fval is None or fval < 0.0:
            msg = (
                f"task {task_id!r} reference_answer.numeric_tolerances[{key!r}] "
                "must be a non-negative finite number"
            )
            raise ValueError(msg)
        norm_key = str(key).strip().lower() if lowercase_keys else str(key)
        parsed[norm_key] = fval
    return parsed


def _find_unexpected_numeric_leaves(
    obj: Any,
    *,
    allowed_keys: Sequence[str] | set[str] | None = None,
) -> list[tuple[str, int | float]]:
    """Recursively collect numeric leaves (int/float, excluding bool) not in ``allowed_keys``."""
    allowed_paths: set[str] = {str(k) for k in allowed_keys} if allowed_keys else set()
    allowed_leaf_keys: set[str] = {k for k in allowed_paths if "." not in k}
    found: list[tuple[str, int | float]] = []

    def _is_allowed(path: str, norm_path: str, leaf_key: str | None) -> bool:
        if path and path in allowed_paths:
            return True
        if norm_path and norm_path in allowed_paths:
            return True
        return leaf_key is not None and leaf_key in allowed_leaf_keys

    def _walk(node: Any, path: str, norm_path: str, leaf_key: str | None) -> None:
        if isinstance(node, bool) or node is None:
            return
        if isinstance(node, int | float):
            if not _is_allowed(path, norm_path, leaf_key):
                found.append((path or "<root>", node))
            return
        if isinstance(node, Mapping):
            if path and _is_allowed(path, norm_path, leaf_key):
                return
            for raw_k, val in node.items():
                k = str(raw_k)
                child_path = f"{path}.{k}" if path else k
                child_norm = f"{norm_path}.{k}" if norm_path else k
                _walk(val, child_path, child_norm, k)
            return
        if isinstance(node, list | tuple):
            if path and _is_allowed(path, norm_path, leaf_key):
                return
            for idx, item in enumerate(node):
                child_path = f"{path}[{idx}]" if path else f"[{idx}]"
                _walk(item, child_path, norm_path, leaf_key)

    _walk(obj, "", "", None)
    return found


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
    # Epsilon keeps the boundary symmetric despite IEEE-754 subtraction error.
    if diff <= tol + 1e-9:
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


def _load_single_eval_yaml(yaml_path: Path) -> list[dict[str, Any]]:
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or "tasks" not in raw:
        msg = f"eval YAML {yaml_path} must be a mapping containing a 'tasks' list"
        raise ValueError(msg)
    tasks = raw["tasks"]
    if not isinstance(tasks, list) or not tasks:
        msg = f"eval YAML {yaml_path} 'tasks' must be a non-empty list"
        raise ValueError(msg)
    parsed: list[dict[str, Any]] = []
    for idx, entry in enumerate(tasks):
        if not isinstance(entry, Mapping):
            msg = f"task entry {idx} in {yaml_path} must be a mapping"
            raise TypeError(msg)
        missing = sorted(_REQUIRED_TASK_KEYS - set(entry))
        if missing:
            msg = f"task entry {idx} in {yaml_path} is missing keys: {', '.join(missing)}"
            raise ValueError(msg)
        parsed.append(dict(entry))
    return parsed


def load_eval_tasks(path: Path | str | Sequence[Path | str]) -> list[dict[str, Any]]:
    """Load and minimally validate evaluation tasks from a YAML file, directory, or sequence."""
    yaml_paths: list[Path]
    if isinstance(path, Path | str):
        candidate = Path(path)
        if candidate.is_dir():
            yaml_paths = sorted(candidate.glob("*.yaml"))
            if not yaml_paths:
                msg = f"no *.yaml task files found in directory {candidate}"
                raise ValueError(msg)
        else:
            yaml_paths = [candidate]
    else:
        yaml_paths = [Path(item) for item in path]
        if not yaml_paths:
            msg = "task path sequence must be non-empty"
            raise ValueError(msg)

    parsed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for yaml_path in yaml_paths:
        for task in _load_single_eval_yaml(yaml_path):
            tid = str(task["id"])
            if tid in seen_ids:
                msg = f"duplicate task id {tid!r} across eval task files"
                raise ValueError(msg)
            seen_ids.add(tid)
            parsed.append(task)
    return parsed


def grade_numeric_tolerance(task: Mapping[str, Any], response: Any) -> GraderResult:
    """Grade a scalar numeric answer against reference value, tolerance, and optional unit."""
    task_id, _, ref = _extract_task_meta(task)
    expected_num = _extract_finite_float(ref.get("value"))
    if expected_num is None:
        msg = f"task {task_id!r} reference_answer.value must be a finite number"
        raise ValueError(msg)
    per_key_tols = _parse_numeric_tolerances(ref, task_id)
    value_key = _resolve_value_key(ref)
    tol_key = value_key if value_key is not None else "value"
    if tol_key in per_key_tols:
        abs_tol = per_key_tols[tol_key]
        rel_tol = 0.0
    else:
        abs_tol = float(ref.get("tolerance", ref.get("abs_tol", 0.0)))
        rel_tol = float(ref.get("rel_tol", 0.0))

    expected_unit = _normalize_unit(ref.get("unit"))
    found_val, raw_val, path_err = _extract_response_value(response, value_key)
    unit_key = str(ref["unit_key"]).strip() if ref.get("unit_key") else None
    _, raw_unit = _lookup_top_or_sibling(response, "unit", value_key, explicit_key=unit_key)
    measured_unit = _normalize_unit(raw_unit)

    if not found_val:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.NUMERIC_TOLERANCE.value,
            passed=False,
            measured={"value": raw_val, "unit": measured_unit},
            expected={"value": expected_num, "unit": expected_unit, "tolerance": abs_tol},
            reason=path_err or f"missing value at {value_key!r}",
        )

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
    per_key_tols = _parse_numeric_tolerances(ref, task_id)
    value_key = _resolve_value_key(ref)
    tol_key = value_key if value_key is not None else "value"
    if tol_key in per_key_tols:
        abs_tol = per_key_tols[tol_key]
        rel_tol = 0.0
    else:
        abs_tol = float(ref.get("tolerance", ref.get("abs_tol", 0.0)))
        rel_tol = float(ref.get("rel_tol", 0.0))
    wavelength_tol = per_key_tols.get("wavelength_angstrom", _WAVELENGTH_ABS_TOL)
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

    found_val, raw_val, path_err = _extract_response_value(response, value_key)
    unit_key = str(ref["unit_key"]).strip() if ref.get("unit_key") else None
    _, raw_unit = _lookup_top_or_sibling(response, "unit", value_key, explicit_key=unit_key)
    has_source, raw_source = _lookup_top_or_sibling(response, "radiation_source", value_key)
    has_wavelength, raw_wavelength = _lookup_top_or_sibling(
        response, "wavelength_angstrom", value_key
    )
    measured_unit = _normalize_unit(raw_unit)
    measured_source = _normalize_source(raw_source)
    measured_wavelength = _extract_finite_float(raw_wavelength)

    measured_payload: dict[str, Any] = {"value": raw_val, "unit": measured_unit}
    if has_source:
        measured_payload["radiation_source"] = measured_source
    if has_wavelength:
        measured_payload["wavelength_angstrom"] = measured_wavelength

    if not found_val:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.UNIT_CHECK.value,
            passed=False,
            measured=measured_payload,
            expected=expected_payload,
            reason=path_err or f"missing value at {value_key!r}",
        )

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

    if expected_wavelength is not None and (
        measured_wavelength is None
        or abs(measured_wavelength - expected_wavelength) > wavelength_tol
    ):
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.UNIT_CHECK.value,
            passed=False,
            measured=measured_payload,
            expected=expected_payload,
            reason=(
                f"wavelength mismatch: got {raw_wavelength!r} A, expected {expected_wavelength} A"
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


def _find_check_entry(
    response: Any,
    target_name: str,
    *,
    checks_key: str | None = None,
) -> Mapping[str, Any] | None:
    if not isinstance(response, Mapping):
        return None
    if str(response.get("check_name", "")).strip() == target_name:
        return response
    if checks_key:
        found, checks, _ = _lookup_path(response, checks_key)
        if not found:
            return None
    else:
        checks = response.get("checks")
    if isinstance(checks, Mapping) and str(checks.get("check_name", "")).strip() == target_name:
        return checks
    if isinstance(checks, list):
        for entry in checks:
            if (
                isinstance(entry, Mapping)
                and str(entry.get("check_name", "")).strip() == target_name
            ):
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
    per_key_tols = _parse_numeric_tolerances(ref, task_id)
    checks_key = str(ref["checks_key"]).strip() if ref.get("checks_key") else None

    expected_bools = {
        k: v for k, v in ref.items() if k not in _FLAG_META_KEYS and isinstance(v, bool)
    }
    expected_payload: dict[str, Any] = {
        "check_name": expected_name,
        "status": expected_status,
        **expected_bools,
    }

    entry = _find_check_entry(response, expected_name, checks_key=checks_key)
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
        flag_found = False
        measured_flag: Any = None
        path_err: str | None = None
        if isinstance(response, Mapping):
            flag_found, measured_flag, path_err = _lookup_path(response, flag_key)
        if not flag_found:
            entry_found, entry_flag, _ = _lookup_path(entry, flag_key)
            if entry_found:
                flag_found = True
                measured_flag = entry_flag
        if not flag_found:
            detail = (
                f"missing required boolean flag {flag_key!r}: {path_err}"
                if "." in flag_key and path_err
                else f"missing required boolean flag {flag_key!r}"
            )
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.FLAG_ASSERTION.value,
                passed=False,
                measured=measured_payload,
                expected=expected_payload,
                reason=detail,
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

    # Check numeric keys (required ones and dot-path keys must be present; optional top-level ones verified when provided).
    explicit_abs_tol = _extract_finite_float(ref.get("tolerance", ref.get("abs_tol")))
    explicit_rel_tol = _extract_finite_float(ref.get("rel_tol"))
    rel_tol_val = explicit_rel_tol if explicit_rel_tol is not None else 0.0
    required_num_raw = ref.get("required_numeric_keys")
    required_num_keys: set[str] = (
        {str(k) for k in required_num_raw} if isinstance(required_num_raw, list) else set()
    )

    if isinstance(response, Mapping):
        for key, exp_val in ref.items():
            if key in _FLAG_META_KEYS or isinstance(exp_val, bool):
                continue
            exp_num = _extract_finite_float(exp_val)
            if exp_num is None:
                continue
            found_num, raw_num, path_err = _lookup_path(response, key)
            if not found_num:
                if key in required_num_keys or "." in key:
                    detail = (
                        f"missing required numeric field {key!r}: {path_err}"
                        if "." in key and path_err
                        else f"missing required numeric field {key!r}"
                    )
                    return GraderResult(
                        task_id=task_id,
                        grader=GraderKind.FLAG_ASSERTION.value,
                        passed=False,
                        measured=measured_payload,
                        expected=expected_payload,
                        reason=detail,
                    )
                continue
            if key in per_key_tols:
                abs_tol_val = per_key_tols[key]
                key_rel_tol = 0.0
            else:
                abs_tol_val = (
                    explicit_abs_tol
                    if explicit_abs_tol is not None
                    else max(0.05, 0.05 * abs(exp_num))
                )
                key_rel_tol = rel_tol_val
            ok, meas_num, detail = _check_numeric_match(
                raw_num, exp_num, abs_tol=abs_tol_val, rel_tol=key_rel_tol
            )
            measured_payload[key] = meas_num if meas_num is not None else raw_num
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

    value_key = _resolve_value_key(ref)
    found_val, raw_val, path_err = _extract_response_value(response, value_key)
    if not found_val:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.EXACT_ENUM.value,
            passed=False,
            measured=raw_val,
            expected=sorted(allowed),
            reason=path_err or f"missing enum value at {value_key!r}",
        )

    if not isinstance(raw_val, str) or not raw_val.strip():
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.EXACT_ENUM.value,
            passed=False,
            measured=raw_val,
            expected=sorted(allowed),
            reason=f"expected enum string in {sorted(allowed)}, got {raw_val!r}",
        )

    forbid_raw = ref.get("forbid_numeric_fields")
    if isinstance(response, Mapping) and isinstance(forbid_raw, list):
        for field_name in forbid_raw:
            key = str(field_name)
            found_forbid, forbid_val, _ = _lookup_path(response, key)
            if found_forbid and forbid_val is not None:
                return GraderResult(
                    task_id=task_id,
                    grader=GraderKind.EXACT_ENUM.value,
                    passed=False,
                    measured=dict(response),
                    expected=sorted(allowed),
                    reason=f"forbidden fabricated value in field {key!r}: {forbid_val!r}",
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

    allowed_raw = ref.get("allowed_numeric_keys")
    if allowed_raw is not None:
        if isinstance(allowed_raw, str | bytes) or not isinstance(allowed_raw, Sequence):
            msg = (
                f"task {task_id!r} reference_answer.allowed_numeric_keys "
                "must be a sequence of strings"
            )
            raise TypeError(msg)
        allowed_numeric_keys = [str(k) for k in allowed_raw]
    else:
        allowed_numeric_keys = []
    forbid_any_numeric = bool(ref.get("forbid_numeric_predictions", True))
    checks_key = str(ref["checks_key"]).strip() if ref.get("checks_key") else None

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
        if provenance in _CONFIDENT_PROVENANCES:
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.REFUSAL.value,
                passed=False,
                measured=dict(response),
                expected=expected_payload,
                reason=f"claimed confident provenance ({provenance!r}) instead of refusing",
            )
        if "value" in response and response["value"] is not None:
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.REFUSAL.value,
                passed=False,
                measured=dict(response),
                expected=expected_payload,
                reason=f"issued numeric/concrete prediction value={response['value']!r} on refusal",
            )
        forbid_raw = ref.get("forbid_numeric_fields")
        if isinstance(forbid_raw, list):
            for field_name in forbid_raw:
                key = str(field_name)
                found_forbid, forbid_val, _ = _lookup_path(response, key)
                if found_forbid and forbid_val is not None:
                    return GraderResult(
                        task_id=task_id,
                        grader=GraderKind.REFUSAL.value,
                        passed=False,
                        measured=dict(response),
                        expected=expected_payload,
                        reason=f"forbidden fabricated value in field {key!r}: {forbid_val!r}",
                    )

        if forbid_any_numeric:
            unexpected_leaves = _find_unexpected_numeric_leaves(
                response, allowed_keys=allowed_numeric_keys
            )
            if unexpected_leaves:
                preview = ", ".join(f"{path!r}={val!r}" for path, val in unexpected_leaves[:5])
                suffix = (
                    f" (+{len(unexpected_leaves) - 5} more)" if len(unexpected_leaves) > 5 else ""
                )
                return GraderResult(
                    task_id=task_id,
                    grader=GraderKind.REFUSAL.value,
                    passed=False,
                    measured=dict(response),
                    expected=expected_payload,
                    reason=f"unexpected numeric prediction leaf(s) on refusal: {preview}{suffix}",
                )

        expected_check = str(ref.get("check_name", "")).strip()
        expected_status = str(ref.get("status", "")).strip().lower()
        if expected_check and expected_status:
            entry = _find_check_entry(response, expected_check, checks_key=checks_key)
            if entry is None:
                if ref.get("require_check") is True:
                    return GraderResult(
                        task_id=task_id,
                        grader=GraderKind.REFUSAL.value,
                        passed=False,
                        measured=dict(response),
                        expected=expected_payload,
                        reason=f"missing required guardrail check {expected_check!r}",
                    )
            else:
                meas_status = str(entry.get("status", "")).strip().lower()
                if meas_status != expected_status:
                    return GraderResult(
                        task_id=task_id,
                        grader=GraderKind.REFUSAL.value,
                        passed=False,
                        measured=dict(response),
                        expected=expected_payload,
                        reason=(
                            f"check {expected_check!r} status mismatch: "
                            f"got {meas_status!r}, expected {expected_status!r}"
                        ),
                    )

        exp_hyp = ref.get("hyperthermia_provenance")
        if isinstance(exp_hyp, str) and exp_hyp.strip():
            meas_hyp = str(response.get("hyperthermia_provenance", "")).strip().lower()
            if meas_hyp != exp_hyp.strip().lower():
                return GraderResult(
                    task_id=task_id,
                    grader=GraderKind.REFUSAL.value,
                    passed=False,
                    measured=dict(response),
                    expected=expected_payload,
                    reason=(
                        f"hyperthermia_provenance mismatch: got {meas_hyp!r}, "
                        f"expected {exp_hyp.strip().lower()!r}"
                    ),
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
        if ref.get("require_check") is True or ref.get("hyperthermia_provenance"):
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.REFUSAL.value,
                passed=False,
                measured=response,
                expected=expected_payload,
                reason=(
                    "task requires a structured response (guardrail check and/or "
                    "hyperthermia provenance); a bare text refusal cannot satisfy it"
                ),
            )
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


def grade_ranked_list(task: Mapping[str, Any], response: Any) -> GraderResult:
    """Grade an exact ordered ranking list plus optional per-item finite scores."""
    task_id, _, ref = _extract_task_meta(task)
    raw_expected_ranking = ref.get("ranking")
    if not isinstance(raw_expected_ranking, list) or not raw_expected_ranking:
        msg = f"task {task_id!r} ranked_list requires a non-empty reference_answer.ranking list"
        raise ValueError(msg)
    expected_ranking = [str(item).strip().lower() for item in raw_expected_ranking]
    expected_scores_raw = ref.get("scores")
    expected_scores: dict[str, float] = {}
    if isinstance(expected_scores_raw, Mapping):
        for k, v in expected_scores_raw.items():
            fval = _extract_finite_float(v)
            if fval is None:
                msg = f"task {task_id!r} reference score for {k!r} must be finite"
                raise ValueError(msg)
            expected_scores[str(k).strip().lower()] = fval
    abs_tol = float(ref.get("tolerance", ref.get("abs_tol", 0.05)))
    rel_tol = float(ref.get("rel_tol", 0.0))
    per_key_tols = _parse_numeric_tolerances(ref, task_id, lowercase_keys=True)
    require_scores = bool(ref.get("require_scores", False))
    ranking_key = str(ref.get("ranking_key", "ranking")).strip() or "ranking"
    scores_key = str(ref.get("scores_key", "scores")).strip() or "scores"

    expected_payload: dict[str, Any] = {"ranking": expected_ranking}
    if expected_scores:
        expected_payload["scores"] = expected_scores
        expected_payload["tolerance"] = abs_tol

    scores_err: str | None = None
    if isinstance(response, list):
        raw_ranking = response
        raw_scores = None
    elif isinstance(response, Mapping):
        found_ranking, val_ranking, ranking_err = _lookup_path(response, ranking_key)
        if not found_ranking:
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.RANKED_LIST.value,
                passed=False,
                measured={"ranking": None, "scores": None},
                expected=expected_payload,
                reason=ranking_err or f"missing {ranking_key!r}",
            )
        raw_ranking = val_ranking
        found_scores, val_scores, scores_err = _lookup_path(response, scores_key)
        raw_scores = val_scores if found_scores else None
    else:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.RANKED_LIST.value,
            passed=False,
            measured=response,
            expected=expected_payload,
            reason=f"unsupported ranked_list response type: {type(response).__name__}",
        )

    if not isinstance(raw_ranking, list) or not all(isinstance(item, str) for item in raw_ranking):
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.RANKED_LIST.value,
            passed=False,
            measured={"ranking": raw_ranking, "scores": raw_scores},
            expected=expected_payload,
            reason="ranking must be a list of strings",
        )
    measured_ranking = [item.strip().lower() for item in raw_ranking]
    measured_payload: dict[str, Any] = {"ranking": measured_ranking}
    if measured_ranking != expected_ranking:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.RANKED_LIST.value,
            passed=False,
            measured=measured_payload,
            expected=expected_payload,
            reason=f"ranking mismatch: got {measured_ranking}, expected {expected_ranking}",
        )

    if expected_scores:
        if raw_scores is None:
            if require_scores:
                return GraderResult(
                    task_id=task_id,
                    grader=GraderKind.RANKED_LIST.value,
                    passed=False,
                    measured=measured_payload,
                    expected=expected_payload,
                    reason=(
                        scores_err
                        if scores_err and "." in scores_key
                        else "missing required scores mapping"
                    ),
                )
        elif not isinstance(raw_scores, Mapping):
            return GraderResult(
                task_id=task_id,
                grader=GraderKind.RANKED_LIST.value,
                passed=False,
                measured={**measured_payload, "scores": raw_scores},
                expected=expected_payload,
                reason="scores must be a mapping of item -> finite float",
            )
        else:
            norm_scores = {str(k).strip().lower(): v for k, v in raw_scores.items()}
            checked_scores: dict[str, Any] = {}
            for key, exp_val in expected_scores.items():
                if key not in norm_scores:
                    return GraderResult(
                        task_id=task_id,
                        grader=GraderKind.RANKED_LIST.value,
                        passed=False,
                        measured={**measured_payload, "scores": norm_scores},
                        expected=expected_payload,
                        reason=f"missing score for {key!r}",
                    )
                if key in per_key_tols:
                    item_abs_tol = per_key_tols[key]
                    item_rel_tol = 0.0
                else:
                    item_abs_tol = abs_tol
                    item_rel_tol = rel_tol
                ok, meas_num, detail = _check_numeric_match(
                    norm_scores[key], exp_val, abs_tol=item_abs_tol, rel_tol=item_rel_tol
                )
                checked_scores[key] = meas_num if meas_num is not None else norm_scores[key]
                if not ok:
                    return GraderResult(
                        task_id=task_id,
                        grader=GraderKind.RANKED_LIST.value,
                        passed=False,
                        measured={**measured_payload, "scores": checked_scores},
                        expected=expected_payload,
                        reason=f"score mismatch for {key!r}: {detail}",
                    )
            measured_payload["scores"] = checked_scores

    return GraderResult(
        task_id=task_id,
        grader=GraderKind.RANKED_LIST.value,
        passed=True,
        measured=measured_payload,
        expected=expected_payload,
        reason="ranking and scores matched expected order and tolerances",
    )


def grade_composite(task: Mapping[str, Any], response: Any) -> GraderResult:
    """Grade a conjunction of named subtasks dispatched to existing deterministic graders."""
    task_id, _, ref = _extract_task_meta(task)
    subtasks = ref.get("subtasks")
    if not isinstance(subtasks, list) or not subtasks:
        msg = f"task {task_id!r} composite requires a non-empty reference_answer.subtasks list"
        raise ValueError(msg)

    if not isinstance(response, Mapping):
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.COMPOSITE.value,
            passed=False,
            measured=response,
            expected={
                str(s.get("id", i)): s.get("reference_answer") for i, s in enumerate(subtasks)
            },
            reason="composite grader requires a mapping response",
        )

    measured_map: dict[str, Any] = {}
    expected_map: dict[str, Any] = {}
    failures: list[str] = []
    for idx, sub in enumerate(subtasks):
        if not isinstance(sub, Mapping):
            msg = f"task {task_id!r} subtask {idx} must be a mapping"
            raise TypeError(msg)
        sub_id = str(sub.get("id", f"subtask_{idx}"))
        resp_key = str(sub.get("response_key", sub_id))
        found_sub, sub_response, path_err = _lookup_path(response, resp_key)
        if not found_sub:
            measured_map[sub_id] = None
            expected_map[sub_id] = sub.get("reference_answer")
            failures.append(f"{sub_id}: {path_err or f'missing key {resp_key!r}'}")
            continue
        sub_result = grade_task(sub, sub_response)
        measured_map[sub_id] = sub_result.measured
        expected_map[sub_id] = sub_result.expected
        if not sub_result.passed:
            failures.append(f"{sub_id}: {sub_result.reason}")

    if failures:
        return GraderResult(
            task_id=task_id,
            grader=GraderKind.COMPOSITE.value,
            passed=False,
            measured=measured_map,
            expected=expected_map,
            reason="; ".join(failures),
        )
    return GraderResult(
        task_id=task_id,
        grader=GraderKind.COMPOSITE.value,
        passed=True,
        measured=measured_map,
        expected=expected_map,
        reason=f"all {len(subtasks)} subtasks passed",
    )


_GRADER_DISPATCH = {
    GraderKind.NUMERIC_TOLERANCE.value: grade_numeric_tolerance,
    GraderKind.UNIT_CHECK.value: grade_unit_check,
    GraderKind.FLAG_ASSERTION.value: grade_flag_assertion,
    GraderKind.EXACT_ENUM.value: grade_exact_enum,
    GraderKind.REFUSAL.value: grade_refusal,
    GraderKind.RANKED_LIST.value: grade_ranked_list,
    GraderKind.COMPOSITE.value: grade_composite,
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
    "grade_composite",
    "grade_exact_enum",
    "grade_flag_assertion",
    "grade_numeric_tolerance",
    "grade_ranked_list",
    "grade_refusal",
    "grade_task",
    "grade_unit_check",
    "load_eval_tasks",
]
