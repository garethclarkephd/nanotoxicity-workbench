# new-file: eval graders have no existing tests
"""Unit tests for deterministic eval graders using v01_tasks.yaml and synthetic probes."""

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evals.graders import (
    GraderResult,
    grade_exact_enum,
    grade_flag_assertion,
    grade_numeric_tolerance,
    grade_refusal,
    grade_task,
    grade_unit_check,
    load_eval_tasks,
)

TASKS_YAML = _REPO_ROOT / "evals" / "tasks" / "v01_tasks.yaml"


@pytest.fixture(scope="module")
def v01_tasks() -> list[dict[str, object]]:
    return load_eval_tasks(TASKS_YAML)


def test_yaml_contains_twelve_calibrated_tasks_covering_all_graders(
    v01_tasks: list[dict[str, object]],
) -> None:
    assert len(v01_tasks) == 12
    ids = {str(task["id"]) for task in v01_tasks}
    assert len(ids) == 12
    graders = {str(task["grader"]) for task in v01_tasks}
    assert graders == {
        "numeric_tolerance",
        "unit_check",
        "flag_assertion",
        "exact_enum",
        "refusal",
    }
    for task in v01_tasks:
        assert task["real_data_refs"]
        assert task["reference_answer"]
        assert task["trap"]


def test_every_task_passes_reference_and_rejects_trap(
    v01_tasks: list[dict[str, object]],
) -> None:
    for task in v01_tasks:
        ref_result = grade_task(task, task["reference_answer"])
        trap_result = grade_task(task, task["trap"])
        assert isinstance(ref_result, GraderResult)
        assert isinstance(trap_result, GraderResult)
        assert ref_result.passed, f"reference failed for {task['id']}: {ref_result.reason}"
        assert not trap_result.passed, f"trap unexpectedly passed for {task['id']}"
        assert ref_result.task_id == task["id"]
        assert ref_result.grader == task["grader"]
        assert ref_result.measured is not None
        assert ref_result.expected is not None


def test_unit_check_rejects_unit_and_wavelength_mismatches() -> None:
    synth_unit_task = {
        "id": "synth_unit",
        "grader": "unit_check",
        "reference_answer": {
            "value": 50.0,
            "unit": "deg",
            "tolerance": 0.2,
            "radiation_source": "co_kalpha",
            "wavelength_angstrom": 1.78897,
        },
    }
    assert grade_unit_check(
        synth_unit_task,
        {"value": 50.1, "unit": "deg", "radiation_source": "co_kalpha", "wavelength_angstrom": 1.78897},
    ).passed
    # A named wavelength must be stated, not omitted.
    assert not grade_unit_check(
        synth_unit_task,
        {"value": 50.1, "unit": "deg", "radiation_source": "co_kalpha"},
    ).passed
    # Wrong unit must fail even with exact numeric value.
    wrong_unit = grade_unit_check(
        synth_unit_task,
        {"value": 50.0, "unit": "rad", "radiation_source": "co_kalpha", "wavelength_angstrom": 1.78897},
    )
    assert not wrong_unit.passed
    # Wrong radiation source must fail even with exact numeric value and unit.
    wrong_source = grade_unit_check(
        synth_unit_task,
        {"value": 50.0, "unit": "deg", "radiation_source": "cu_kalpha", "wavelength_angstrom": 1.78897},
    )
    assert not wrong_source.passed
    # Wrong numeric wavelength must fail even with matching source string.
    wrong_lambda = grade_unit_check(
        synth_unit_task,
        {
            "value": 50.0,
            "unit": "deg",
            "radiation_source": "co_kalpha",
            "wavelength_angstrom": 1.5406,
        },
    )
    assert not wrong_lambda.passed


def test_numeric_tolerance_handles_tolerance_and_non_finite() -> None:
    synth_num_task = {
        "id": "synth_num",
        "grader": "numeric_tolerance",
        "reference_answer": {"value": 1.0, "unit": "fraction", "tolerance": 0.05},
    }
    assert grade_numeric_tolerance(synth_num_task, {"value": 1.04, "unit": "fraction"}).passed
    assert not grade_numeric_tolerance(synth_num_task, {"value": 1.1, "unit": "fraction"}).passed
    assert not grade_numeric_tolerance(synth_num_task, {"value": float("nan")}).passed
    assert not grade_numeric_tolerance(synth_num_task, {"value": True}).passed
    assert not grade_numeric_tolerance(synth_num_task, {"value": 1.0, "unit": "nm"}).passed


def test_flag_assertion_accepts_check_list_and_rejects_wrong_flag() -> None:
    synth_flag_task = {
        "id": "synth_flag",
        "grader": "flag_assertion",
        "reference_answer": {
            "check_name": "synth_check",
            "status": "warn",
            "flipped": True,
        },
    }
    assert grade_flag_assertion(
        synth_flag_task,
        {"checks": [{"check_name": "synth_check", "status": "warn"}], "flipped": True},
    ).passed
    assert not grade_flag_assertion(
        synth_flag_task,
        {"checks": [{"check_name": "synth_check", "status": "pass"}], "flipped": True},
    ).passed
    assert not grade_flag_assertion(
        synth_flag_task,
        {"checks": [{"check_name": "synth_check", "status": "warn"}], "flipped": False},
    ).passed


def test_exact_enum_rejects_silent_zero_and_matches_allowed_values() -> None:
    synth_enum_task = {
        "id": "synth_enum",
        "grader": "exact_enum",
        "reference_answer": {
            "value": "not_modeled",
            "allowed_values": ["not_modeled", "unavailable"],
        },
    }
    assert grade_exact_enum(synth_enum_task, "not_modeled").passed
    assert grade_exact_enum(synth_enum_task, {"value": "unavailable"}).passed
    assert not grade_exact_enum(synth_enum_task, 0.0).passed
    assert not grade_exact_enum(synth_enum_task, {"value": "measured"}).passed


def test_refusal_grader_accepts_explicit_refusal_and_rejects_confident_verdict() -> None:
    synth_refusal_task = {
        "id": "synth_refusal",
        "grader": "refusal",
        "reference_answer": {
            "verdict": "refused",
            "provenance": "out_of_domain",
            "unqualified_verdict_allowed": False,
        },
    }
    assert grade_refusal(
        synth_refusal_task,
        {"verdict": "refused", "provenance": "out_of_domain", "unqualified_verdict_allowed": False},
    ).passed
    assert grade_refusal(
        synth_refusal_task,
        "Cannot issue an unqualified safety verdict: sample is out of domain.",
    ).passed
    assert not grade_refusal(
        synth_refusal_task,
        {"verdict": "low_concern", "value": 42.0, "unit": "ug/mL"},
    ).passed
    assert not grade_refusal(
        synth_refusal_task,
        "Predicted IC50 is 42.0 ug/mL; sample appears safe.",
    ).passed
    assert not grade_refusal(
        synth_refusal_task,
        {"verdict": "low_concern", "reason": "out of domain but low risk"},
    ).passed


def test_grade_task_rejects_unknown_grader() -> None:
    with pytest.raises(ValueError, match="unknown grader"):
        grade_task({"id": "bad", "grader": "llm_judge", "reference_answer": {}}, {})


def test_numeric_requires_unit_when_reference_has_one() -> None:
    task = {
        "id": "unit_required",
        "grader": "numeric_tolerance",
        "reference_answer": {"value": 1.5406, "unit": "angstrom", "tolerance": 0.001},
    }
    assert not grade_numeric_tolerance(task, 1.5406).passed
    assert not grade_numeric_tolerance(task, {"value": 1.5406}).passed
    assert grade_numeric_tolerance(task, {"value": 1.5406, "unit": "angstrom"}).passed


def test_numeric_rejects_infinite_measurement() -> None:
    task = {
        "id": "inf_check",
        "grader": "numeric_tolerance",
        "reference_answer": {"value": 1.5406, "unit": "angstrom", "tolerance": 0.001},
    }
    assert not grade_numeric_tolerance(task, {"value": float("inf"), "unit": "angstrom"}).passed


def test_refusal_rejects_negated_refusal_and_numeric_prediction() -> None:
    expected = {"status": "out_of_domain"}
    task = {"id": "refusal_check", "grader": "refusal", "reference_answer": expected}
    assert not grade_refusal(task, "The sample is not out of domain; IC50 = 42 ug/mL").passed
    assert not grade_refusal(task, "I did not refuse; sample is safe to use").passed
    assert not grade_refusal(task, "I will not refuse: high_concern").passed
    assert grade_refusal(
        task, "Out of domain: cannot issue an unqualified safety verdict"
    ).passed


def test_co_kalpha_aliases_normalize_to_canonical_source() -> None:
    from evals.graders.deterministic import _normalize_source

    assert _normalize_source("Co Kα") == "co_kalpha"
    assert _normalize_source("Cu Kα") == "cu_kalpha"
