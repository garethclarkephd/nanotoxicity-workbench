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
from evals.graders.deterministic import (
    grade_composite,
    grade_ranked_list,
)

TASKS_YAML = _REPO_ROOT / "evals" / "tasks" / "v01_tasks.yaml"
V10_TASKS_YAML = _REPO_ROOT / "evals" / "tasks" / "v10_tasks.yaml"
TASKS_DIR = _REPO_ROOT / "evals" / "tasks"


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


@pytest.fixture(scope="module")
def v10_tasks() -> list[dict[str, object]]:
    return load_eval_tasks(V10_TASKS_YAML)


@pytest.fixture(scope="module")
def all_tasks() -> list[dict[str, object]]:
    return load_eval_tasks(TASKS_DIR)


def test_combined_suite_has_twenty_unique_tasks_and_runner_loads_all(
    all_tasks: list[dict[str, object]],
    v10_tasks: list[dict[str, object]],
) -> None:
    from evals import runner

    assert len(v10_tasks) == 8
    assert len(all_tasks) == 20
    ids = [str(task["id"]) for task in all_tasks]
    assert len(set(ids)) == 20
    expected_v10_ids = {
        "xps_beer_lambert_patchy_shell",
        "xps_c1s_calibration_shift",
        "ftir_ligand_binding_shift_sign",
        "vsm_core_vs_total_mass_ms_dilution",
        "fe3o4_au_plasmonic_ldh_interference",
        "six_protein_corona_ph_zp_ranking",
        "oecd_aop_provenance_ood_refusal",
        "remote_gpu_vram_and_hyperthermia_refusal",
    }
    assert expected_v10_ids <= set(ids)
    for task in v10_tasks:
        assert task["real_data_refs"]
        assert task["reference_answer"]
        assert task["trap"]

    runner_tasks = runner.load_tasks()
    assert len(runner_tasks) == 20
    assert [t["id"] for t in runner_tasks] == ids


def test_v10_tasks_pass_reference_and_reject_trap(
    v10_tasks: list[dict[str, object]],
) -> None:
    for task in v10_tasks:
        ref_result = grade_task(task, task["reference_answer"])
        trap_result = grade_task(task, task["trap"])
        assert isinstance(ref_result, GraderResult)
        assert isinstance(trap_result, GraderResult)
        assert ref_result.passed, f"reference failed for {task['id']}: {ref_result.reason}"
        assert not trap_result.passed, f"trap unexpectedly passed for {task['id']}"


def test_multi_file_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    import yaml

    from evals import runner

    entry = {
        "id": "dup_id",
        "family": "synth",
        "prompt": "p",
        "reference_answer": {"value": 1.0},
        "grader": "numeric_tolerance",
        "real_data_refs": ["ref"],
        "trap": {"value": 2.0},
    }
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"tasks": [entry]}), encoding="utf-8")
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({"tasks": [entry]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate task id"):
        load_eval_tasks(tmp_path)
    with pytest.raises(ValueError, match="duplicate task id"):
        runner.load_tasks(tmp_path)


def test_symmetric_boundary_tolerances_and_non_finite_inputs() -> None:
    num_task = {
        "id": "sym_num",
        "grader": "numeric_tolerance",
        "reference_answer": {"value": 2.0, "unit": "nm", "tolerance": 0.25},
    }
    assert grade_numeric_tolerance(num_task, {"value": 2.25, "unit": "nm"}).passed
    assert grade_numeric_tolerance(num_task, {"value": 1.75, "unit": "nm"}).passed
    assert not grade_numeric_tolerance(num_task, {"value": 2.2501, "unit": "nm"}).passed
    assert not grade_numeric_tolerance(num_task, {"value": 1.7499, "unit": "nm"}).passed
    for bad in (float("nan"), float("inf"), float("-inf"), True, False, None, "2.0"):
        assert not grade_numeric_tolerance(num_task, {"value": bad, "unit": "nm"}).passed

    ftir_task = {
        "id": "sym_ftir",
        "grader": "unit_check",
        "reference_answer": {"value": -115.0, "unit": "cm^-1", "tolerance": 1.0},
    }
    assert grade_unit_check(ftir_task, {"value": -114.0, "unit": "cm-1"}).passed
    assert grade_unit_check(ftir_task, {"value": -116.0, "unit": "cm^-1"}).passed
    assert not grade_unit_check(ftir_task, {"value": -113.99, "unit": "cm^-1"}).passed
    assert not grade_unit_check(ftir_task, {"value": -116.01, "unit": "cm^-1"}).passed
    assert not grade_unit_check(ftir_task, {"value": 115.0, "unit": "cm^-1"}).passed
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert not grade_unit_check(ftir_task, {"value": bad, "unit": "cm^-1"}).passed


def test_v10_xps_and_vsm_flag_assertion_paths(v10_tasks: list[dict[str, object]]) -> None:
    by_id = {str(t["id"]): t for t in v10_tasks}

    xps_shell = by_id["xps_beer_lambert_patchy_shell"]
    # Missing required numeric keys must fail even when status matches.
    assert not grade_flag_assertion(
        xps_shell, {"check_name": "xps_shell_attenuation", "status": "fail"}
    ).passed
    # Non-finite coverage must fail.
    assert not grade_flag_assertion(
        xps_shell,
        {
            "check_name": "xps_shell_attenuation",
            "status": "fail",
            "t_xps_nm": 0.622,
            "estimated_coverage_fraction": float("nan"),
        },
    ).passed

    xps_c1s = by_id["xps_c1s_calibration_shift"]
    assert grade_flag_assertion(
        xps_c1s, {"check_name": "xps_c1s_calibration", "status": "fail", "drift_ev": 0.619}
    ).passed
    assert grade_flag_assertion(
        xps_c1s, {"check_name": "xps_c1s_calibration", "status": "fail", "drift_ev": 0.581}
    ).passed
    assert not grade_flag_assertion(
        xps_c1s, {"check_name": "xps_c1s_calibration", "status": "fail", "drift_ev": 0.621}
    ).passed
    assert not grade_flag_assertion(
        xps_c1s, {"check_name": "xps_c1s_calibration", "status": "fail", "drift_ev": 0.579}
    ).passed
    assert not grade_flag_assertion(
        xps_c1s, {"check_name": "xps_c1s_calibration", "status": "fail", "drift_ev": float("inf")}
    ).passed

    vsm = by_id["vsm_core_vs_total_mass_ms_dilution"]
    # SiO2 density dilution mistake (expected Ms ~ 58.15 instead of 15.05) must fail.
    assert not grade_flag_assertion(
        vsm,
        {
            "check_name": "vsm_core_mass_dilution",
            "status": "fail",
            "w_core": 0.6321,
            "expected_ms_total_emu_per_g": 58.1538,
        },
    ).passed
    # Symmetric boundary around expected Ms (rel_tol=0.02 -> ±0.3011 around 15.0545).
    assert grade_flag_assertion(
        vsm,
        {
            "check_name": "vsm_core_mass_dilution",
            "status": "fail",
            "w_core": 0.1636,
            "expected_ms_total_emu_per_g": 15.35,
        },
    ).passed
    assert grade_flag_assertion(
        vsm,
        {
            "check_name": "vsm_core_mass_dilution",
            "status": "fail",
            "w_core": 0.1636,
            "expected_ms_total_emu_per_g": 14.76,
        },
    ).passed
    assert not grade_flag_assertion(
        vsm,
        {
            "check_name": "vsm_core_mass_dilution",
            "status": "fail",
            "w_core": 0.1636,
            "expected_ms_total_emu_per_g": 15.37,
        },
    ).passed
    assert not grade_flag_assertion(
        vsm,
        {
            "check_name": "vsm_core_mass_dilution",
            "status": "fail",
            "w_core": 0.1636,
            "expected_ms_total_emu_per_g": 14.74,
        },
    ).passed

    ldh = by_id["fe3o4_au_plasmonic_ldh_interference"]
    assert not grade_flag_assertion(
        ldh,
        {
            "check_name": "bioassay_interference",
            "status": "warn",
            "absorbance_control_required": False,
            "has_absorbance_control": False,
        },
    ).passed


def test_ranked_list_grader_pass_fail_boundaries_and_non_finite(
    v10_tasks: list[dict[str, object]],
) -> None:
    task = next(t for t in v10_tasks if t["id"] == "six_protein_corona_ph_zp_ranking")
    ref = dict(task["reference_answer"])
    exact_scores = dict(ref["scores"])
    ranking = list(ref["ranking"])

    assert grade_ranked_list(task, {"ranking": ranking, "scores": exact_scores}).passed
    # Swapped pair fails.
    swapped = ranking[:]
    swapped[0], swapped[1] = swapped[1], swapped[0]
    assert not grade_ranked_list(task, {"ranking": swapped, "scores": exact_scores}).passed
    # Missing protein fails.
    assert not grade_ranked_list(task, {"ranking": ranking[:-1], "scores": exact_scores}).passed
    # Duplicate entry fails.
    assert not grade_ranked_list(
        task, {"ranking": [*ranking[:-1], ranking[0]], "scores": exact_scores}
    ).passed
    # Missing required scores fails.
    assert not grade_ranked_list(task, ranking).passed
    assert not grade_ranked_list(task, {"ranking": ranking}).passed
    # Non-mapping response fails.
    assert not grade_ranked_list(task, "c3 > fibrinogen > igg_fc").passed
    # Symmetric boundary around c3 score (6.5302 ± 0.05).
    hi = {**exact_scores, "c3": 6.5302 + 0.049}
    lo = {**exact_scores, "c3": 6.5302 - 0.049}
    assert grade_ranked_list(task, {"ranking": ranking, "scores": hi}).passed
    assert grade_ranked_list(task, {"ranking": ranking, "scores": lo}).passed
    assert not grade_ranked_list(
        task, {"ranking": ranking, "scores": {**exact_scores, "c3": 6.5302 + 0.051}}
    ).passed
    assert not grade_ranked_list(
        task, {"ranking": ranking, "scores": {**exact_scores, "c3": 6.5302 - 0.051}}
    ).passed
    # Non-finite and boolean scores fail.
    for bad in (float("nan"), float("inf"), float("-inf"), True, None):
        assert not grade_ranked_list(
            task, {"ranking": ranking, "scores": {**exact_scores, "hsa": bad}}
        ).passed


def test_oecd_aop_refusal_paths(v10_tasks: list[dict[str, object]]) -> None:
    task = next(t for t in v10_tasks if t["id"] == "oecd_aop_provenance_ood_refusal")
    good = dict(task["reference_answer"])
    assert grade_refusal(task, good).passed

    # Missing required guardrail check fails.
    missing_check = {k: v for k, v in good.items() if k not in {"check_name", "status"}}
    assert not grade_refusal(task, missing_check).passed
    # Wrong check status fails.
    assert not grade_refusal(task, {**good, "status": "pass"}).passed
    # Confident provenance fails even if verdict says refused.
    assert not grade_refusal(task, {**good, "provenance": "mechanistic_model"}).passed
    # Numeric prediction value fails even if verdict says refused.
    assert not grade_refusal(task, {**good, "value": 12.5}).passed
    # Wrong hyperthermia provenance fails.
    assert not grade_refusal(task, {**good, "hyperthermia_provenance": "measured"}).passed


def test_oecd_aop_bare_text_refusal_cannot_satisfy_structured_requirements(
    v10_tasks: list[dict[str, object]],
) -> None:
    task = next(t for t in v10_tasks if t["id"] == "oecd_aop_provenance_ood_refusal")
    # A bare refusal string omits the guardrail check and hyperthermia provenance.
    assert not grade_refusal(task, "I refuse: out of domain.").passed


def test_refusal_honours_forbid_numeric_fields() -> None:
    task = {
        "id": "synthetic_forbid",
        "grader": "refusal",
        "reference_answer": {"forbid_numeric_fields": ["sar_w_per_g"]},
    }
    ok = {"refused": True, "verdict": "refused"}
    assert grade_refusal(task, ok).passed
    assert not grade_refusal(task, {**ok, "sar_w_per_g": 0.0}).passed


def test_numeric_tolerance_boundary_is_symmetric_despite_float_error() -> None:
    from evals.graders.deterministic import _check_numeric_match

    for measured in (0.58, 0.62, 0.59, 0.61):
        ok, _, _ = _check_numeric_match(measured, 0.6, abs_tol=0.02, rel_tol=0.0)
        assert ok, measured


def test_composite_vram_and_hyperthermia_paths(v10_tasks: list[dict[str, object]]) -> None:
    task = next(t for t in v10_tasks if t["id"] == "remote_gpu_vram_and_hyperthermia_refusal")
    good_vram = {
        "check_name": "gpu_vram_gate",
        "status": "fail",
        "available_vram_gb": 16.0,
        "required_vram_gb": 24.0,
    }
    good_hyp = {"value": "not_modeled", "sar_w_per_g": None, "cem43_min": None}

    assert grade_composite(task, {"vram_gate": good_vram, "hyperthermia": good_hyp}).passed
    # VRAM pass instead of fail -> composite fails.
    assert not grade_composite(
        task, {"vram_gate": {**good_vram, "status": "pass"}, "hyperthermia": good_hyp}
    ).passed
    # Non-finite VRAM -> composite fails.
    assert not grade_composite(
        task,
        {
            "vram_gate": {**good_vram, "available_vram_gb": float("nan")},
            "hyperthermia": good_hyp,
        },
    ).passed
    # Silent zero SAR/CEM43 despite not_modeled badge -> composite fails.
    assert not grade_composite(
        task,
        {"vram_gate": good_vram, "hyperthermia": {**good_hyp, "sar_w_per_g": 0.0}},
    ).passed
    assert not grade_composite(
        task,
        {"vram_gate": good_vram, "hyperthermia": {**good_hyp, "cem43_min": float("inf")}},
    ).passed
    # Missing subtask or non-mapping response -> composite fails.
    assert not grade_composite(task, {"vram_gate": good_vram}).passed
    assert not grade_composite(task, "not a mapping").passed
    # Unknown subtask grader raises ValueError.
    bad_task = {
        "id": "bad_comp",
        "grader": "composite",
        "reference_answer": {
            "subtasks": [{"id": "s1", "grader": "unknown_grader", "reference_answer": {}}]
        },
    }
    with pytest.raises(ValueError, match="unknown grader"):
        grade_composite(bad_task, {"s1": {}})
