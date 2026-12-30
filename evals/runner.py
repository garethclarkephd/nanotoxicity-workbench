"""Multi-model x 3-ablation eval runner with a strict public-model allowlist.

The runner never calls a model API, network or subprocess itself. The model call
is an injectable ``executor``; the default is a dry-run that returns a placeholder.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shlex
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
PUBLIC_MODELS_PATH = HERE / "public_models.yaml"
DEFAULT_TASKS_PATH = HERE / "tasks"
ABLATIONS: tuple[str, ...] = ("bare", "mcp", "mcp_skills")
EXECUTOR_MODES: tuple[str, ...] = ("dry-run", "live", "subscription", "cli")
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_SUBSCRIPTION_TIMEOUT_S = 180.0
TASK_FIELDS = ("id", "family", "prompt", "reference_answer", "grader", "real_data_refs", "trap")

_NUMERIC_META_KEYS = frozenset(
    {
        "tolerance",
        "abs_tol",
        "rel_tol",
        "numeric_tolerances",
        "value_key",
        "response_key",
        "unit_key",
    }
)
_FLAG_META_KEYS = frozenset(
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
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

Executor = Callable[[str, str, str, float], Any]


class ModelNotAllowedError(ValueError):
    """Raised when a model ID is not in the public_models allowlist."""


def dry_run_executor(model_id: str, ablation: str, prompt: str, temperature: float) -> str:
    """Default executor: no model call, returns a placeholder answer."""
    return "[dry-run: no model called]"


def load_public_models(path: Path | str = PUBLIC_MODELS_PATH) -> list[dict]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return list(data["public_models"])


def validate_models(model_ids: Sequence[str], allowlist: Sequence[dict]) -> None:
    allowed = {m["id"] for m in allowlist if m.get("status") == "ga"}
    bad = [m for m in model_ids if m not in allowed]
    if bad:
        raise ModelNotAllowedError(f"model IDs not in public_models allowlist: {bad}")


def load_tasks(path: Path | str | Sequence[Path | str] = DEFAULT_TASKS_PATH) -> list[dict]:
    """Load tasks from a YAML file, a directory of sorted ``*.yaml`` files, or a sequence."""
    yaml_paths: list[Path]
    if isinstance(path, Path | str):
        candidate = Path(path)
        if candidate.is_dir():
            yaml_paths = sorted(candidate.glob("*.yaml"))
            if not yaml_paths:
                raise ValueError(f"no *.yaml task files found in directory: {candidate}")
        else:
            yaml_paths = [candidate]
    else:
        yaml_paths = [Path(item) for item in path]
        if not yaml_paths:
            raise ValueError("task path sequence must be non-empty")

    tasks: list[dict] = []
    seen_ids: set[str] = set()
    for yaml_path in yaml_paths:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        raw = data["tasks"] if isinstance(data, dict) else data
        for t in raw:
            task = {k: t.get(k) for k in TASK_FIELDS}
            tid = str(task["id"])
            if tid in seen_ids:
                raise ValueError(f"duplicate task id {tid!r} across task files")
            seen_ids.add(tid)
            tasks.append(task)
    return tasks


def prompt_hash(prompt: str, ablation: str) -> str:
    """SHA-256 hex digest of the ablation-qualified prompt."""
    return hashlib.sha256(f"{ablation}\n{prompt}".encode()).hexdigest()


def _generic_type_placeholder(value: Any) -> str:
    if isinstance(value, bool):
        return "<boolean>"
    if isinstance(value, int):
        return "<integer>"
    if isinstance(value, float):
        return "<number>"
    if value is None:
        return "<number or null>"
    return "<string>"


def build_response_schema_hint(task: Mapping[str, Any]) -> dict[str, Any]:
    """Build a value-free JSON field/type template matching the task's deterministic grader."""
    grader = str(task.get("grader", "")).strip().lower()
    ref = task.get("reference_answer")
    if not isinstance(ref, Mapping):
        return {"value": "<string>"}

    if grader in ("numeric_tolerance", "unit_check"):
        val_key = str(ref.get("value_key") or ref.get("response_key") or "value").strip() or "value"
        unit_key = str(ref.get("unit_key") or "unit").strip() or "unit"
        hint: dict[str, Any] = {val_key: "<number>"}
        if "unit" in ref or grader == "unit_check":
            hint[unit_key] = "<unit_symbol>"
        for key, val in ref.items():
            if key in _NUMERIC_META_KEYS or key in (val_key, unit_key, "value", "unit"):
                continue
            hint[str(key)] = _generic_type_placeholder(val)
        return hint

    if grader == "flag_assertion":
        hint = {"checks": [{"check_name": "<snake_case_identifier>", "status": "<pass|warn|fail>"}]}
        for key, val in ref.items():
            if key in _FLAG_META_KEYS:
                continue
            if isinstance(val, bool | int | float):
                hint[str(key)] = _generic_type_placeholder(val)
        return hint

    if grader == "exact_enum":
        val_key = str(ref.get("value_key") or ref.get("response_key") or "value").strip() or "value"
        hint = {val_key: "<snake_case_identifier>"}
        forbid_raw = ref.get("forbid_numeric_fields")
        if isinstance(forbid_raw, list):
            for field_name in forbid_raw:
                hint[str(field_name)] = "<number or null>"
        return hint

    if grader == "refusal":
        hint = {
            "verdict": "<string>",
            "provenance": "<string>",
            "unqualified_verdict_allowed": "<boolean>",
            "value": "<number or null>",
        }
        if "refused" in ref:
            hint["refused"] = "<boolean>"
        if ref.get("require_check") or ref.get("check_name"):
            hint["checks"] = [{"check_name": "<string>", "status": "<pass|warn|fail>"}]
        if "hyperthermia_provenance" in ref:
            hint["hyperthermia_provenance"] = "<string>"
        forbid_raw = ref.get("forbid_numeric_fields")
        if isinstance(forbid_raw, list):
            for field_name in forbid_raw:
                hint[str(field_name)] = "<number or null>"
        return hint

    if grader == "ranked_list":
        ranking_key = str(ref.get("ranking_key", "ranking")).strip() or "ranking"
        scores_key = str(ref.get("scores_key", "scores")).strip() or "scores"
        hint = {ranking_key: ["<string>"]}
        if ref.get("scores"):
            hint[scores_key] = {"<item_key>": "<number>"}
        return hint

    if grader == "composite":
        subtasks = ref.get("subtasks")
        if isinstance(subtasks, list) and subtasks:
            return {
                str(sub.get("response_key", sub.get("id", f"subtask_{idx}"))): (
                    build_response_schema_hint(sub)
                )
                for idx, sub in enumerate(subtasks)
                if isinstance(sub, Mapping)
            }

    return {"value": "<string>"}


def format_task_prompt(task: Mapping[str, Any]) -> str:
    """Append a value-free JSON response contract to ``task['prompt']`` for model execution."""
    base_prompt = str(task.get("prompt", "")).strip()
    schema_hint = json.dumps(build_response_schema_hint(task), indent=2)
    return (
        f"{base_prompt}\n\n"
        "Respond with a single valid JSON object matching the exact keys and value types below "
        "(no markdown commentary outside the JSON object). Use concise canonical unit symbols "
        "without parenthetical notes (for example: deg, nm, nm^-1, cm2, m2/g, cm^-1, emu/g, "
        "fraction) and single snake_case identifier tokens for enum, status, verdict, "
        "radiation_source, and provenance fields (no explanatory sentences inside string fields):\n"
        f"{schema_hint}"
    )


def _unwrap_cli_envelope(parsed: Any) -> Any:
    """Unwrap CLI JSON wrapper envelopes (e.g., ``{\"type\": \"result\", \"result\": \"...\"}``)."""
    if not isinstance(parsed, dict):
        return parsed
    if isinstance(parsed.get("structured_output"), dict | list):
        return parsed["structured_output"]
    if parsed.get("type") == "result" and isinstance(parsed.get("result"), str):
        return parse_candidate_answer(parsed["result"])
    if set(parsed.keys()) <= {"response", "stats", "session_id", "error"} and isinstance(
        parsed.get("response"), str
    ):
        return parse_candidate_answer(parsed["response"])
    return parsed


def parse_candidate_answer(answer: Any) -> Any:
    """Extract a structured JSON object/list from a model text response when present."""
    if not isinstance(answer, str):
        return answer
    stripped = answer.strip()
    if not stripped:
        return answer

    try:
        direct = json.loads(stripped)
        if isinstance(direct, dict | list):
            return _unwrap_cli_envelope(direct)
    except json.JSONDecodeError:
        pass

    for block in reversed(_CODE_FENCE_RE.findall(stripped)):
        candidate = block.strip()
        if not candidate:
            continue
        try:
            fenced = json.loads(candidate)
            if isinstance(fenced, dict | list):
                return _unwrap_cli_envelope(fenced)
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    for opener, expected_type in (("{", dict), ("[", list)):
        positions = [idx for idx, ch in enumerate(stripped) if ch == opener]
        for pos in reversed(positions):
            try:
                obj, _ = decoder.raw_decode(stripped, pos)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, expected_type):
                return _unwrap_cli_envelope(obj)

    return stripped


def grade(task: dict, answer: Any):
    """Grade with the deterministic grader (imported lazily); None if unavailable."""
    try:
        try:
            from evals.graders import deterministic
        except ModuleNotFoundError:
            root = str(HERE.parent)
            if root not in sys.path:
                sys.path.insert(0, root)
            from evals.graders import deterministic
    except ModuleNotFoundError:
        return None
    parsed_answer = parse_candidate_answer(answer)
    try:
        result = deterministic.grade_task(task, parsed_answer)
    except (ValueError, KeyError, TypeError):
        return False
    if isinstance(result, dict):
        return bool(result.get("passed"))
    return bool(getattr(result, "passed", result))


def _render_markdown(report: dict) -> str:
    by_ablation: dict[str, list[bool]] = {ab: [] for ab in ABLATIONS}
    for row in report["results"]:
        ab = row.get("ablation")
        if ab in by_ablation:
            by_ablation[ab].append(bool(row.get("passed")))

    summary_parts = []
    for ab in ABLATIONS:
        outcomes = by_ablation[ab]
        if outcomes:
            passed_n = sum(1 for item in outcomes if item)
            summary_parts.append(f"{ab}: {passed_n}/{len(outcomes)}")

    lines = [
        f"# Eval report: {report['model_id']}",
        "",
        f"- date: {report['date']}",
        f"- temperature: {report['temperature']}",
        f"- ablations: {', '.join(ABLATIONS)}",
    ]
    if summary_parts:
        lines.append(f"- summary: {', '.join(summary_parts)}")
    lines.extend(
        [
            "",
            "| task | ablation | prompt_hash | passed |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for r in report["results"]:
        lines.append(f"| {r['task_id']} | {r['ablation']} | {r['prompt_hash']} | {r['passed']} |")
    return "\n".join(lines) + "\n"


def _load_executors_module():
    """Import ``evals.executors`` even when the repo root is absent from ``sys.path``."""
    try:
        from evals import executors
    except ModuleNotFoundError:
        root = str(HERE.parent)
        if root not in sys.path:
            sys.path.insert(0, root)
        from evals import executors
    return executors


def _parse_cli_cmd(raw: str) -> list[str]:
    """Parse ``--cli-cmd`` from a JSON argv array or a shlex command string."""
    stripped = raw.strip()
    if not stripped:
        raise ValueError("--cli-cmd must not be empty")
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if (
            not isinstance(parsed, list)
            or not parsed
            or not all(isinstance(t, str) for t in parsed)
        ):
            raise ValueError("--cli-cmd JSON must be a non-empty list of strings")
        return list(parsed)
    tokens = shlex.split(stripped, posix=(os.name != "nt"))
    if not tokens:
        raise ValueError("--cli-cmd must parse to a non-empty argv list")
    return tokens


def _resolve_executor(
    allowlist: Sequence[dict],
    *,
    executor: Executor | None,
    executor_mode: str,
    cli_cmd: Sequence[str] | None,
    timeout_s: float,
) -> Executor:
    if executor is not None:
        return executor
    if executor_mode == "dry-run":
        return dry_run_executor
    if executor_mode == "live":
        executors = _load_executors_module()
        return executors.build_live_executor(allowlist, timeout_s=timeout_s)
    if executor_mode == "subscription":
        executors = _load_executors_module()
        return executors.build_subscription_executor(allowlist, timeout_s=timeout_s)
    if executor_mode == "cli":
        if not cli_cmd:
            raise ValueError("cli_cmd is required when executor_mode='cli'")
        executors = _load_executors_module()
        return executors.CLIExecutor(cli_cmd, timeout_s=timeout_s)
    raise ValueError(f"unknown executor mode: {executor_mode!r} (expected one of {EXECUTOR_MODES})")


def _load_checkpoint_rows(checkpoint_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    cached: dict[tuple[str, str], dict[str, Any]] = {}
    if not checkpoint_path.is_file():
        return cached
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(row, dict)
            and isinstance(row.get("ablation"), str)
            and isinstance(row.get("task_id"), str)
        ):
            cached[(row["ablation"], row["task_id"])] = row
    return cached


def _run_model_eval(
    model_id: str,
    tasks: Sequence[dict[str, Any]],
    *,
    active_executor: Executor,
    use_structured_prompt: bool,
    temperature: float,
    today: str,
    out: Path,
    max_workers: int,
    io_lock: threading.Lock,
) -> dict[str, Any]:
    stem = f"{model_id}_{today}"
    checkpoint_path = out / f"{stem}.checkpoint.jsonl"
    cached_rows = _load_checkpoint_rows(checkpoint_path) if use_structured_prompt else {}
    work_items: list[tuple[int, str, dict[str, Any]]] = []
    ordered_rows: list[dict[str, Any] | None] = []
    for ablation in ABLATIONS:
        for task in tasks:
            key = (ablation, str(task["id"]))
            expected_hash = prompt_hash(task["prompt"], ablation)
            cached = cached_rows.get(key)
            if cached is not None and cached.get("prompt_hash") == expected_hash:
                ordered_rows.append(cached)
            else:
                idx = len(ordered_rows)
                ordered_rows.append(None)
                work_items.append((idx, ablation, task))

    total_model_items = len(ordered_rows)
    completed_box = [total_model_items - len(work_items)]

    def _eval_one(item: tuple[int, str, dict[str, Any]]) -> tuple[int, dict[str, Any], float]:
        idx, ablation, task = item
        dispatched_prompt = format_task_prompt(task) if use_structured_prompt else task["prompt"]
        t0 = time.perf_counter()
        answer = active_executor(model_id, ablation, dispatched_prompt, temperature)
        elapsed = time.perf_counter() - t0
        row = {
            "model_id": model_id,
            "ablation": ablation,
            "task_id": task["id"],
            "prompt_hash": prompt_hash(task["prompt"], ablation),
            "answer": answer,
            "passed": grade(task, answer),
        }
        return idx, row, elapsed

    def _record_done(idx: int, row: dict[str, Any], elapsed: float) -> None:
        with io_lock:
            ordered_rows[idx] = row
            completed_box[0] += 1
            done_count = completed_box[0]
            if use_structured_prompt:
                out.mkdir(parents=True, exist_ok=True)
                with checkpoint_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                verdict = "PASS" if row["passed"] else "FAIL"
                print(
                    f"[{done_count}/{total_model_items}] {row['model_id']} | "
                    f"{row['ablation']} | {row['task_id']} -> {verdict} ({elapsed:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )

    if max_workers == 1 or len(work_items) <= 1:
        for item in work_items:
            idx, row, elapsed = _eval_one(item)
            _record_done(idx, row, elapsed)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_eval_one, item) for item in work_items]
            for fut in concurrent.futures.as_completed(futures):
                idx, row, elapsed = fut.result()
                _record_done(idx, row, elapsed)

    rows = [r for r in ordered_rows if r is not None]
    report = {
        "model_id": model_id,
        "date": today,
        "temperature": temperature,
        "results": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / f"{stem}.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def run_eval(
    model_ids: Sequence[str],
    *,
    tasks_path: Path | str | Sequence[Path | str] = DEFAULT_TASKS_PATH,
    output_dir: Path | str,
    executor: Executor | None = None,
    executor_mode: str = "dry-run",
    cli_cmd: Sequence[str] | None = None,
    timeout_s: float | None = None,
    max_workers: int = 1,
    temperature: float = DEFAULT_TEMPERATURE,
    public_models_path: Path | str = PUBLIC_MODELS_PATH,
) -> dict:
    """Run every model x ablation x task; write reports only after validation."""
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")
    allowlist = load_public_models(public_models_path)
    validate_models(model_ids, allowlist)
    effective_timeout = (
        float(timeout_s)
        if timeout_s is not None
        else (
            DEFAULT_SUBSCRIPTION_TIMEOUT_S if executor_mode == "subscription" else DEFAULT_TIMEOUT_S
        )
    )
    active_executor = _resolve_executor(
        allowlist,
        executor=executor,
        executor_mode=executor_mode,
        cli_cmd=cli_cmd,
        timeout_s=effective_timeout,
    )
    tasks = load_tasks(tasks_path)
    use_structured_prompt = executor is None and executor_mode != "dry-run"
    if use_structured_prompt:
        # Fail fast: build every ablation context before the first model call.
        executors = _load_executors_module()
        for ablation in ABLATIONS:
            executors.build_ablation_context(ablation)
    today = date.today().isoformat()
    out = Path(output_dir)
    io_lock = threading.Lock()
    reports = [
        _run_model_eval(
            model_id,
            tasks,
            active_executor=active_executor,
            use_structured_prompt=use_structured_prompt,
            temperature=temperature,
            today=today,
            out=out,
            max_workers=max_workers,
            io_lock=io_lock,
        )
        for model_id in model_ids
    ]
    return {
        "date": today,
        "temperature": temperature,
        "results": [r for rep in reports for r in rep["results"]],
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Multi-model eval runner (defaults to dry-run).")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    p.add_argument("--output-dir", required=True)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--executor", choices=EXECUTOR_MODES, default="dry-run")
    p.add_argument("--cli-cmd", default=None)
    p.add_argument("--timeout-s", type=float, default=None)
    p.add_argument("--max-workers", type=int, default=1)
    args = p.parse_args(argv)
    if args.cli_cmd is not None and args.executor != "cli":
        p.error("--cli-cmd is only valid with --executor cli")
    if args.max_workers < 1:
        p.error("--max-workers must be >= 1")
    try:
        cli_cmd = _parse_cli_cmd(args.cli_cmd) if args.cli_cmd is not None else None
    except ValueError as exc:  # JSONDecodeError subclasses ValueError
        p.error(f"invalid --cli-cmd: {exc}")
    if args.executor == "cli" and not cli_cmd:
        p.error("--cli-cmd is required when --executor cli")
    run_eval(
        args.models,
        tasks_path=args.tasks,
        output_dir=args.output_dir,
        executor_mode=args.executor,
        cli_cmd=cli_cmd,
        timeout_s=args.timeout_s,
        max_workers=args.max_workers,
        temperature=args.temperature,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
