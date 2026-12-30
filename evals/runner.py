"""Multi-model x 3-ablation eval runner with a strict public-model allowlist.

The runner never calls a model API, network or subprocess itself. The model call
is an injectable ``executor``; the default is a dry-run that returns a placeholder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PUBLIC_MODELS_PATH = HERE / "public_models.yaml"
DEFAULT_TASKS_PATH = HERE / "tasks"
ABLATIONS: tuple[str, ...] = ("bare", "mcp", "mcp_skills")
EXECUTOR_MODES: tuple[str, ...] = ("dry-run", "live", "cli")
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT_S = 60.0
TASK_FIELDS = ("id", "family", "prompt", "reference_answer", "grader", "real_data_refs", "trap")

Executor = Callable[[str, str, str, float], str]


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


def grade(task: dict, answer: str):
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
    try:
        result = deterministic.grade_task(task, answer)
    except (ValueError, KeyError, TypeError):
        return False
    if isinstance(result, dict):
        return bool(result.get("passed"))
    return bool(getattr(result, "passed", result))


def _render_markdown(report: dict) -> str:
    lines = [
        f"# Eval report: {report['model_id']}",
        "",
        f"- date: {report['date']}",
        f"- temperature: {report['temperature']}",
        f"- ablations: {', '.join(ABLATIONS)}",
        "",
        "| task | ablation | prompt_hash | passed |",
        "| :--- | :--- | :--- | :--- |",
    ]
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
    if executor_mode == "cli":
        if not cli_cmd:
            raise ValueError("cli_cmd is required when executor_mode='cli'")
        executors = _load_executors_module()
        return executors.CLIExecutor(cli_cmd, timeout_s=timeout_s)
    raise ValueError(f"unknown executor mode: {executor_mode!r} (expected one of {EXECUTOR_MODES})")


def run_eval(
    model_ids: Sequence[str],
    *,
    tasks_path: Path | str | Sequence[Path | str] = DEFAULT_TASKS_PATH,
    output_dir: Path | str,
    executor: Executor | None = None,
    executor_mode: str = "dry-run",
    cli_cmd: Sequence[str] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    temperature: float = DEFAULT_TEMPERATURE,
    public_models_path: Path | str = PUBLIC_MODELS_PATH,
) -> dict:
    """Run every model x ablation x task; write reports only after validation."""
    allowlist = load_public_models(public_models_path)
    validate_models(model_ids, allowlist)
    active_executor = _resolve_executor(
        allowlist,
        executor=executor,
        executor_mode=executor_mode,
        cli_cmd=cli_cmd,
        timeout_s=timeout_s,
    )
    tasks = load_tasks(tasks_path)
    if executor is None and executor_mode != "dry-run":
        # Fail fast: build every ablation context before the first paid call.
        executors = _load_executors_module()
        for ablation in ABLATIONS:
            executors.build_ablation_context(ablation)
    today = date.today().isoformat()
    out = Path(output_dir)
    reports = []
    for model_id in model_ids:
        rows = []
        for ablation in ABLATIONS:
            for task in tasks:
                answer = active_executor(model_id, ablation, task["prompt"], temperature)
                rows.append(
                    {
                        "model_id": model_id,
                        "ablation": ablation,
                        "task_id": task["id"],
                        "prompt_hash": prompt_hash(task["prompt"], ablation),
                        "answer": answer,
                        "passed": grade(task, answer),
                    }
                )
        reports.append(
            {"model_id": model_id, "date": today, "temperature": temperature, "results": rows}
        )
    out.mkdir(parents=True, exist_ok=True)
    for report in reports:
        stem = f"{report['model_id']}_{today}"
        (out / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / f"{stem}.md").write_text(_render_markdown(report), encoding="utf-8")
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
    p.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    args = p.parse_args(argv)
    if args.cli_cmd is not None and args.executor != "cli":
        p.error("--cli-cmd is only valid with --executor cli")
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
        temperature=args.temperature,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
