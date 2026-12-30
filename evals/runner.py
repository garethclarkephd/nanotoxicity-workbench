"""Multi-model x 3-ablation eval runner with a strict public-model allowlist.

The runner never calls a model API, network or subprocess itself. The model call
is an injectable ``executor``; the default is a dry-run that returns a placeholder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PUBLIC_MODELS_PATH = HERE / "public_models.yaml"
DEFAULT_TASKS_PATH = HERE / "tasks"
ABLATIONS: tuple[str, ...] = ("bare", "mcp", "mcp_skills")
DEFAULT_TEMPERATURE = 0.0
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


def run_eval(
    model_ids: Sequence[str],
    *,
    tasks_path: Path | str | Sequence[Path | str] = DEFAULT_TASKS_PATH,
    output_dir: Path | str,
    executor: Executor = dry_run_executor,
    temperature: float = DEFAULT_TEMPERATURE,
    public_models_path: Path | str = PUBLIC_MODELS_PATH,
) -> dict:
    """Run every model x ablation x task; write reports only after validation."""
    validate_models(model_ids, load_public_models(public_models_path))
    tasks = load_tasks(tasks_path)
    today = date.today().isoformat()
    out = Path(output_dir)
    reports = []
    for model_id in model_ids:
        rows = []
        for ablation in ABLATIONS:
            for task in tasks:
                answer = executor(model_id, ablation, task["prompt"], temperature)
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
    p = argparse.ArgumentParser(description="Dry-run eval runner (no model calls).")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    p.add_argument("--output-dir", required=True)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    args = p.parse_args(argv)
    run_eval(
        args.models,
        tasks_path=args.tasks,
        output_dir=args.output_dir,
        temperature=args.temperature,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
