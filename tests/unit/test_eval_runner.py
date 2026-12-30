# new-file: eval runner has no existing tests
"""Offline tests for the multi-model x ablation eval runner."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("eval_runner_under_test", ROOT / "evals" / "runner.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

TASKS = [
    {
        "id": "t01",
        "family": "synthetic",
        "prompt": "Synthetic prompt one.",
        "reference_answer": "1.0",
        "grader": "numeric",
        "real_data_refs": [],
        "trap": "synthetic trap",
    },
    {
        "id": "t02",
        "family": "synthetic",
        "prompt": "Synthetic prompt two.",
        "reference_answer": "2.0",
        "grader": "numeric",
        "real_data_refs": [],
        "trap": "synthetic trap",
    },
]


def _write_tasks(tmp_path: Path) -> Path:
    import yaml

    path = tmp_path / "tasks.yaml"
    path.write_text(yaml.safe_dump({"tasks": TASKS}), encoding="utf-8")
    return path


def test_ablation_names_exact():
    assert tuple(runner.ABLATIONS) == ("bare", "mcp", "mcp_skills")


def test_public_models_file_has_required_fields():
    models = runner.load_public_models()
    assert models
    for entry in models:
        assert {"id", "provider_family", "release_date", "status"} <= set(entry)
        assert entry["status"] == "ga"


def test_non_allowlisted_model_rejected_before_any_write(tmp_path):
    out = tmp_path / "reports"
    with pytest.raises(runner.ModelNotAllowedError):
        runner.run_eval(
            ["not-a-public-model"],
            tasks_path=_write_tasks(tmp_path),
            output_dir=out,
        )
    assert not out.exists()
    assert list(tmp_path.glob("**/*.json")) == []
    assert list(tmp_path.glob("**/*.md")) == []


def test_mixed_list_rejected_entirely(tmp_path):
    good = runner.load_public_models()[0]["id"]
    out = tmp_path / "reports"
    with pytest.raises(runner.ModelNotAllowedError):
        runner.run_eval(
            [good, "unlisted-model"], tasks_path=_write_tasks(tmp_path), output_dir=out
        )
    assert not out.exists()


def test_prompt_hash_is_sha256_and_stable():
    h1 = runner.prompt_hash("hello", "bare")
    h2 = runner.prompt_hash("hello", "bare")
    assert re.fullmatch(r"[0-9a-f]{64}", h1)
    assert h1 == h2
    assert runner.prompt_hash("hello", "mcp") != h1


def test_default_dry_run_writes_reports_without_network(tmp_path, monkeypatch):
    import socket

    def _no_net(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(socket, "socket", _no_net)
    model = runner.load_public_models()[0]["id"]
    out = tmp_path / "reports"
    result = runner.run_eval([model], tasks_path=_write_tasks(tmp_path), output_dir=out)
    md = list(out.glob("*.md"))
    js = list(out.glob("*.json"))
    assert len(md) == 1 and len(js) == 1
    data = json.loads(js[0].read_text(encoding="utf-8"))
    assert data["temperature"] == runner.DEFAULT_TEMPERATURE
    assert data["date"]
    rows = data["results"]
    assert len(rows) == len(TASKS) * len(runner.ABLATIONS)
    assert {r["ablation"] for r in rows} == set(runner.ABLATIONS)
    for r in rows:
        assert r["model_id"] == model
        assert re.fullmatch(r"[0-9a-f]{64}", r["prompt_hash"])
    assert result["results"]


def test_injected_executor_is_used(tmp_path):
    model = runner.load_public_models()[0]["id"]
    calls = []

    def fake(model_id, ablation, prompt, temperature):
        calls.append((model_id, ablation))
        return "synthetic answer"

    runner.run_eval(
        [model], tasks_path=_write_tasks(tmp_path), output_dir=tmp_path / "r", executor=fake
    )
    assert len(calls) == len(TASKS) * 3
