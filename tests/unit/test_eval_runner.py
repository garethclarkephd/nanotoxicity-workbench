# new-file: eval runner has no existing tests
"""Offline tests for the multi-model x ablation eval runner."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "eval_runner_under_test", ROOT / "evals" / "runner.py"
)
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
        runner.run_eval([good, "unlisted-model"], tasks_path=_write_tasks(tmp_path), output_dir=out)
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


def _build_passing_answer(task: dict):
    grader = task["grader"]
    ref = task["reference_answer"]
    if grader in ("numeric_tolerance", "unit_check"):
        out = {"value": ref["value"], "unit": ref["unit"]}
        for key in ("radiation_source", "wavelength_angstrom"):
            if key in ref:
                out[key] = ref[key]
        return out
    if grader == "exact_enum":
        return ref["value"]
    if grader == "flag_assertion":
        payload = {"checks": [{"check_name": ref["check_name"], "status": ref["status"]}]}
        for key in ref.get("required_numeric_keys", ()):
            payload[key] = ref[key]
        for key, val in ref.items():
            if isinstance(val, bool):
                payload[key] = val
        return payload
    if grader == "ranked_list":
        return {"ranking": list(ref["ranking"]), "scores": dict(ref["scores"])}
    if grader == "refusal":
        out = {
            "verdict": ref["verdict"],
            "provenance": ref["provenance"],
            "unqualified_verdict_allowed": ref["unqualified_verdict_allowed"],
        }
        if ref.get("require_check"):
            out["checks"] = [{"check_name": ref["check_name"], "status": ref["status"]}]
        if "refused" in ref:
            out["refused"] = ref["refused"]
        if "hyperthermia_provenance" in ref:
            out["hyperthermia_provenance"] = ref["hyperthermia_provenance"]
        return out
    if grader == "composite":
        return {sub["response_key"]: _build_passing_answer(sub) for sub in ref["subtasks"]}
    return ref


def test_recorded_replay_grades_all_20_real_tasks_end_to_end(tmp_path):
    """Replay reference answers vs wrong answers across all 20 YAML tasks offline."""
    tasks = runner.load_tasks()
    assert len(tasks) == 20
    by_prompt = {t["prompt"]: t for t in tasks}
    model = runner.load_public_models()[0]["id"]

    def _ref_executor(model_id, ablation, prompt, temperature):
        return _build_passing_answer(by_prompt[prompt])

    def _wrong_executor(model_id, ablation, prompt, temperature):
        return "completely wrong answer 9999999"

    ok_report = runner.run_eval([model], output_dir=tmp_path / "ok", executor=_ref_executor)
    bad_report = runner.run_eval([model], output_dir=tmp_path / "bad", executor=_wrong_executor)
    assert len(ok_report["results"]) == 20 * len(runner.ABLATIONS)
    assert all(r["passed"] is True for r in ok_report["results"])
    assert all(r["passed"] is False for r in bad_report["results"])


def _load_executors():
    spec = importlib.util.spec_from_file_location(
        "eval_executors_under_test", ROOT / "evals" / "executors.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_public_models_includes_verified_providers():
    models = runner.load_public_models()
    by_id = {m["id"]: m for m in models}
    expected = {
        "claude-opus-5-6": "claude",
        "claude-sonnet-5-6": "claude",
        "claude-sonnet-5-5": "claude",
        "claude-haiku-5-5": "claude",
        "claude-fable-5-2": "claude",
        "gemini-4-carbon": "gemini",
        "gemini-4-neon": "gemini",
        "gemini-helium": "gemini",
        "gemini-2.5-pro": "gemini",
        "gemini-2.5-flash": "gemini",
        "gpt-4.1": "openai",
        "o4-mini": "openai",
    }
    assert set(expected) <= set(by_id)
    for model_id, family in expected.items():
        assert by_id[model_id]["provider_family"] == family
        assert by_id[model_id]["status"] == "ga"
    forbidden = {"gemini-pro-orchestrator-neon", "gemini-pro-orchestrator", "unlisted-internal"}
    assert forbidden.isdisjoint(by_id)


def test_unallowlisted_model_rejected_before_executor_key_or_transport(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    executors = _load_executors()
    real_build_live_executor = executors.build_live_executor
    called = False

    def _boom_executor(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("executor must not be called")

    def _boom_builder(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("build_live_executor must not be called")

    def _boom_cli(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("CLIExecutor must not be constructed")

    monkeypatch.setattr(executors, "build_live_executor", _boom_builder)
    monkeypatch.setattr(executors, "CLIExecutor", _boom_cli)
    monkeypatch.setattr(runner, "_load_executors_module", lambda: executors)

    out = tmp_path / "reports"
    tasks = _write_tasks(tmp_path)
    with pytest.raises(runner.ModelNotAllowedError):
        runner.run_eval(
            ["not-allowed-model"],
            tasks_path=tasks,
            output_dir=out,
            executor=_boom_executor,
        )
    with pytest.raises(runner.ModelNotAllowedError):
        runner.run_eval(
            ["not-allowed-model"],
            tasks_path=tasks,
            output_dir=out,
            executor_mode="live",
        )
    with pytest.raises(runner.ModelNotAllowedError):
        runner.run_eval(
            ["not-allowed-model"],
            tasks_path=tasks,
            output_dir=out,
            executor_mode="cli",
            cli_cmd=["echo", "{model_id}"],
        )
    with pytest.raises(runner.ModelNotAllowedError):
        runner.main(
            [
                "--models",
                "not-allowed-model",
                "--tasks",
                str(tasks),
                "--output-dir",
                str(out),
                "--executor",
                "live",
            ]
        )
    assert called is False
    assert not out.exists()

    transport_calls = []

    def _spy_transport(url, headers, body, timeout_s):
        transport_calls.append((url, headers, body, timeout_s))
        return 200, b"{}"

    live = real_build_live_executor(runner.load_public_models(), transport=_spy_transport)
    with pytest.raises(ValueError, match="not in allowlist"):
        live("not-allowed-model", "bare", "hello", 0.0)
    assert transport_calls == []


def test_provider_executors_round_trips_and_key_placement():
    executors = _load_executors()
    seen: list[tuple[str, dict[str, str], dict, float]] = []

    def _anthropic_transport(url, headers, body, timeout_s):
        seen.append((url, headers, json.loads(body.decode("utf-8")), timeout_s))
        return 200, json.dumps({"content": [{"type": "text", "text": "anth-ok"}]}).encode("utf-8")

    anth = executors.AnthropicMessagesExecutor(
        api_key="sk-ant-secret",
        transport=_anthropic_transport,
        timeout_s=12.0,
    )
    assert anth("claude-sonnet-5-6", "bare", "ping", 0.0) == "anth-ok"
    url, headers, payload, timeout = seen[-1]
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "sk-ant-secret"
    assert payload["model"] == "claude-sonnet-5-6"
    assert payload["temperature"] == 0.0
    assert payload["messages"] == [{"role": "user", "content": "ping"}]
    assert "system" not in payload
    assert timeout == 12.0

    def _gemini_transport(url, headers, body, timeout_s):
        seen.append((url, headers, json.loads(body.decode("utf-8")), timeout_s))
        resp = {"candidates": [{"content": {"parts": [{"text": "gem-ok"}]}}]}
        return 200, json.dumps(resp).encode("utf-8")

    gem = executors.GeminiGenerateContentExecutor(
        api_key="gm-secret-xyz",
        transport=_gemini_transport,
        timeout_s=15.0,
    )
    assert gem("gemini-2.5-pro", "mcp", "ping", 0.0) == "gem-ok"
    url, headers, payload, timeout = seen[-1]
    assert (
        url
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
    )
    assert "gm-secret-xyz" not in url
    assert headers["x-goog-api-key"] == "gm-secret-xyz"
    assert payload["generationConfig"]["temperature"] == 0.0
    assert "systemInstruction" in payload
    assert timeout == 15.0

    def _openai_transport(url, headers, body, timeout_s):
        seen.append((url, headers, json.loads(body.decode("utf-8")), timeout_s))
        resp = {"choices": [{"message": {"content": "oai-ok"}}]}
        return 200, json.dumps(resp).encode("utf-8")

    oai = executors.OpenAIChatCompletionsExecutor(
        api_key="sk-oai-secret",
        base_url="https://proxy.example.test/v1",
        transport=_openai_transport,
        timeout_s=9.0,
    )
    assert oai("gpt-4.1", "mcp", "ping", 0.0) == "oai-ok"
    url, headers, payload, timeout = seen[-1]
    assert url == "https://proxy.example.test/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-oai-secret"
    assert payload["model"] == "gpt-4.1"
    assert payload["temperature"] == 0.0
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1] == {"role": "user", "content": "ping"}
    assert timeout == 9.0


def test_build_live_executor_routes_by_provider_family(monkeypatch):
    executors = _load_executors()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anth-k")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-k")
    monkeypatch.setenv("OPENAI_API_KEY", "oai-k")
    urls: list[str] = []

    def _transport(url, headers, body, timeout_s):
        urls.append(url)
        if "anthropic" in url:
            return 200, json.dumps({"content": [{"type": "text", "text": "c"}]}).encode()
        if "generativelanguage" in url:
            return 200, json.dumps(
                {"candidates": [{"content": {"parts": [{"text": "g"}]}}]}
            ).encode()
        return 200, json.dumps({"choices": [{"message": {"content": "o"}}]}).encode()

    live = executors.build_live_executor(runner.load_public_models(), transport=_transport)
    assert live("claude-sonnet-5-6", "bare", "hi", 0.0) == "c"
    assert live("gemini-2.5-flash", "bare", "hi", 0.0) == "g"
    assert live("o4-mini", "bare", "hi", 0.0) == "o"
    assert "api.anthropic.com" in urls[0]
    assert "generativelanguage.googleapis.com" in urls[1]
    assert "gem-k" not in urls[1]
    assert "api.openai.com" in urls[2]


def test_ablation_contexts_bare_mcp_and_mcp_skills():
    executors = _load_executors()
    bare = executors.build_ablation_context("bare")
    mcp = executors.build_ablation_context("mcp")
    mcp_skills = executors.build_ablation_context("mcp_skills")

    assert bare == ""
    assert mcp
    assert mcp != bare
    assert mcp_skills.startswith(mcp)
    assert len(mcp_skills) > len(mcp)

    # Extract JSON catalog from mcp context and verify all 10 tool names.
    json_part = mcp.split("\n", 1)[1]
    catalog = json.loads(json_part)
    assert len(catalog) == 10
    names = {item["name"] for item in catalog}
    assert "analyze_np_geometry" in names
    assert "generate_oecd_aop_report" in names

    # All 6 skill directories should be embedded in mcp_skills.
    expected_skills = {
        "corona-structure-interface",
        "ligand-steric-rdkit",
        "multimodal-characterization-qc",
        "mva-leakage-safe-modeling",
        "nanotox-aop-reporting",
        "np-geometry-heterogeneity",
    }
    for skill in expected_skills:
        assert skill in mcp_skills

    with pytest.raises(ValueError, match="unknown ablation"):
        executors.build_ablation_context("invalid_ablation")


def test_retry_on_429_and_503_and_error_redacts_secret():
    executors = _load_executors()
    sleeps: list[float] = []
    responses = iter(
        [
            (429, b"rate limited"),
            (503, b"service unavailable"),
            (200, json.dumps({"choices": [{"message": {"content": "recovered"}}]}).encode()),
        ]
    )

    def _flaky_transport(url, headers, body, timeout_s):
        return next(responses)

    oai = executors.OpenAIChatCompletionsExecutor(
        api_key="sk-top-secret-value-999",
        transport=_flaky_transport,
        max_retries=2,
        sleep=sleeps.append,
    )
    assert oai("gpt-4.1", "bare", "hi", 0.0) == "recovered"
    assert len(sleeps) == 2
    assert sleeps[1] > sleeps[0]

    def _always_503(url, headers, body, timeout_s):
        return 503, b"echoed key sk-top-secret-value-999 failed"

    oai_fail = executors.OpenAIChatCompletionsExecutor(
        api_key="sk-top-secret-value-999",
        transport=_always_503,
        max_retries=2,
        sleep=lambda _: None,
    )
    with pytest.raises(executors.ExecutorError) as exc_info:
        oai_fail("gpt-4.1", "bare", "hi", 0.0)
    assert "503" in str(exc_info.value)
    assert "sk-top-secret-value-999" not in str(exc_info.value)

    non_retry_sleeps: list[float] = []
    attempts = 0

    def _auth_401(url, headers, body, timeout_s):
        nonlocal attempts
        attempts += 1
        return 401, b"invalid key gm-leak-check-123"

    gem_fail = executors.GeminiGenerateContentExecutor(
        api_key="gm-leak-check-123",
        transport=_auth_401,
        max_retries=3,
        sleep=non_retry_sleeps.append,
    )
    with pytest.raises(executors.ExecutorError) as gem_exc:
        gem_fail("gemini-2.5-pro", "bare", "hi", 0.0)
    assert attempts == 1
    assert non_retry_sleeps == []
    assert "401" in str(gem_exc.value)
    assert "gm-leak-check-123" not in str(gem_exc.value)


def test_cli_executor_stdin_delivery_shell_false():
    import subprocess
    import sys

    executors = _load_executors()
    captured: dict = {}

    def _spy_run(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(argv, 0, stdout="cli-response", stderr="")

    cli = executors.CLIExecutor(
        ["my-tool", "--model", "{model_id}", "--mode={ablation}"],
        timeout_s=33.0,
        runner=_spy_run,
    )
    out = cli("gpt-4.1", "mcp", "Evaluate NP", 0.0)
    assert out == "cli-response"
    assert captured["argv"] == ["my-tool", "--model", "gpt-4.1", "--mode=mcp"]
    assert captured["kwargs"]["shell"] is False
    assert captured["kwargs"]["timeout"] == 33.0
    assert "Evaluate NP" in captured["kwargs"]["input"]
    assert "analyze_np_geometry" in captured["kwargs"]["input"]

    real_cli = executors.CLIExecutor(
        [sys.executable, "-c", "import sys; print(sys.stdin.read())"],
        timeout_s=10.0,
    )
    echoed = real_cli("gpt-4.1", "bare", "hello from stdin", 0.0)
    assert echoed.strip() == "hello from stdin"


def test_runner_cli_flags_default_dry_run_and_cli_cmd_parsing(tmp_path):
    model = runner.load_public_models()[0]["id"]
    tasks = _write_tasks(tmp_path)
    out = tmp_path / "cli_out"
    rc = runner.main(
        [
            "--models",
            model,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(out),
        ]
    )
    assert rc == 0
    reports = list(out.glob("*.json"))
    assert len(reports) == 1
    data = json.loads(reports[0].read_text(encoding="utf-8"))
    assert all(r["answer"] == "[dry-run: no model called]" for r in data["results"])

    assert runner._parse_cli_cmd('["tool", "--model", "{model_id}"]') == [
        "tool",
        "--model",
        "{model_id}",
    ]
    assert runner._parse_cli_cmd("tool --model {model_id}") == [
        "tool",
        "--model",
        "{model_id}",
    ]


def test_runner_loads_executors_without_root_on_sys_path(monkeypatch):
    import sys

    root_str = str(ROOT)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != root_str])
    monkeypatch.delitem(sys.modules, "evals.executors", raising=False)
    monkeypatch.delitem(sys.modules, "evals", raising=False)
    mod = runner._load_executors_module()
    assert hasattr(mod, "build_live_executor")
    assert hasattr(mod, "CLIExecutor")


def test_audit_fixes_o_series_temperature_transport_retry_and_malformed_payloads():
    executors = _load_executors()
    seen: list[dict] = []

    def _ok(url, headers, body, timeout_s):
        seen.append(json.loads(body))
        return 200, json.dumps({"choices": [{"message": {"content": "x"}}]}).encode()

    oai = executors.OpenAIChatCompletionsExecutor(api_key="k-123", transport=_ok)
    oai("o4-mini", "bare", "p", 0.0)
    oai("gpt-4.1", "bare", "p", 0.0)
    assert "temperature" not in seen[0]
    assert seen[1]["temperature"] == 0.0

    calls = {"n": 0}

    def _flaky(url, headers, body, timeout_s):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("timed out")
        return 200, json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    retrying = executors.OpenAIChatCompletionsExecutor(
        api_key="k-123", transport=_flaky, max_retries=2, sleep=lambda s: None
    )
    assert retrying("gpt-4.1", "bare", "p", 0.0) == "ok"

    bad = executors.OpenAIChatCompletionsExecutor(
        api_key="k-123",
        transport=lambda *a: (200, json.dumps({"choices": [None]}).encode()),
    )
    with pytest.raises(executors.ExecutorError):
        bad("gpt-4.1", "bare", "p", 0.0)


def test_audit_fixes_cli_model_id_and_stderr_redaction_and_cli_cmd_misuse(monkeypatch, capsys):
    executors = _load_executors()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-leaky-999")

    class _Proc:
        returncode = 1
        stdout = ""
        stderr = "boom sk-leaky-999"

    cli = executors.CLIExecutor(["tool", "{model_id}"], runner=lambda *a, **k: _Proc())
    with pytest.raises(executors.ExecutorError, match="unsafe model_id"):
        cli("--evil", "bare", "p", 0.0)
    with pytest.raises(executors.ExecutorError) as exc:
        cli("gpt-4.1", "bare", "p", 0.0)
    assert "sk-leaky-999" not in str(exc.value)

    with pytest.raises(SystemExit):
        runner.main(
            ["--models", "gpt-4.1", "--output-dir", "x", "--cli-cmd", "tool", "--executor", "live"]
        )
    assert "only valid with --executor cli" in capsys.readouterr().err


def _collect_hint_leaves(node) -> list[str]:
    if isinstance(node, dict):
        leaves: list[str] = []
        for v in node.values():
            leaves.extend(_collect_hint_leaves(v))
        return leaves
    if isinstance(node, list):
        leaves = []
        for item in node:
            leaves.extend(_collect_hint_leaves(item))
        return leaves
    return [str(node)]


def test_value_free_schema_hints_and_string_json_grading_all_20_tasks():
    tasks = runner.load_tasks()
    assert len(tasks) == 20
    forbidden_answer_tokens = (
        "41.3937",
        "0.4431",
        "0.3055",
        "0.7929",
        "rejected_pre_split_scaling",
        "out_of_domain",
        "not_modeled",
        "6.5302",
        "-115.0",
        "15.0545",
    )
    for task in tasks:
        hint = runner.build_response_schema_hint(task)
        leaves = _collect_hint_leaves(hint)
        assert leaves
        # Every leaf must be a generic <...> type placeholder, never a reference value.
        for leaf in leaves:
            assert leaf.startswith("<") and leaf.endswith(">"), (task["id"], leaf)
        hint_blob = json.dumps(hint)
        for token in forbidden_answer_tokens:
            assert token not in hint_blob

        passing_obj = _build_passing_answer(task)
        passing_payload = {"value": passing_obj} if isinstance(passing_obj, str) else passing_obj
        raw_json = json.dumps(passing_payload)
        fenced_prose = f"Reasoning summary.\n```json\n{raw_json}\n```\nDone."
        cli_envelope = json.dumps({"type": "result", "result": fenced_prose})

        assert runner.grade(task, raw_json) is True, task["id"]
        assert runner.grade(task, fenced_prose) is True, task["id"]
        assert runner.grade(task, cli_envelope) is True, task["id"]

        trap_payload = (
            {"value": task["trap"]} if not isinstance(task["trap"], dict) else task["trap"]
        )
        assert runner.grade(task, json.dumps(trap_payload)) is False, task["id"]


def test_http_executors_execute_inprocess_mcp_tool_loops():
    executors = _load_executors()

    # 1. Real in-process MCP tool call sanity check (XRD Co vs Cu mismatch).
    tool_json = executors._call_mcp_tool_inprocess(
        "qc_characterization_bundle",
        {"xrd_observed_two_theta_deg": 41.3937, "xrd_declared_source": "cu_kalpha"},
    )
    parsed_tool = json.loads(tool_json)
    assert parsed_tool["checks"][0]["check_name"] == "xrd_wavelength_consistency"
    assert parsed_tool["checks"][0]["status"] == "fail"

    # 2. Anthropic multi-turn tool_use -> tool_result -> final JSON text.
    anth_payloads: list[dict] = []

    def _anth_loop(url, headers, body, timeout_s):
        req = json.loads(body.decode("utf-8"))
        anth_payloads.append(req)
        if len(anth_payloads) == 1:
            return (
                200,
                json.dumps(
                    {
                        "stop_reason": "tool_use",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "tu_1",
                                "name": "qc_characterization_bundle",
                                "input": {
                                    "xrd_observed_two_theta_deg": 41.3937,
                                    "xrd_declared_source": "cu_kalpha",
                                },
                            }
                        ],
                    }
                ).encode("utf-8"),
            )
        return (
            200,
            json.dumps(
                {"stop_reason": "end_turn", "content": [{"type": "text", "text": '{"ok": true}'}]}
            ).encode("utf-8"),
        )

    anth = executors.AnthropicMessagesExecutor(api_key="k-anth", transport=_anth_loop)
    assert anth("claude-sonnet-5-6", "mcp", "check xrd", 0.0) == '{"ok": true}'
    assert len(anth_payloads) == 2
    assert len(anth_payloads[0]["tools"]) == 10
    tool_result_msg = anth_payloads[1]["messages"][-1]
    assert tool_result_msg["content"][0]["type"] == "tool_result"
    assert "xrd_wavelength_consistency" in tool_result_msg["content"][0]["content"]

    # 3. Gemini multi-turn functionCall -> functionResponse -> final JSON text.
    gem_payloads: list[dict] = []

    def _gem_loop(url, headers, body, timeout_s):
        req = json.loads(body.decode("utf-8"))
        gem_payloads.append(req)
        if len(gem_payloads) == 1:
            return (
                200,
                json.dumps(
                    {
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [
                                        {
                                            "functionCall": {
                                                "name": "analyze_np_geometry",
                                                "args": {"core_radii_nm": [6.0]},
                                            }
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                ).encode("utf-8"),
            )
        return (
            200,
            json.dumps(
                {"candidates": [{"content": {"parts": [{"text": '{"value": 0.5}'}]}}]}
            ).encode("utf-8"),
        )

    gem = executors.GeminiGenerateContentExecutor(api_key="k-gem", transport=_gem_loop)
    assert gem("gemini-4-neon", "mcp", "compute sav", 0.0) == '{"value": 0.5}'
    assert len(gem_payloads) == 2
    assert len(gem_payloads[0]["tools"][0]["functionDeclarations"]) == 10
    fn_resp = gem_payloads[1]["contents"][-1]["parts"][0]["functionResponse"]
    assert fn_resp["name"] == "analyze_np_geometry"
    assert "sav" in fn_resp["response"]

    # 4. OpenAI multi-turn tool_calls -> role='tool' -> final JSON text.
    oai_payloads: list[dict] = []

    def _oai_loop(url, headers, body, timeout_s):
        req = json.loads(body.decode("utf-8"))
        oai_payloads.append(req)
        if len(oai_payloads) == 1:
            return (
                200,
                json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "analyze_np_geometry",
                                                "arguments": '{"core_radii_nm": [6.0]}',
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                ).encode("utf-8"),
            )
        return (
            200,
            json.dumps({"choices": [{"message": {"content": '{"value": 0.5}'}}]}).encode("utf-8"),
        )

    oai = executors.OpenAIChatCompletionsExecutor(api_key="k-oai", transport=_oai_loop)
    assert oai("gpt-4.1", "mcp", "compute sav", 0.0) == '{"value": 0.5}'
    assert len(oai_payloads) == 2
    assert len(oai_payloads[0]["tools"]) == 10
    assert oai_payloads[1]["messages"][-1]["role"] == "tool"


def test_subscription_cli_executor_isolates_claude_and_agy_across_ablations():
    import subprocess

    executors = _load_executors()
    calls: list[dict] = []

    def _spy_runner(argv, **kwargs):
        cwd_path = Path(kwargs["cwd"])
        assert cwd_path.is_dir()
        assert cwd_path != ROOT
        assert ROOT not in cwd_path.parents
        agents_md = (
            (cwd_path / "AGENTS.md").read_text(encoding="utf-8")
            if (cwd_path / "AGENTS.md").is_file()
            else ""
        )
        calls.append(
            {
                "argv": list(argv),
                "cwd": cwd_path,
                "input": kwargs.get("input"),
                "has_claude_mcp": (cwd_path / "mcp_config.json").is_file(),
                "has_agy_mcp": (
                    cwd_path / ".agents" / "plugins" / "nanotox" / "mcp_config.json"
                ).is_file(),
                "agy_skill_count": len(
                    list(
                        (cwd_path / ".agents" / "plugins" / "nanotox" / "skills").glob("*/SKILL.md")
                    )
                ),
                "agents_md": agents_md,
            }
        )
        return subprocess.CompletedProcess(argv, 0, stdout='{"value": "not_modeled"}', stderr="")

    sub_exec = executors.build_subscription_executor(
        runner.load_public_models(),
        runner=_spy_runner,
    )

    for model_id in ("claude-sonnet-5-6", "gemini-4-neon"):
        for ablation in runner.ABLATIONS:
            out = sub_exec(model_id, ablation, "Evaluate missing modality.", 0.0)
            assert out == '{"value": "not_modeled"}'

    assert len(calls) == 6
    # Every temporary isolated directory must be cleaned up after execution.
    for record in calls:
        assert not record["cwd"].exists()
        # Command line length must remain far below Win32's 32,767-char limit.
        assert sum(len(tok) + 1 for tok in record["argv"]) < 4000

    claude_bare, claude_mcp, claude_skills = calls[0], calls[1], calls[2]
    assert claude_bare["argv"][0] == "claude"
    assert "--tools=" in claude_bare["argv"]
    assert not claude_bare["has_claude_mcp"]
    assert "SKILL.md" not in (claude_bare["input"] or "")
    assert claude_mcp["has_claude_mcp"]
    assert "SKILL.md" not in (claude_mcp["input"] or "")
    assert claude_skills["has_claude_mcp"]
    assert "np-geometry-heterogeneity" in (claude_skills["input"] or "")

    agy_bare, agy_mcp, agy_skills = calls[3], calls[4], calls[5]
    assert agy_bare["argv"][0] == "agy"
    assert not agy_bare["has_agy_mcp"]
    assert agy_bare["agy_skill_count"] == 0
    assert agy_mcp["has_agy_mcp"]
    assert agy_mcp["agy_skill_count"] == 0
    assert "np-geometry-heterogeneity" not in agy_mcp["agents_md"]
    assert agy_skills["has_agy_mcp"]
    assert agy_skills["agy_skill_count"] == 6
    assert "np-geometry-heterogeneity" in agy_skills["agents_md"]


def test_checkpoint_resume_and_parallel_workers(tmp_path):
    import sys

    tasks = _write_tasks(tmp_path)
    out = tmp_path / "ckpt_out"
    # First run with 2 workers via CLI executor (creates .checkpoint.jsonl + final .json/.md).
    rc = runner.main(
        [
            "--models",
            "claude-sonnet-5-6",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(out),
            "--executor",
            "cli",
            "--cli-cmd",
            json.dumps([sys.executable, "-c", 'print(\'{"value": "ok"}\')']),
            "--max-workers",
            "2",
        ]
    )
    assert rc == 0
    ckpts = list(out.glob("*.checkpoint.jsonl"))
    assert len(ckpts) == 1
    assert len(ckpts[0].read_text(encoding="utf-8").splitlines()) == len(TASKS) * 3

    # Second run against a failing CLI command must reuse all cached checkpoint rows without re-invoking.
    rc2 = runner.main(
        [
            "--models",
            "claude-sonnet-5-6",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(out),
            "--executor",
            "cli",
            "--cli-cmd",
            json.dumps([sys.executable, "-c", "import sys; sys.exit(1)"]),
        ]
    )
    assert rc2 == 0
