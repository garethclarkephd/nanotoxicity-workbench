"""Offline-testable HTTP, subscription-CLI, and custom-CLI executors for the eval runner.

Uses only the Python standard library at import time. The ``mcp`` and
``mcp_skills`` ablations bind the 10 ``MCPServer`` tools for live execution
(either in-process for HTTP executors or via an isolated stdio MCP server for
subscription CLIs) while keeping ``bare`` strictly zero-tool and isolated from
the repository checkout.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]
SleepFn = Callable[[float], None]
SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]
ToolCaller = Callable[[str, Mapping[str, Any] | None], str]

ABLATIONS: tuple[str, ...] = ("bare", "mcp", "mcp_skills")
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
DEFAULT_ANTHROPIC_ENDPOINT = "https://api.anthropic.com/v1/messages"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_SUBSCRIPTION_TIMEOUT_S = 180.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_TOOL_ROUNDS = 8
DEFAULT_BACKOFF_BASE_S = 0.5
_MAX_ERROR_SNIPPET = 300
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_SKILLS_DIR = _REPO_ROOT / "skills"
_MCP_LAUNCH_CODE = (
    "import os, sys; os.chdir(sys.argv[1]); from nanotox_workbench.mcp_server import main; main()"
)

_O_SERIES_RE = re.compile(r"^o\d")
_SAFE_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SECRET_ENV_VARS = ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")
_UNSUPPORTED_GEMINI_SCHEMA_KEYS = frozenset(
    {"title", "default", "additionalProperties", "$schema", "$defs", "examples"}
)


class ExecutorError(RuntimeError):
    """Raised when an executor call fails; messages never include API keys."""


def _redact_secret(text: str, secret: str) -> str:
    if secret:
        return text.replace(secret, "[REDACTED]")
    return text


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow redirects: they would forward API-key headers to another host."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirect)


def _default_transport(
    url: str,
    headers: dict[str, str],
    body: bytes,
    timeout_s: float,
) -> tuple[int, bytes]:
    if not url.lower().startswith("https://"):
        raise ExecutorError("refusing non-https endpoint")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with _NO_REDIRECT_OPENER.open(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def _run_coro_sync(coro_factory: Callable[[], Any]) -> Any:
    """Execute an async coroutine factory safely whether or not an event loop is active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_factory())).result()


def _list_mcp_tools() -> list[Any]:
    from nanotox_workbench.mcp_server import build_server

    server = build_server()

    async def _fetch() -> list[Any]:
        return list(await server.list_tools())

    return list(_run_coro_sync(_fetch))


@functools.lru_cache(maxsize=1)
def _mcp_tool_schemas() -> tuple[dict[str, Any], ...]:
    tools = _list_mcp_tools()
    specs = []
    for tool in sorted(tools, key=lambda item: item.name):
        schema = dict(tool.input_schema or {"type": "object", "properties": {}})
        specs.append(
            {
                "name": str(tool.name),
                "description": str(tool.description or ""),
                "input_schema": schema,
            }
        )
    return tuple(specs)


def _call_mcp_tool_inprocess(name: str, arguments: Mapping[str, Any] | None = None) -> str:
    """Invoke a registered ``MCPServer`` tool in-process and serialize its text payload."""
    from nanotox_workbench.mcp_server import build_server

    server = build_server()
    payload = dict(arguments) if isinstance(arguments, Mapping) else {}

    async def _invoke() -> Any:
        return await server.call_tool(name, payload)

    try:
        result = _run_coro_sync(_invoke)
    except Exception as exc:  # noqa: BLE001 - surface tool error back to the model
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    content = getattr(result, "content", None)
    if isinstance(content, list):
        texts = [str(item.text) for item in content if isinstance(getattr(item, "text", None), str)]
        if texts:
            return "\n".join(texts)
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result)
    except TypeError:
        return str(result)


def _sanitize_gemini_schema(schema: Any) -> Any:
    """Convert Pydantic/MCP JSON Schema into Gemini ``FunctionDeclaration.parameters`` format."""
    if not isinstance(schema, Mapping):
        return schema
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        non_null = [
            branch
            for branch in schema["anyOf"]
            if not (isinstance(branch, Mapping) and branch.get("type") == "null")
        ]
        has_null = len(non_null) < len(schema["anyOf"])
        if len(non_null) == 1 and isinstance(non_null[0], Mapping):
            merged = dict(_sanitize_gemini_schema(non_null[0]))
            if has_null:
                merged["nullable"] = True
            if "description" in schema and "description" not in merged:
                merged["description"] = schema["description"]
            return merged
        return {"type": "OBJECT", "nullable": has_null} if has_null else {"type": "OBJECT"}

    cleaned: dict[str, Any] = {}
    for key, val in schema.items():
        if key in _UNSUPPORTED_GEMINI_SCHEMA_KEYS:
            continue
        if key == "properties" and isinstance(val, Mapping):
            cleaned["properties"] = {
                str(prop_name): _sanitize_gemini_schema(prop_schema)
                for prop_name, prop_schema in val.items()
            }
        elif key == "items":
            cleaned["items"] = _sanitize_gemini_schema(val)
        else:
            cleaned[key] = val
    if "type" not in cleaned:
        cleaned["type"] = "object"
    return cleaned


def _build_mcp_catalog_text() -> str:
    catalog = [
        {
            "name": spec["name"],
            "description": spec["description"],
            "parameters": list((spec["input_schema"] or {}).get("properties", {}).keys()),
            "required": list((spec["input_schema"] or {}).get("required", ())),
        }
        for spec in _mcp_tool_schemas()
    ]
    return "Available MCP tools (catalog JSON):\n" + json.dumps(catalog, indent=2)


def _load_skills_text(skills_dir: Path | str | None = None) -> str:
    root = Path(skills_dir) if skills_dir is not None else _DEFAULT_SKILLS_DIR
    skill_paths = sorted(root.glob("*/SKILL.md"))
    if not skill_paths:
        raise FileNotFoundError(f"no SKILL.md guides found under {root}")
    sections = []
    for path in skill_paths:
        body = path.read_text(encoding="utf-8").strip()
        sections.append(f"## Skill: {path.parent.name}\n{body}")
    return "\n\n".join(sections)


def build_ablation_context(ablation: str, *, skills_dir: Path | str | None = None) -> str:
    """Build the extra system/context text for an ablation mode (cached per ablation)."""
    key = str(skills_dir) if skills_dir is not None else None
    return _build_ablation_context_cached(ablation, key)


@functools.lru_cache(maxsize=16)
def _build_ablation_context_cached(ablation: str, skills_dir: str | None) -> str:
    if ablation not in ABLATIONS:
        raise ValueError(f"unknown ablation: {ablation!r} (expected one of {ABLATIONS})")
    if ablation == "bare":
        return ""
    mcp_catalog = _build_mcp_catalog_text()
    if ablation == "mcp":
        return mcp_catalog
    skills_text = _load_skills_text(skills_dir)
    return f"{mcp_catalog}\n\n{skills_text}"


def _resolve_api_key(explicit_key: str | None, env_var: str) -> str:
    if explicit_key is not None:
        key = explicit_key.strip()
    else:
        key = os.environ.get(env_var, "").strip()
    if not key:
        raise ExecutorError(f"missing API key: set {env_var}")
    return key


def _is_retryable(status: int) -> bool:
    return status in RETRYABLE_STATUS_CODES or 500 <= status < 600


def _post_json_with_retry(
    *,
    provider: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    api_key: str,
    transport: Transport,
    timeout_s: float,
    max_retries: int,
    backoff_base_s: float,
    sleep: SleepFn,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    attempts = max(0, max_retries) + 1
    last_error = ""

    for attempt in range(attempts):
        try:
            status, raw = transport(url, headers, body, timeout_s)
        except (OSError, TimeoutError) as exc:  # URLError/ConnectionError are OSError
            detail = _redact_secret(str(exc), api_key)
            last_error = f"{provider} request failed: {detail}"
            if attempt + 1 >= attempts:
                raise ExecutorError(last_error) from None
            sleep(backoff_base_s * (2**attempt))
            continue
        except Exception as exc:  # noqa: BLE001
            detail = _redact_secret(str(exc), api_key)
            raise ExecutorError(f"{provider} request failed: {detail}") from None

        if 200 <= status < 300:
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                detail = _redact_secret(str(exc), api_key)
                raise ExecutorError(f"{provider} returned invalid JSON: {detail}") from None
            if not isinstance(data, dict):
                raise ExecutorError(f"{provider} returned unexpected JSON payload type")
            return data

        snippet = _redact_secret(raw.decode("utf-8", errors="replace"), api_key).strip()
        if len(snippet) > _MAX_ERROR_SNIPPET:
            snippet = snippet[:_MAX_ERROR_SNIPPET] + "..."
        last_error = (
            f"{provider} HTTP {status}: {snippet}" if snippet else f"{provider} HTTP {status}"
        )

        if not _is_retryable(status) or attempt + 1 >= attempts:
            raise ExecutorError(last_error)

        sleep(backoff_base_s * (2**attempt))

    raise ExecutorError(last_error or f"{provider} request failed")


class _BaseHTTPExecutor:
    def __init__(
        self,
        *,
        env_var: str,
        api_key: str | None = None,
        transport: Transport | None = None,
        tool_caller: ToolCaller | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
        sleep: SleepFn = time.sleep,
    ) -> None:
        self._env_var = env_var
        self._explicit_api_key = api_key
        self._transport: Transport = transport if transport is not None else _default_transport
        self._tool_caller: ToolCaller = (
            tool_caller if tool_caller is not None else _call_mcp_tool_inprocess
        )
        self.max_tool_rounds = int(max_tool_rounds)
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.backoff_base_s = float(backoff_base_s)
        self._sleep = sleep

    def _get_api_key(self) -> str:
        return _resolve_api_key(self._explicit_api_key, self._env_var)


class AnthropicMessagesExecutor(_BaseHTTPExecutor):
    """Executor for the Anthropic Messages API (``/v1/messages``) with live MCP tool loop."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        endpoint: str = DEFAULT_ANTHROPIC_ENDPOINT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        transport: Transport | None = None,
        tool_caller: ToolCaller | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
        sleep: SleepFn = time.sleep,
    ) -> None:
        super().__init__(
            env_var="ANTHROPIC_API_KEY",
            api_key=api_key,
            transport=transport,
            tool_caller=tool_caller,
            max_tool_rounds=max_tool_rounds,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            sleep=sleep,
        )
        self.endpoint = endpoint
        self.max_tokens = int(max_tokens)

    def __call__(
        self,
        model_id: str,
        ablation: str,
        prompt: str,
        temperature: float = 0.0,
    ) -> str:
        context = build_ablation_context(ablation)
        key = self._get_api_key()
        headers = {
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        }
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        tools_payload = (
            [
                {
                    "name": spec["name"],
                    "description": spec["description"],
                    "input_schema": spec["input_schema"],
                }
                for spec in _mcp_tool_schemas()
            ]
            if ablation != "bare"
            else None
        )

        for _round in range(max(1, self.max_tool_rounds + 1)):
            payload: dict[str, Any] = {
                "model": model_id,
                "max_tokens": self.max_tokens,
                "temperature": float(temperature),
                "messages": messages,
            }
            if context:
                payload["system"] = context
            if tools_payload:
                payload["tools"] = tools_payload

            data = _post_json_with_retry(
                provider="anthropic",
                url=self.endpoint,
                headers=headers,
                payload=payload,
                api_key=key,
                transport=self._transport,
                timeout_s=self.timeout_s,
                max_retries=self.max_retries,
                backoff_base_s=self.backoff_base_s,
                sleep=self._sleep,
            )
            blocks = data.get("content")
            if not isinstance(blocks, list):
                raise ExecutorError("anthropic response missing content list")

            tool_uses = [
                block
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "tool_use"
            ]
            if tools_payload and tool_uses and _round < self.max_tool_rounds:
                messages.append({"role": "assistant", "content": blocks})
                tool_results = []
                for call in tool_uses:
                    tool_name = str(call.get("name", ""))
                    tool_input = call.get("input")
                    args = tool_input if isinstance(tool_input, Mapping) else {}
                    output = self._tool_caller(tool_name, args)
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": str(call.get("id", "")),
                            "content": output,
                        }
                    )
                messages.append({"role": "user", "content": tool_results})
                continue

            texts = [
                block["text"]
                for block in blocks
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ]
            if not texts:
                raise ExecutorError("anthropic response contained no text blocks")
            return "\n".join(texts)

        raise ExecutorError("anthropic tool-call loop exceeded max_tool_rounds")


class GeminiGenerateContentExecutor(_BaseHTTPExecutor):
    """Executor for Gemini ``generateContent`` with header-only key and MCP tool loop."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        transport: Transport | None = None,
        tool_caller: ToolCaller | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
        sleep: SleepFn = time.sleep,
    ) -> None:
        super().__init__(
            env_var="GEMINI_API_KEY",
            api_key=api_key,
            transport=transport,
            tool_caller=tool_caller,
            max_tool_rounds=max_tool_rounds,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            sleep=sleep,
        )
        self.base_url = base_url.rstrip("/")

    def __call__(
        self,
        model_id: str,
        ablation: str,
        prompt: str,
        temperature: float = 0.0,
    ) -> str:
        context = build_ablation_context(ablation)
        key = self._get_api_key()
        safe_model = urllib.parse.quote(model_id, safe="")
        url = f"{self.base_url}/models/{safe_model}:generateContent"
        headers = {
            "content-type": "application/json",
            "x-goog-api-key": key,
        }
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": prompt}]}]
        tools_payload = (
            [
                {
                    "functionDeclarations": [
                        {
                            "name": spec["name"],
                            "description": spec["description"],
                            "parameters": _sanitize_gemini_schema(spec["input_schema"]),
                        }
                        for spec in _mcp_tool_schemas()
                    ]
                }
            ]
            if ablation != "bare"
            else None
        )

        for _round in range(max(1, self.max_tool_rounds + 1)):
            payload: dict[str, Any] = {
                "contents": contents,
                "generationConfig": {"temperature": float(temperature)},
            }
            if context:
                payload["systemInstruction"] = {"parts": [{"text": context}]}
            if tools_payload:
                payload["tools"] = tools_payload

            data = _post_json_with_retry(
                provider="gemini",
                url=url,
                headers=headers,
                payload=payload,
                api_key=key,
                transport=self._transport,
                timeout_s=self.timeout_s,
                max_retries=self.max_retries,
                backoff_base_s=self.backoff_base_s,
                sleep=self._sleep,
            )
            candidates = data.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise ExecutorError("gemini response missing candidates")
            first = candidates[0]
            content_obj = first.get("content") if isinstance(first, dict) else None
            if not isinstance(content_obj, dict):
                raise ExecutorError("gemini response malformed candidate")
            parts = content_obj.get("parts", [])
            if not isinstance(parts, list):
                raise ExecutorError("gemini response malformed parts")

            fn_calls = [
                part["functionCall"]
                for part in parts
                if isinstance(part, dict) and isinstance(part.get("functionCall"), dict)
            ]
            if tools_payload and fn_calls and _round < self.max_tool_rounds:
                contents.append(content_obj)
                fn_responses = []
                for call in fn_calls:
                    fn_name = str(call.get("name", ""))
                    raw_args = call.get("args")
                    args = raw_args if isinstance(raw_args, Mapping) else {}
                    output = self._tool_caller(fn_name, args)
                    try:
                        parsed_out: Any = json.loads(output)
                        resp_obj = (
                            parsed_out if isinstance(parsed_out, dict) else {"result": parsed_out}
                        )
                    except json.JSONDecodeError:
                        resp_obj = {"result": output}
                    fn_responses.append(
                        {"functionResponse": {"name": fn_name, "response": resp_obj}}
                    )
                contents.append({"role": "user", "parts": fn_responses})
                continue

            texts = [
                part["text"]
                for part in parts
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            if not texts:
                raise ExecutorError("gemini response contained no text parts")
            return "\n".join(texts)

        raise ExecutorError("gemini tool-call loop exceeded max_tool_rounds")


class OpenAIChatCompletionsExecutor(_BaseHTTPExecutor):
    """Executor for OpenAI-compatible ``/chat/completions`` with MCP tool loop."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        transport: Transport | None = None,
        tool_caller: ToolCaller | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
        sleep: SleepFn = time.sleep,
    ) -> None:
        super().__init__(
            env_var="OPENAI_API_KEY",
            api_key=api_key,
            transport=transport,
            tool_caller=tool_caller,
            max_tool_rounds=max_tool_rounds,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            sleep=sleep,
        )
        self.base_url = base_url.rstrip("/")

    def __call__(
        self,
        model_id: str,
        ablation: str,
        prompt: str,
        temperature: float = 0.0,
    ) -> str:
        context = build_ablation_context(ablation)
        key = self._get_api_key()
        url = f"{self.base_url}/chat/completions"
        headers = {
            "content-type": "application/json",
            "Authorization": f"Bearer {key}",
        }
        messages: list[dict[str, Any]] = []
        if context:
            messages.append({"role": "system", "content": context})
        messages.append({"role": "user", "content": prompt})
        tools_payload = (
            [
                {
                    "type": "function",
                    "function": {
                        "name": spec["name"],
                        "description": spec["description"],
                        "parameters": spec["input_schema"],
                    },
                }
                for spec in _mcp_tool_schemas()
            ]
            if ablation != "bare"
            else None
        )

        for _round in range(max(1, self.max_tool_rounds + 1)):
            payload: dict[str, Any] = {"model": model_id, "messages": messages}
            if not _O_SERIES_RE.match(model_id):
                # o-series reasoning models reject a non-default temperature (HTTP 400).
                payload["temperature"] = float(temperature)
            if tools_payload:
                payload["tools"] = tools_payload

            data = _post_json_with_retry(
                provider="openai",
                url=url,
                headers=headers,
                payload=payload,
                api_key=key,
                transport=self._transport,
                timeout_s=self.timeout_s,
                max_retries=self.max_retries,
                backoff_base_s=self.backoff_base_s,
                sleep=self._sleep,
            )
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ExecutorError("openai response missing choices")
            first_choice = choices[0]
            message = first_choice.get("message") if isinstance(first_choice, dict) else None
            if not isinstance(message, dict):
                raise ExecutorError("openai response malformed choice")

            tool_calls = message.get("tool_calls")
            if (
                tools_payload
                and isinstance(tool_calls, list)
                and tool_calls
                and _round < self.max_tool_rounds
            ):
                messages.append(message)
                for call in tool_calls:
                    if not isinstance(call, dict):
                        continue
                    fn_obj = call.get("function")
                    if not isinstance(fn_obj, dict):
                        continue
                    fn_name = str(fn_obj.get("name", ""))
                    raw_args = fn_obj.get("arguments", "{}")
                    try:
                        parsed_args = (
                            json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        )
                    except json.JSONDecodeError:
                        parsed_args = {}
                    args = parsed_args if isinstance(parsed_args, Mapping) else {}
                    output = self._tool_caller(fn_name, args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(call.get("id", "")),
                            "content": output,
                        }
                    )
                continue

            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                texts = [
                    part["text"]
                    for part in content
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                ]
                if texts:
                    return "\n".join(texts)
            raise ExecutorError("openai response contained no text content")

        raise ExecutorError("openai tool-call loop exceeded max_tool_rounds")


class CLIExecutor:
    """Subprocess executor delivering the prompt via stdin with ``shell=False``."""

    def __init__(
        self,
        argv_template: Sequence[str],
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        runner: SubprocessRunner | None = None,
    ) -> None:
        if not argv_template or not all(isinstance(tok, str) and tok for tok in argv_template):
            raise ValueError("argv_template must be a non-empty sequence of non-empty strings")
        self.argv_template = list(argv_template)
        self.timeout_s = float(timeout_s)
        self._runner: SubprocessRunner = runner if runner is not None else subprocess.run

    def __call__(
        self,
        model_id: str,
        ablation: str,
        prompt: str,
        temperature: float = 0.0,
    ) -> str:
        if not _SAFE_MODEL_ID_RE.match(model_id):
            raise ExecutorError("unsafe model_id for CLI executor")
        context = build_ablation_context(ablation)
        argv = [
            token.replace("{model_id}", model_id).replace("{ablation}", ablation)
            for token in self.argv_template
        ]
        stdin_payload = f"{context}\n\n{prompt}" if context else prompt
        return _run_cli_subprocess(
            self._runner,
            argv,
            stdin_payload=stdin_payload,
            timeout_s=self.timeout_s,
            cwd=None,
        )


_ACP_HOST_ENV_VARS = (
    "GEMINI_HOME",
    "AGY_CLI_FORCE_FILE_TOKEN_STORAGE",
    "AGY_ACP_FORCE_FILE_STORAGE",
    "ANTIGRAVITY_APP_DATA_DIR",
    "ANTIGRAVITY_LS_ADDRESS",
    "ANTIGRAVITY_CSRF_TOKEN",
    "ANTIGRAVITY_CONVERSATION_ID",
    "ANTIGRAVITY_ROOT_CONVERSATION_ID",
)


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
            timeout=10,
        )
    try:
        proc.kill()
    except OSError:
        pass


def _run_real_subprocess_unpiped(
    argv: list[str],
    *,
    stdin_payload: str | None,
    timeout_s: float,
    cwd: Path | str | None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``argv`` backed by temp files instead of pipes so Windows grandchildren cannot hang EOF."""
    with (
        tempfile.TemporaryFile(mode="w+b") as stdin_fh,
        tempfile.TemporaryFile(mode="w+b") as stdout_fh,
        tempfile.TemporaryFile(mode="w+b") as stderr_fh,
    ):
        if stdin_payload is not None:
            stdin_fh.write(stdin_payload.encode("utf-8"))
            stdin_fh.flush()
            stdin_fh.seek(0)
        proc = subprocess.Popen(
            argv,
            stdin=stdin_fh if stdin_payload is not None else subprocess.DEVNULL,
            stdout=stdout_fh,
            stderr=stderr_fh,
            shell=False,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
        )
        try:
            returncode = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise
        stdout_fh.seek(0)
        stderr_fh.seek(0)
        out_text = stdout_fh.read().decode("utf-8", errors="replace")
        err_text = stderr_fh.read().decode("utf-8", errors="replace")
        return subprocess.CompletedProcess(argv, returncode, stdout=out_text, stderr=err_text)


def _run_cli_subprocess(
    runner: SubprocessRunner,
    argv: list[str],
    *,
    stdin_payload: str | None,
    timeout_s: float,
    cwd: Path | str | None,
    env: dict[str, str] | None = None,
) -> str:
    try:
        if runner is subprocess.run:
            proc = _run_real_subprocess_unpiped(
                argv,
                stdin_payload=stdin_payload,
                timeout_s=timeout_s,
                cwd=cwd,
                env=env,
            )
        else:
            kwargs: dict[str, Any] = {
                "input": stdin_payload,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "capture_output": True,
                "shell=False": False,
            }
            kwargs.pop("shell=False", None)
            kwargs["shell"] = False
            kwargs["timeout"] = timeout_s
            kwargs["check"] = False
            if cwd is not None:
                kwargs["cwd"] = str(cwd)
            proc = runner(argv, **kwargs)
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as exc:
        raise ExecutorError(f"CLI executor failed to run: {exc}") from None
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip() or (proc.stdout or "").strip()
        for var in _SECRET_ENV_VARS:
            stderr = _redact_secret(stderr, os.environ.get(var, "").strip())
        if len(stderr) > _MAX_ERROR_SNIPPET:
            stderr = stderr[:_MAX_ERROR_SNIPPET] + "..."
        detail = f": {stderr}" if stderr else ""
        raise ExecutorError(f"CLI executor exited with code {proc.returncode}{detail}")
    return proc.stdout


def _resolve_workbench_python(repo_root: Path = _REPO_ROOT) -> str:
    """Locate the workbench virtualenv Python interpreter for stdio MCP server launches."""
    candidates = (
        repo_root / ".venv" / "Scripts" / "python.exe",
        repo_root / ".venv" / "bin" / "python",
    )
    for path in candidates:
        if path.is_file():
            return str(path)
    return sys.executable


def _build_stdio_mcp_config(repo_root: Path) -> dict[str, Any]:
    py_exe = _resolve_workbench_python(repo_root)
    return {
        "mcpServers": {
            "nanotox": {
                "command": py_exe,
                "args": ["-c", _MCP_LAUNCH_CODE, str(repo_root)],
            }
        }
    }


class SubscriptionCLIExecutor:
    """Subscription-authenticated CLI executor isolating ``bare``, ``mcp``, and ``mcp_skills``.

    Routes ``claude`` models to ``claude`` (Claude Code), ``gemini`` models to ``agy``
    (Antigravity CLI), and ``openai`` models to ``codex``. Every invocation executes inside a
    fresh empty temporary directory so the agent cannot read repository source or eval YAML
    files; ``mcp`` attaches only the stdio ``nanotox_workbench`` MCP server, and ``mcp_skills``
    adds the six ``SKILL.md`` guides without exceeding Windows Win32 command-line limits.
    """

    def __init__(
        self,
        allowlist: Sequence[dict[str, Any]],
        *,
        timeout_s: float = DEFAULT_SUBSCRIPTION_TIMEOUT_S,
        runner: SubprocessRunner | None = None,
        repo_root: Path | str = _REPO_ROOT,
        skills_dir: Path | str | None = None,
    ) -> None:
        self._family_by_model = {
            entry["id"]: str(entry["provider_family"]).lower()
            for entry in allowlist
            if entry.get("status") == "ga" and "id" in entry and "provider_family" in entry
        }
        self.timeout_s = float(timeout_s)
        self._runner: SubprocessRunner = runner if runner is not None else subprocess.run
        self._repo_root = Path(repo_root).resolve()
        self._skills_dir = (
            Path(skills_dir).resolve()
            if skills_dir is not None
            else (self._repo_root / "skills").resolve()
        )

    def __call__(
        self,
        model_id: str,
        ablation: str,
        prompt: str,
        temperature: float = 0.0,
    ) -> str:
        if ablation not in ABLATIONS:
            raise ValueError(f"unknown ablation: {ablation!r} (expected one of {ABLATIONS})")
        if not _SAFE_MODEL_ID_RE.match(model_id):
            raise ExecutorError("unsafe model_id for subscription CLI executor")
        family = self._family_by_model.get(model_id)
        if family is None:
            raise ValueError(f"model ID not in allowlist: {model_id!r}")

        tmp_dir = Path(tempfile.mkdtemp(prefix=f"nanotox_eval_{ablation}_"))
        try:
            if family in ("claude", "anthropic"):
                return self._invoke_claude(tmp_dir, model_id, ablation, prompt)
            if family in ("gemini", "google"):
                return self._invoke_agy(tmp_dir, model_id, ablation, prompt)
            if family == "openai":
                return self._invoke_codex(tmp_dir, model_id, ablation, prompt)
            raise ValueError(f"unsupported provider_family: {family!r}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _invoke_claude(self, tmp_dir: Path, model_id: str, ablation: str, prompt: str) -> str:
        argv = [
            "claude",
            "-p",
            "--model",
            model_id,
            "--output-format",
            "text",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--tools=",
        ]
        stdin_payload = prompt
        if ablation in ("mcp", "mcp_skills"):
            mcp_cfg_path = tmp_dir / "mcp_config.json"
            mcp_cfg_path.write_text(
                json.dumps(_build_stdio_mcp_config(self._repo_root), indent=2),
                encoding="utf-8",
            )
            argv.extend(
                [
                    "--mcp-config",
                    str(mcp_cfg_path),
                    "--permission-mode",
                    "bypassPermissions",
                ]
            )
        if ablation == "mcp_skills":
            skills_text = _load_skills_text(self._skills_dir)
            stdin_payload = (
                f"Domain SKILL.md reference guides:\n\n{skills_text}\n\n---\n\nTask:\n{prompt}"
            )
        return _run_cli_subprocess(
            self._runner,
            argv,
            stdin_payload=stdin_payload,
            timeout_s=self.timeout_s,
            cwd=tmp_dir,
        )

    def _invoke_agy(self, tmp_dir: Path, model_id: str, ablation: str, prompt: str) -> str:
        log_path = tmp_dir / "agy_eval.log"
        argv = [
            "agy",
            "--model",
            model_id,
            "--output-format",
            "text",
            "--no-server",
            "--new-project",
            "--disable-slash-commands",
            "--log-file",
            str(log_path),
        ]
        if ablation == "bare":
            (tmp_dir / "AGENTS.md").write_text(
                "# Evaluation Isolation Rules (Bare Mode)\n"
                "- Do NOT call any tools, terminal commands, file readers, or web searches.\n"
                "- Answer strictly from your own knowledge and return ONLY the requested JSON object.\n",
                encoding="utf-8",
            )
            argv.extend(["--mode", "plan", f"-p={prompt}"])
        else:
            plugin_dir = tmp_dir / ".agents" / "plugins" / "nanotox"
            plugin_dir.mkdir(parents=True, exist_ok=True)
            (plugin_dir / "plugin.json").write_text(
                json.dumps({"name": "nanotox"}, indent=2),
                encoding="utf-8",
            )
            (plugin_dir / "mcp_config.json").write_text(
                json.dumps(_build_stdio_mcp_config(self._repo_root), indent=2),
                encoding="utf-8",
            )
            rules_lines = [
                "# Evaluation Isolation Rules",
                "- Use ONLY the `nanotox` MCP server tools to compute exact scientific quantities and checks.",
                "- Do NOT execute shell/terminal commands, web searches, or read files outside this temporary directory.",
                "- Return ONLY the requested JSON object in your final response.",
            ]
            if ablation == "mcp_skills":
                skills_text = _load_skills_text(self._skills_dir)
                for src_skill in sorted(self._skills_dir.glob("*/SKILL.md")):
                    dest_dir = plugin_dir / "skills" / src_skill.parent.name
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src_skill, dest_dir / "SKILL.md")
                rules_lines.extend(["", "# Domain SKILL.md Reference Guides", "", skills_text])
            (tmp_dir / "AGENTS.md").write_text("\n".join(rules_lines) + "\n", encoding="utf-8")
            argv.extend(
                [
                    "--mode",
                    "auto",
                    "--dangerously-skip-permissions",
                    f"-p={prompt}",
                ]
            )
        clean_env = {k: v for k, v in os.environ.items() if k not in _ACP_HOST_ENV_VARS}
        return _run_cli_subprocess(
            self._runner,
            argv,
            stdin_payload=None,
            timeout_s=self.timeout_s,
            cwd=tmp_dir,
            env=clean_env,
        )

    def _invoke_codex(self, tmp_dir: Path, model_id: str, ablation: str, prompt: str) -> str:
        argv = [
            "codex",
            "exec",
            "-m",
            model_id,
            "--skip-git-repo-check",
            "-s",
            "read-only",
        ]
        stdin_payload = prompt
        if ablation in ("mcp", "mcp_skills"):
            py_exe = _resolve_workbench_python(self._repo_root)
            args_json = json.dumps(["-c", _MCP_LAUNCH_CODE, str(self._repo_root)])
            argv.extend(
                [
                    "-c",
                    f"mcp_servers.nanotox.command={json.dumps(py_exe)}",
                    "-c",
                    f"mcp_servers.nanotox.args={args_json}",
                ]
            )
        if ablation == "mcp_skills":
            skills_text = _load_skills_text(self._skills_dir)
            stdin_payload = (
                f"Domain SKILL.md reference guides:\n\n{skills_text}\n\n---\n\nTask:\n{prompt}"
            )
        argv.append("-")
        return _run_cli_subprocess(
            self._runner,
            argv,
            stdin_payload=stdin_payload,
            timeout_s=self.timeout_s,
            cwd=tmp_dir,
        )


def build_subscription_executor(
    allowlist: Sequence[dict[str, Any]],
    *,
    timeout_s: float = DEFAULT_SUBSCRIPTION_TIMEOUT_S,
    runner: SubprocessRunner | None = None,
    repo_root: Path | str = _REPO_ROOT,
    skills_dir: Path | str | None = None,
) -> Callable[[str, str, str, float], str]:
    """Build a subscription-CLI executor routing Claude to ``claude`` and Gemini to ``agy``."""
    return SubscriptionCLIExecutor(
        allowlist,
        timeout_s=timeout_s,
        runner=runner,
        repo_root=repo_root,
        skills_dir=skills_dir,
    )


def build_live_executor(
    allowlist: Sequence[dict[str, Any]],
    *,
    transport: Transport | None = None,
    tool_caller: ToolCaller | None = None,
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
    sleep: SleepFn = time.sleep,
) -> Callable[[str, str, str, float], str]:
    """Build a routing executor for GA allowlisted models keyed by ``provider_family``."""
    family_by_model = {
        entry["id"]: str(entry["provider_family"]).lower()
        for entry in allowlist
        if entry.get("status") == "ga" and "id" in entry and "provider_family" in entry
    }
    cache: dict[str, Callable[[str, str, str, float], str]] = {}

    def _get_provider_executor(family: str) -> Callable[[str, str, str, float], str]:
        if family in cache:
            return cache[family]
        kwargs: dict[str, Any] = {
            "transport": transport,
            "tool_caller": tool_caller,
            "max_tool_rounds": max_tool_rounds,
            "timeout_s": timeout_s,
            "max_retries": max_retries,
            "backoff_base_s": backoff_base_s,
            "sleep": sleep,
        }
        executor: Callable[[str, str, str, float], str]
        if family in ("claude", "anthropic"):
            executor = AnthropicMessagesExecutor(**kwargs)
        elif family in ("gemini", "google"):
            executor = GeminiGenerateContentExecutor(**kwargs)
        elif family == "openai":
            executor = OpenAIChatCompletionsExecutor(**kwargs)
        else:
            raise ValueError(f"unsupported provider_family: {family!r}")
        cache[family] = executor
        return executor

    def _route(
        model_id: str,
        ablation: str,
        prompt: str,
        temperature: float = 0.0,
    ) -> str:
        family = family_by_model.get(model_id)
        if family is None:
            raise ValueError(f"model ID not in allowlist: {model_id!r}")
        return _get_provider_executor(family)(model_id, ablation, prompt, temperature)

    return _route
