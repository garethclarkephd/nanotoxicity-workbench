"""Offline-testable HTTP and CLI executors for the eval runner.

Uses only the Python standard library at import time. The ``mcp`` and
``mcp_skills`` ablation contexts lazily inspect the lightweight MCP server
registration without importing heavy scientific dependencies.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]
SleepFn = Callable[[float], None]
SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]

ABLATIONS: tuple[str, ...] = ("bare", "mcp", "mcp_skills")
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
DEFAULT_ANTHROPIC_ENDPOINT = "https://api.anthropic.com/v1/messages"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_BASE_S = 0.5
_MAX_ERROR_SNIPPET = 300
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_SKILLS_DIR = _REPO_ROOT / "skills"


_O_SERIES_RE = re.compile(r"^o\d")
_SAFE_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SECRET_ENV_VARS = ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")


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


def _list_mcp_tools() -> list[Any]:
    from nanotox_workbench.mcp_server import build_server

    server = build_server()

    async def _fetch() -> list[Any]:
        return list(await server.list_tools())

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_fetch())

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _fetch()).result()


def _build_mcp_catalog_text() -> str:
    tools = _list_mcp_tools()
    catalog = [
        {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": list((tool.input_schema or {}).get("properties", {}).keys()),
            "required": list((tool.input_schema or {}).get("required", ())),
        }
        for tool in sorted(tools, key=lambda item: item.name)
    ]
    return "Available MCP tools (read-only catalog JSON):\n" + json.dumps(catalog, indent=2)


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
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
        sleep: SleepFn = time.sleep,
    ) -> None:
        self._env_var = env_var
        self._explicit_api_key = api_key
        self._transport: Transport = transport if transport is not None else _default_transport
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.backoff_base_s = float(backoff_base_s)
        self._sleep = sleep

    def _get_api_key(self) -> str:
        return _resolve_api_key(self._explicit_api_key, self._env_var)


class AnthropicMessagesExecutor(_BaseHTTPExecutor):
    """Executor for the Anthropic Messages API (``/v1/messages``)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        endpoint: str = DEFAULT_ANTHROPIC_ENDPOINT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        transport: Transport | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
        sleep: SleepFn = time.sleep,
    ) -> None:
        super().__init__(
            env_var="ANTHROPIC_API_KEY",
            api_key=api_key,
            transport=transport,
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
        payload: dict[str, Any] = {
            "model": model_id,
            "max_tokens": self.max_tokens,
            "temperature": float(temperature),
            "messages": [{"role": "user", "content": prompt}],
        }
        if context:
            payload["system"] = context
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


class GeminiGenerateContentExecutor(_BaseHTTPExecutor):
    """Executor for the Gemini ``generateContent`` API with key in header only."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        transport: Transport | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
        sleep: SleepFn = time.sleep,
    ) -> None:
        super().__init__(
            env_var="GEMINI_API_KEY",
            api_key=api_key,
            transport=transport,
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
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": float(temperature)},
        }
        if context:
            payload["systemInstruction"] = {"parts": [{"text": context}]}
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
        texts = [
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        if not texts:
            raise ExecutorError("gemini response contained no text parts")
        return "\n".join(texts)


class OpenAIChatCompletionsExecutor(_BaseHTTPExecutor):
    """Executor for OpenAI-compatible ``/chat/completions`` endpoints."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        transport: Transport | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
        sleep: SleepFn = time.sleep,
    ) -> None:
        super().__init__(
            env_var="OPENAI_API_KEY",
            api_key=api_key,
            transport=transport,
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
        messages: list[dict[str, str]] = []
        if context:
            messages.append({"role": "system", "content": context})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {"model": model_id, "messages": messages}
        if not _O_SERIES_RE.match(model_id):
            # o-series reasoning models reject a non-default temperature (HTTP 400).
            payload["temperature"] = float(temperature)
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
        try:
            proc = self._runner(
                argv,
                input=stdin_payload,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                shell=False,
                timeout=self.timeout_s,
                check=False,
            )
        except (OSError, UnicodeError, subprocess.TimeoutExpired) as exc:
            raise ExecutorError(f"CLI executor failed to run: {exc}") from None
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            for var in _SECRET_ENV_VARS:
                stderr = _redact_secret(stderr, os.environ.get(var, "").strip())
            if len(stderr) > _MAX_ERROR_SNIPPET:
                stderr = stderr[:_MAX_ERROR_SNIPPET] + "..."
            detail = f": {stderr}" if stderr else ""
            raise ExecutorError(f"CLI executor exited with code {proc.returncode}{detail}")
        return proc.stdout


def build_live_executor(
    allowlist: Sequence[dict[str, Any]],
    *,
    transport: Transport | None = None,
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
