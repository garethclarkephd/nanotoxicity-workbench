"""Time a cold MCP stdio handshake against the real server.

Spawns ``python -m nanotox_workbench.mcp_server`` as a client would, performs the
JSON-RPC ``initialize`` handshake and a ``tools/list`` call, and prints one JSON
object with the elapsed times and the tool names actually offered over the wire.

    uv run python scripts/review/mcp_cold_start.py
    uv run python scripts/review/mcp_cold_start.py --repeat 3
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROTOCOL_VERSION = "2024-11-05"


def _send(proc: subprocess.Popen, payload: dict) -> None:
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()


def _read_response(proc: subprocess.Popen, want_id: int, deadline: float) -> dict | None:
    """Read line-delimited JSON until the response with ``want_id`` arrives."""
    assert proc.stdout is not None
    while time.perf_counter() < deadline:
        line = proc.stdout.readline()
        if not line:
            return None
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("id") == want_id:
            return message
    return None


def _venv_python(repo: Path) -> Path | None:
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        candidate = repo / rel
        if candidate.is_file():
            return candidate
    return None


def measure(repo: Path, *, timeout: float = 60.0) -> dict:
    vp = _venv_python(repo)
    env = dict(os.environ)
    if vp is not None:
        argv = [str(vp), "-m", "nanotox_workbench.mcp_server"]
        env["VIRTUAL_ENV"] = str(vp.parent.parent)
        env["PATH"] = str(vp.parent) + os.pathsep + env.get("PATH", "")
    elif shutil.which("uv"):
        argv = ["uv", "run", "python", "-m", "nanotox_workbench.mcp_server"]
    else:
        argv = [sys.executable, "-m", "nanotox_workbench.mcp_server"]
    started = time.perf_counter()
    proc = subprocess.Popen(
        argv,
        cwd=repo,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    result: dict = {
        "command": " ".join(argv),
        "initialize_s": float("nan"),
        "tools_list_s": float("nan"),
        "n_tools": 0,
        "tools": [],
        "error": None,
    }
    try:
        _send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "review-checklist", "version": "0"},
                },
            },
        )
        response = _read_response(proc, 1, started + timeout)
        result["initialize_s"] = time.perf_counter() - started
        if response is None:
            result["error"] = "no initialize response before the timeout"
            return result
        if "error" in response:
            result["error"] = f"initialize returned an error: {response['error']}"
            return result

        _send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        _send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        listing = _read_response(proc, 2, started + timeout)
        result["tools_list_s"] = time.perf_counter() - started
        if listing is None:
            result["error"] = "no tools/list response before the timeout"
            return result
        tools = (listing.get("result") or {}).get("tools", [])
        result["tools"] = sorted(tool.get("name", "?") for tool in tools)
        result["n_tools"] = len(tools)
        return result
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.terminate()
            proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
        stderr = ""
        if proc.stderr:
            try:
                stderr = proc.stderr.read() or ""
            except (OSError, ValueError):
                stderr = ""
        if stderr.strip() and result.get("error") is None and result["n_tools"] == 0:
            result["error"] = stderr.strip().splitlines()[-1][:300]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--repeat", type=int, default=1, help="measure N cold starts")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args(argv)

    runs = [measure(args.repo, timeout=args.timeout) for _ in range(max(1, args.repeat))]
    best = min(runs, key=lambda r: r["initialize_s"])
    payload = dict(best)
    if len(runs) > 1:
        payload["all_initialize_s"] = [round(r["initialize_s"], 3) for r in runs]
    print(json.dumps(payload, default=str))
    return 0 if not best.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
