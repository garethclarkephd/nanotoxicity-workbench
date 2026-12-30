"""Section 1 and 6 checks: the install smoke run and the CI gates.

The lint and hygiene checks reproduce locally exactly what CI runs, including the
inline hygiene scan, which is extracted from the workflow rather than reimplemented
so the two cannot drift apart.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

from _harness import (
    FAIL,
    INFO,
    PASS,
    WARN,
    Context,
    Result,
    check,
    have,
    head,
    run,
    tail,
    venv_env,
    venv_python,
    venv_script,
)

S1 = "1. First contact"
S6 = "6. CI and tooling"

WORKFLOW = ".github/workflows/ci.yml"


def _venv_cmd(ctx: Context, argv: list[str]) -> list[str]:
    exe = venv_script(ctx.repo, argv[0])
    if exe is not None:
        return [str(exe), *argv[1:]]
    if have("uv"):
        return ["uv", "run", *argv]
    return argv


# --------------------------------------------------------------------------
# Section 1 — first contact
# --------------------------------------------------------------------------


@check("1.1", S1, "doctor passes and --json is machine-readable")
def doctor_json(ctx: Context) -> Result:
    rc, out, err = run(
        _venv_cmd(ctx, ["nanotox", "doctor", "--json"]),
        cwd=ctx.repo,
        timeout=900,
        env=venv_env(ctx.repo),
    )
    if rc == -2:
        return Result(INFO, "nanotox not installed; run scripts/review/clean_clone.ps1 first")
    line = next((ln for ln in out.splitlines() if ln.strip().startswith("{")), "")
    if not line:
        return Result(FAIL, f"no JSON on stdout (exit {rc})").with_evidence(*tail(out + err, 10))
    try:
        payload = json.loads(line)
    except json.JSONDecodeError as exc:
        return Result(FAIL, f"stdout is not valid JSON: {exc}").with_evidence(line[:300])
    checks = payload.get("checks", [])
    evidence = [f"{c.get('name')}: {c.get('status')} — {c.get('detail')}" for c in checks]
    evidence.append(f"top-level status: {payload.get('status')}  exit code: {rc}")
    failed = [c for c in checks if c.get("status") != "pass"]
    if rc != 0 or payload.get("status") != "pass" or failed:
        return Result(FAIL, f"{len(failed)} check(s) failed").with_evidence(*evidence)
    if len(checks) < 5:
        return Result(WARN, f"only {len(checks)} checks ran").with_evidence(*evidence)
    return Result(PASS, f"{len(checks)} checks pass").with_evidence(*evidence)


@check("1.2", S1, "MCP stdio handshake and tools/list return inside a client timeout")
def mcp_cold_start(ctx: Context) -> Result:
    script = ctx.path("scripts/review/mcp_cold_start.py")
    if not script.is_file():
        return Result(FAIL, "scripts/review/mcp_cold_start.py is missing")
    py = venv_python(ctx.repo) or Path(sys.executable)
    rc, out, err = run(
        [str(py), str(script), "--repo", str(ctx.repo)],
        cwd=ctx.repo,
        timeout=600,
        env=venv_env(ctx.repo),
    )
    line = next((ln for ln in out.splitlines() if ln.strip().startswith("{")), "")
    if not line:
        return Result(FAIL, f"no timing payload (exit {rc})").with_evidence(*tail(out + err, 12))
    data = json.loads(line)
    evidence = [
        f"spawn → initialize response: {data['initialize_s']:.2f} s",
        f"spawn → tools/list response: {data['tools_list_s']:.2f} s",
        f"tools returned: {data['n_tools']}",
    ]
    if data.get("error"):
        return Result(FAIL, data["error"]).with_evidence(*evidence)
    if data["n_tools"] != 10:
        return Result(FAIL, f"{data['n_tools']} tools over the wire, expected 10").with_evidence(
            *evidence
        )
    if data["initialize_s"] > 10:
        return Result(
            FAIL,
            f"initialize took {data['initialize_s']:.1f} s — past the 10 s client timeout the "
            "docs claim to stay under",
        ).with_evidence(*evidence)
    if data["initialize_s"] > 5:
        return Result(WARN, "handshake is slow but inside the timeout").with_evidence(*evidence)
    return Result(PASS, f"handshake in {data['initialize_s']:.2f} s").with_evidence(*evidence)


@check("1.3", S1, "Tutorial 01 exports to HTML the way CI does", needs=("slow",))
def tutorial_export(ctx: Context) -> Result:
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "01.html"
        rc, out, err = run(
            _venv_cmd(
                ctx,
                [
                    "marimo",
                    "export",
                    "html",
                    "tutorials/01_core_shell_sterics.py",
                    "-o",
                    str(target),
                ],
            ),
            cwd=ctx.repo,
            timeout=1800,
            env=venv_env(ctx.repo),
        )
        size = target.stat().st_size if target.is_file() else 0
    evidence = [f"exit {rc}", f"html bytes: {size}"] + tail(out + err, 8)
    if rc != 0 or size == 0:
        return Result(FAIL, "export failed").with_evidence(*evidence)
    return Result(PASS, f"exported {size // 1024} KiB").with_evidence(*evidence)


# --------------------------------------------------------------------------
# Section 6 — CI and tooling
# --------------------------------------------------------------------------


@check("6.1", S6, "ruff check is clean")
def ruff_check(ctx: Context) -> Result:
    rc, out, err = run(
        _venv_cmd(ctx, ["ruff", "check", "."]),
        cwd=ctx.repo,
        timeout=600,
        env=venv_env(ctx.repo),
    )
    if rc == -2:
        return Result(INFO, "ruff not available; run under uv")
    if rc != 0:
        return Result(FAIL, "lint failures").with_evidence(*head(out + err, 20))
    return Result(PASS, (out.strip().splitlines() or ["clean"])[-1])


@check("6.2", S6, "ruff format --check is clean")
def ruff_format(ctx: Context) -> Result:
    rc, out, err = run(
        _venv_cmd(ctx, ["ruff", "format", "--check", "."]),
        cwd=ctx.repo,
        timeout=600,
        env=venv_env(ctx.repo),
    )
    if rc == -2:
        return Result(INFO, "ruff not available; run under uv")
    if rc != 0:
        return Result(FAIL, "files would be reformatted").with_evidence(*head(out + err, 20))
    return Result(PASS, (out.strip().splitlines() or ["clean"])[-1])


@check("6.3", S6, "The CI hygiene scan passes when run locally, verbatim")
def hygiene_scan(ctx: Context) -> Result:
    workflow = ctx.read(WORKFLOW)
    match = re.search(r"<<'PY'\n(.*?)\n\s*PY\b", workflow, re.DOTALL)
    if not match:
        return Result(FAIL, "could not find the inline hygiene script in the workflow")
    body = match.group(1)
    dedented = "\n".join(
        line[10:] if line.startswith(" " * 10) else line.lstrip() for line in body.splitlines()
    )
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "hygiene.py"
        script.write_text(dedented, encoding="utf-8")
        py = venv_python(ctx.repo) or Path(sys.executable)
        rc, out, err = run(
            [str(py), str(script)], cwd=ctx.repo, timeout=600, env=venv_env(ctx.repo)
        )
    evidence = tail(out + err, 15)
    if rc != 0:
        return Result(FAIL, f"hygiene scan exited {rc}").with_evidence(*evidence)
    return Result(PASS, (out.strip().splitlines() or ["ok"])[-1]).with_evidence(
        "scan extracted from the workflow, so local and CI behaviour cannot diverge"
    )


@check("6.4", S6, "The workflow gates everything the review relies on, on both platforms")
def workflow_gates(ctx: Context) -> Result:
    workflow = ctx.read(WORKFLOW)
    expected = {
        "ruff check": r"ruff check",
        "ruff format": r"ruff format",
        "doctor": r"nanotox doctor",
        "pytest": r"pytest",
        "tutorial export": r"marimo export",
        "hygiene scan": r"hygiene",
    }
    missing = [name for name, pat in expected.items() if not re.search(pat, workflow)]
    oses = re.findall(r"(windows-latest|ubuntu-latest|macos-latest)", workflow)
    escape_hatch = re.search(r"exit code 5|no tests collected", workflow)
    evidence = [
        f"runner OSes: {sorted(set(oses)) or 'none'}",
        f"missing steps: {missing or 'none'}",
        f"pytest escape hatch present: {bool(escape_hatch)}",
    ]
    if missing:
        return Result(FAIL, f"workflow does not run: {', '.join(missing)}").with_evidence(*evidence)
    if escape_hatch:
        return Result(
            FAIL, "the 'no tests collected' tolerance is still in the workflow"
        ).with_evidence(*evidence)
    if len(set(oses)) < 2:
        return Result(WARN, "only one runner OS").with_evidence(*evidence)
    return Result(PASS, "all gates present on both platforms").with_evidence(*evidence)


@check("6.5", S6, "Static typing, coverage and line-ending policy are decided")
def tooling_gaps(ctx: Context) -> Result:
    pyproject = ctx.read("pyproject.toml")
    workflow = ctx.read(WORKFLOW)
    tracked = set(ctx.tracked())
    gaps = []
    if not re.search(r"\b(?:mypy|pyright|ty)\b", pyproject + workflow):
        gaps.append("no type checker configured or run, in a Pydantic-heavy codebase")
    if not re.search(r"cov|coverage", pyproject + workflow):
        gaps.append("no coverage measurement or gate")
    if ".gitattributes" not in tracked:
        gaps.append("no .gitattributes, so line endings churn between Windows and Linux clones")
    if "uv.lock" not in tracked:
        gaps.append("uv.lock is not committed, so CI and local installs can diverge")
    line_length = re.search(r"line-length\s*=\s*(\d+)", pyproject)
    evidence = [
        f"tracked uv.lock: {'uv.lock' in tracked}",
        f"ruff line-length: {line_length.group(1) if line_length else 'not set'}",
    ]
    if gaps:
        return Result(
            INFO,
            f"{len(gaps)} deliberate-or-not gap(s); decide each before v1.0",
        ).with_evidence(*evidence, *gaps)
    return Result(PASS, "typing, coverage, lockfile and line endings all handled").with_evidence(
        *evidence
    )


@check("6.6", S6, "The lockfile matches pyproject.toml")
def lock_in_sync(ctx: Context) -> Result:
    if not have("uv"):
        return Result(INFO, "uv not on PATH")
    rc, out, err = run(["uv", "lock", "--check"], cwd=ctx.repo, timeout=600)
    if rc != 0:
        return Result(FAIL, "uv.lock is out of date with pyproject.toml").with_evidence(
            *tail(out + err, 10)
        )
    return Result(PASS, "lockfile up to date")


@check("6.7", S6, "CI is actually green on the pushed head", needs=("network",))
def ci_status(ctx: Context) -> Result:
    if not have("gh"):
        return Result(INFO, "gh CLI not available; check the Actions tab by hand")
    head_sha = ctx.git("rev-parse", "HEAD").strip()
    rc, out, err = run(
        [
            "gh",
            "run",
            "list",
            "--limit",
            "5",
            "--json",
            "headSha,conclusion,status,displayTitle,workflowName",
        ],
        cwd=ctx.repo,
        timeout=300,
    )
    if rc != 0:
        return Result(
            INFO, "could not query GitHub (no remote, or not authenticated)"
        ).with_evidence(*tail(err, 6))
    runs = json.loads(out or "[]")
    evidence = [
        f"{r.get('workflowName')}: {r.get('status')}/{r.get('conclusion')} "
        f"{r.get('headSha', '')[:8]} {r.get('displayTitle', '')[:60]}"
        for r in runs
    ]
    mine = [r for r in runs if r.get("headSha") == head_sha]
    if not mine:
        return Result(
            WARN, f"no CI run for the local head {head_sha[:8]} — push before trusting the gates"
        ).with_evidence(*evidence)
    bad = [r for r in mine if r.get("conclusion") not in (None, "success")]
    if bad:
        return Result(FAIL, "CI is not green on this commit").with_evidence(*evidence)
    return Result(PASS, "CI green on the local head").with_evidence(*evidence)
