"""Shared plumbing for the reviewer checklist scripts.

Checks register themselves with :func:`check` and return a :class:`Result`. The
runner in ``review.py`` selects them by id or section, executes them in order and
renders a Markdown report whose checkboxes mirror the reviewer checklist.

Standard library only: the section 0, 2, 6, 7 and 8 checks must run with a bare
``py`` interpreter before ``uv sync`` has ever been attempted.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"
INFO = "INFO"
SKIP = "SKIP"

#: Statuses that count as a satisfied checklist item (rendered as a ticked box).
SATISFIED = frozenset({PASS, SKIP})

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Result:
    """Outcome of a single check."""

    status: str
    detail: str = ""
    evidence: list[str] = field(default_factory=list)

    def with_evidence(self, *lines: str) -> Result:
        self.evidence.extend(lines)
        return self


@dataclass
class Check:
    """A registered checklist item."""

    id: str
    section: str
    title: str
    func: Callable[[Context], Result]
    needs: tuple[str, ...] = ()
    manual: bool = False

    @property
    def sort_key(self) -> tuple[int, int]:
        major, _, minor = self.id.partition(".")
        return (int(major), int(minor or 0))


@dataclass
class Context:
    """Runtime options handed to every check."""

    repo: Path = REPO_ROOT
    network: bool = False
    slow: bool = False
    clone_dir: Path | None = None

    def path(self, *parts: str) -> Path:
        return self.repo.joinpath(*parts)

    def read(self, *parts: str) -> str:
        """Read a repo file as text, tolerating mixed line endings."""
        return self.path(*parts).read_text(encoding="utf-8", errors="replace")

    def git(self, *args: str) -> str:
        """Run git in the repo and return stdout (empty string on failure)."""
        proc = subprocess.run(
            ["git", *args],
            cwd=self.repo,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return proc.stdout if proc.returncode == 0 else ""

    def tracked(self) -> list[str]:
        out = self.git("ls-files", "-z")
        return [p.replace("\\", "/") for p in out.split("\0") if p]


_REGISTRY: list[Check] = []


def check(
    check_id: str,
    section: str,
    title: str,
    *,
    needs: Sequence[str] = (),
    manual: bool = False,
) -> Callable[[Callable[[Context], Result]], Callable[[Context], Result]]:
    """Register a check function under ``check_id``."""

    def decorator(func: Callable[[Context], Result]) -> Callable[[Context], Result]:
        _REGISTRY.append(
            Check(
                id=check_id,
                section=section,
                title=title,
                func=func,
                needs=tuple(needs),
                manual=manual,
            )
        )
        return func

    return decorator


def registry() -> list[Check]:
    return sorted(_REGISTRY, key=lambda c: c.sort_key)


# --------------------------------------------------------------------------
# helpers shared by several check modules
# --------------------------------------------------------------------------


def run(
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout: int = 900,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run a command, returning (returncode, stdout, stderr). -1 on timeout."""
    try:
        proc = subprocess.run(
            list(argv),
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            check=False,
        )
    except FileNotFoundError:
        return (-2, "", f"command not found: {argv[0]}")
    except subprocess.TimeoutExpired:
        return (-1, "", f"timed out after {timeout}s")
    return (proc.returncode, proc.stdout or "", proc.stderr or "")


def have(tool: str) -> bool:
    return shutil.which(tool) is not None


def venv_python(repo: Path = REPO_ROOT) -> Path | None:
    """Return the repository virtualenv Python interpreter if present."""
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        candidate = repo / rel
        if candidate.is_file():
            return candidate
    return None


def venv_script(repo: Path, name: str) -> Path | None:
    """Return a console script inside ``repo/.venv`` if present."""
    for rel in (f".venv/Scripts/{name}.exe", f".venv/bin/{name}"):
        candidate = repo / rel
        if candidate.is_file():
            return candidate
    return None


def venv_env(repo: Path) -> dict[str, str]:
    """Return an environment dictionary with ``repo/.venv`` placed first on ``PATH``."""
    env = dict(os.environ)
    vp = venv_python(repo)
    if vp is not None:
        bin_dir = str(vp.parent)
        env["VIRTUAL_ENV"] = str(vp.parent.parent)
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    return env


def reexec_in_venv(repo: Path = REPO_ROOT, script_argv: Sequence[str] | None = None) -> int | None:
    """If running outside ``repo/.venv`` while ``.venv`` exists, re-run inside ``.venv``."""
    if os.environ.get("NANOTOX_IN_VENV_REEXEC") == "1":
        return None
    vp = venv_python(repo)
    if vp is None:
        return None
    try:
        in_target_venv = Path(sys.prefix).resolve() == vp.parent.parent.resolve()
    except OSError:
        in_target_venv = False
    if in_target_venv:
        return None
    env = venv_env(repo)
    env["NANOTOX_IN_VENV_REEXEC"] = "1"
    args = list(script_argv) if script_argv is not None else sys.argv
    proc = subprocess.run([str(vp), *args], env=env, check=False)
    return proc.returncode


def python_snippet(code: str, *, cwd: Path, timeout: int = 300) -> tuple[int, str, str]:
    """Run a Python snippet inside ``cwd/.venv`` when present (else current interpreter)."""
    vp = venv_python(cwd) or Path(sys.executable)
    return run([str(vp), "-c", code], cwd=cwd, timeout=timeout, env=venv_env(cwd))


def tail(text: str, limit: int = 12) -> list[str]:
    lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-limit:]


def head(text: str, limit: int = 12) -> list[str]:
    lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[:limit]


def relative_links(markdown: str) -> list[str]:
    """Extract relative link and image targets from Markdown and inline HTML."""
    targets: list[str] = []
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", markdown):
        targets.append(match.group(1))
    for match in re.finditer(r"""(?:src|srcset|href)=["']([^"']+)["']""", markdown):
        targets.append(match.group(1))
    out = []
    for raw in targets:
        target = raw.split(" ")[0].split("#")[0].strip()
        if not target or "://" in target or target.startswith(("mailto:", "data:", "#")):
            continue
        # Markdown link syntax collides with chemistry: `[cyclic RGD](C1CC(=O)N...)` is a
        # SMILES string in a table cell, not a link. Keep only path-shaped targets.
        if any(ch in target for ch in "()=@+[]"):
            continue
        if "/" not in target and not re.search(r"\.[A-Za-z0-9]{2,5}$", target):
            continue
        out.append(target)
    return out


def yaml_documents(text: str) -> object:
    """Parse YAML with PyYAML when available, else a narrow manifest-only fallback."""
    try:
        import yaml
    except ImportError:
        return None
    return yaml.safe_load(text)


def count_yaml_list_items(text: str, key: str) -> int:
    """Count top-level ``- `` entries under ``key:`` without a YAML parser."""
    lines = text.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.rstrip() == f"{key}:")
    except StopIteration:
        return 0
    indent: int | None = None
    count = 0
    for line in lines[start + 1 :]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        current = len(line) - len(line.lstrip())
        if indent is None and line.lstrip().startswith("- "):
            indent = current
        if current == 0 and not line.lstrip().startswith("- "):
            break
        if indent is not None and current == indent and line.lstrip().startswith("- "):
            count += 1
    return count


# --------------------------------------------------------------------------
# execution and reporting
# --------------------------------------------------------------------------


def execute(checks: Iterable[Check], ctx: Context) -> list[tuple[Check, Result, float]]:
    rows: list[tuple[Check, Result, float]] = []
    for item in checks:
        if "network" in item.needs and not ctx.network:
            rows.append((item, Result(SKIP, "needs --network"), 0.0))
            continue
        if "slow" in item.needs and not ctx.slow:
            rows.append((item, Result(SKIP, "needs --slow"), 0.0))
            continue
        started = time.perf_counter()
        print(f"  {item.id} {item.title} ...", end="", flush=True, file=sys.stderr)
        try:
            result = item.func(ctx)
        except Exception as exc:  # noqa: BLE001 - a broken check must not abort the review
            result = Result(FAIL, f"check raised {type(exc).__name__}: {exc}")
        elapsed = time.perf_counter() - started
        print(f" {result.status} ({elapsed:.1f}s)", file=sys.stderr)
        rows.append((item, result, elapsed))
    return rows


def render_markdown(rows: Sequence[tuple[Check, Result, float]], ctx: Context) -> str:
    out = io.StringIO()
    head_line = ctx.git("log", "-1", "--format=%h %s").strip()
    counts: dict[str, int] = {}
    for _, result, _ in rows:
        counts[result.status] = counts.get(result.status, 0) + 1
    summary = "  ".join(f"{k}: {v}" for k, v in sorted(counts.items()))

    out.write("# Review run — nanotoxicity-workbench\n\n")
    out.write(f"- Repo: `{ctx.repo}`\n")
    out.write(f"- HEAD: `{head_line}`\n")
    out.write(f"- Run at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    out.write(f"- Totals: {summary}\n\n")
    out.write(
        "`PASS` / `FAIL` are machine verdicts. `INFO` means the script gathered the "
        "evidence but the judgement is yours. `SKIP` means a flag was not passed.\n\n"
    )

    section = None
    for item, result, _ in rows:
        if item.section != section:
            section = item.section
            out.write(f"\n## {section}\n\n")
        box = "x" if result.status in SATISFIED else " "
        marker = "**MANUAL** " if item.manual else ""
        out.write(f"- [{box}] `{item.id}` {marker}{item.title} — **{result.status}**")
        out.write(f"  \n      {result.detail}\n" if result.detail else "\n")
        for line in result.evidence:
            out.write(f"      - {line}\n")
    out.write("\n")
    return out.getvalue()


def render_json(rows: Sequence[tuple[Check, Result, float]], ctx: Context) -> str:
    return json.dumps(
        {
            "repo": str(ctx.repo),
            "head": ctx.git("log", "-1", "--format=%h %s").strip(),
            "checks": [
                {
                    "id": item.id,
                    "section": item.section,
                    "title": item.title,
                    "status": result.status,
                    "detail": result.detail,
                    "evidence": result.evidence,
                    "seconds": round(elapsed, 3),
                }
                for item, result, elapsed in rows
            ],
        },
        indent=2,
    )
