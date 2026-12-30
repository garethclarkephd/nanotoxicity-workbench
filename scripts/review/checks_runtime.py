"""Section 2 (runtime half) and 5 checks: CLI behaviour and evaluation-harness honesty.

These import the project, so run ``review.py`` under ``uv run`` for them:

    uv run python scripts/review/review.py --section 2 --section 5
"""

from __future__ import annotations

import json
import re
import textwrap

from _harness import FAIL, INFO, PASS, WARN, Context, Result, check, python_snippet, tail

S2 = "2. Claim-versus-code audit"
S5 = "5. Evaluation suite honesty"

_DEPS_HINT = "run under `uv run python scripts/review/review.py ...` so the project is importable"


def _snippet(ctx: Context, code: str, *, timeout: int = 300) -> tuple[int, str, str]:
    return python_snippet(textwrap.dedent(code), cwd=ctx.repo, timeout=timeout)


def _import_failure(stderr: str) -> bool:
    return "ModuleNotFoundError" in stderr or "No module named" in stderr


def _probe_failed(rc: int, stderr: str) -> Result:
    """Turn a non-zero probe into an INFO (missing deps) or a FAIL (real breakage)."""
    if _import_failure(stderr):
        return Result(INFO, _DEPS_HINT).with_evidence(*tail(stderr, 8))
    return Result(FAIL, f"probe failed (exit {rc})").with_evidence(*tail(stderr, 12))


@check("2.1", S2, "Building the MCP server registers 10 tools and imports no heavy stack")
def lazy_import_claim(ctx: Context) -> Result:
    code = """
        import asyncio, json, sys
        from nanotox_workbench import mcp_server
        before = sorted(m for m in ("numpy","scipy","sklearn","rdkit","shap","pandas","statsmodels")
                        if m in sys.modules)
        tools = asyncio.run(mcp_server.build_server().list_tools())
        names = sorted(t.name for t in tools)
        after = sorted(m for m in ("numpy","scipy","sklearn","rdkit","shap","pandas","statsmodels")
                       if m in sys.modules)
        print(json.dumps({"declared": sorted(mcp_server.TOOL_NAMES), "registered": names,
                          "heavy_before": before, "heavy_after": after}))
        """
    rc, out, err = _snippet(ctx, code)
    if rc != 0:
        return _probe_failed(rc, err)
    data = json.loads(out.strip().splitlines()[-1])
    evidence = [
        f"declared {len(data['declared'])}, registered {len(data['registered'])}",
        f"heavy modules already loaded at import time: {data['heavy_before'] or 'none'}",
        f"heavy modules after build_server(): {data['heavy_after'] or 'none'}",
    ]
    problems = []
    if data["declared"] != data["registered"]:
        problems.append(
            f"mismatch: missing={sorted(set(data['declared']) - set(data['registered']))} "
            f"extra={sorted(set(data['registered']) - set(data['declared']))}"
        )
    if len(data["registered"]) != 10:
        problems.append(f"{len(data['registered'])} tools registered, README claims 10")
    eager = sorted(set(data["heavy_after"]) - set(data["heavy_before"]))
    if eager:
        problems.append(f"eagerly imported: {eager}")
    if problems:
        return Result(FAIL, "; ".join(problems)).with_evidence(*evidence)
    return Result(PASS, "10 tools, no heavy imports").with_evidence(*evidence)


@check("2.2", S2, "A corrupt cached file is not counted as a verified cache hit")
def corrupt_cache_detected(ctx: Context) -> Result:
    code = """
        import json, tempfile
        from pathlib import Path
        from nanotox_workbench import cli
        from nanotox_workbench.data_loader import load_manifest, resolve_cache_path

        manifest_path = Path("data/manifests/v01_sources.yaml")
        sources = [s for s in load_manifest(manifest_path).sources
                   if s.source_id.startswith(cli.STRUCTURE_PREFIXES)]
        source = sources[0]
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            target = resolve_cache_path(source.source_id, cache)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"not the real structure file")
            corrupt = cli._check_afdb_cache(manifest_path, cache)
            target.unlink()
            empty = cli._check_afdb_cache(manifest_path, cache)
        print(json.dumps({"source": source.source_id, "n_structures": len(sources),
                          "corrupt": corrupt, "empty": empty}))
        """
    rc, out, err = _snippet(ctx, code)
    if rc != 0:
        return _probe_failed(rc, err)
    data = json.loads(out.strip().splitlines()[-1])
    corrupt_detail = data["corrupt"]["detail"]
    empty_detail = data["empty"]["detail"]
    evidence = [
        f"planted a corrupt {data['source']} file: {corrupt_detail}",
        f"empty cache: {empty_detail}",
    ]
    counted = re.match(r"(\d+)/", corrupt_detail)
    if counted and int(counted.group(1)) > 0:
        return Result(
            FAIL,
            "a file with the right name but wrong bytes counts as cached — the checksum is "
            "not being verified",
        ).with_evidence(*evidence)
    if data["empty"]["status"] != "pass":
        return Result(FAIL, "an empty cache fails doctor, contradicting the README").with_evidence(
            *evidence
        )
    return Result(
        PASS,
        "corrupt file not counted; empty cache passes. Note whether a corrupt file is merely "
        "ignored or actively reported — see the detail line.",
    ).with_evidence(*evidence)


@check("2.3", S2, "fetch discards a file whose sha256 does not match (no .part left behind)")
def fetch_rejects_bad_checksum(ctx: Context) -> Result:
    code = """
        import json, tempfile
        from pathlib import Path
        from nanotox_workbench import cli
        from nanotox_workbench.data_loader import load_manifest, resolve_cache_path

        manifest_path = Path("data/manifests/v01_sources.yaml")
        source = next(s for s in load_manifest(manifest_path).sources
                      if s.sha256 and s.sha256 != "pending_fetch")
        calls = []
        cli._download = lambda url: (calls.append(url), b"wrong bytes")[1]
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            result = cli._fetch_one(source, cache)
            target = resolve_cache_path(source.source_id, cache)
            leftovers = sorted(p.name for p in cache.rglob("*") if p.is_file())
        print(json.dumps({"source": source.source_id, "result": result,
                          "download_called": len(calls), "leftovers": leftovers}))
        """
    rc, out, err = _snippet(ctx, code)
    if rc != 0:
        return _probe_failed(rc, err)
    data = json.loads(out.strip().splitlines()[-1])
    evidence = [
        f"source: {data['source']}",
        f"result: {data['result']}",
        f"files left in cache: {data['leftovers'] or 'none'}",
    ]
    if data["result"].get("status") != "failed":
        return Result(FAIL, "a checksum mismatch was not reported as a failure").with_evidence(
            *evidence
        )
    if data["leftovers"]:
        return Result(FAIL, "the rejected download was left in the cache").with_evidence(*evidence)
    return Result(PASS, "mismatch reported and the bad bytes discarded").with_evidence(*evidence)


@check("2.4", S2, "Manifest checksums reproduce from live downloads", needs=("network",))
def manifest_checksums_live(ctx: Context) -> Result:
    code = """
        import hashlib, json, urllib.request
        from pathlib import Path
        from nanotox_workbench.data_loader import load_manifest

        sources = load_manifest(Path("data/manifests/v01_sources.yaml")).sources
        pinned = [s for s in sources if s.sha256 and s.sha256 != "pending_fetch"]
        # Smallest three by declared size keeps the live check quick.
        sample = sorted(pinned, key=lambda s: getattr(s, "bytes", 0) or 0)[:3]
        rows = []
        for src in sample:
            try:
                with urllib.request.urlopen(src.url, timeout=120) as response:
                    data = response.read()
                digest = hashlib.sha256(data).hexdigest()
                rows.append({"id": src.source_id, "ok": digest == src.sha256,
                             "expected": src.sha256[:16], "actual": digest[:16],
                             "bytes": len(data), "declared_bytes": getattr(src, "bytes", None)})
            except Exception as exc:
                rows.append({"id": src.source_id, "ok": None, "error": f"{type(exc).__name__}: {exc}"})
        print(json.dumps({"checked": len(rows), "pinned": len(pinned), "rows": rows}))
        """
    rc, out, err = _snippet(ctx, code, timeout=600)
    if rc != 0:
        return _probe_failed(rc, err)
    data = json.loads(out.strip().splitlines()[-1])
    evidence = [json.dumps(row) for row in data["rows"]]
    bad = [r for r in data["rows"] if r.get("ok") is False]
    errored = [r for r in data["rows"] if r.get("ok") is None]
    if bad:
        return Result(FAIL, f"{len(bad)} checksum(s) do not reproduce").with_evidence(*evidence)
    if errored:
        return Result(
            WARN, f"{len(errored)} source(s) unreachable; retry or check the URL"
        ).with_evidence(*evidence)
    return Result(
        PASS,
        f"{data['checked']} of {data['pinned']} pinned checksums reproduce "
        "(sampled the smallest; re-run with a larger sample before release)",
    ).with_evidence(*evidence)


# --------------------------------------------------------------------------
# Section 5 — evaluation suite honesty
# --------------------------------------------------------------------------


@check("5.1", S5, "The eval runner cannot reach the network in its default dry-run mode")
def eval_runner_offline(ctx: Context) -> Result:
    code = """
        import json, socket, sys
        sys.path.insert(0, "evals")

        class Blocked(RuntimeError):
            pass

        def deny(*args, **kwargs):
            raise Blocked("network access attempted")

        socket.socket.connect = deny
        socket.create_connection = deny
        socket.socket.connect_ex = deny

        import tempfile
        import runner
        models = [m.get("id") or m.get("model_id") if isinstance(m, dict) else m
                  for m in runner.load_public_models()]
        tasks = runner.load_tasks()
        try:
            with tempfile.TemporaryDirectory() as out:
                report = runner.run_eval(models[:1], output_dir=out)
            blocked = False
            err = ""
        except Blocked as exc:
            report, blocked, err = None, True, str(exc)
        summary = {}
        if isinstance(report, dict):
            summary = {k: v for k, v in report.items() if not isinstance(v, (list, dict))}
        print(json.dumps({"n_models": len(models), "n_tasks": len(tasks),
                          "blocked": blocked, "error": err, "summary": summary}))
        """
    rc, out, err = _snippet(ctx, code, timeout=600)
    if rc != 0:
        return _probe_failed(rc, err)
    data = json.loads(out.strip().splitlines()[-1])
    evidence = [
        f"allowlisted models: {data['n_models']}",
        f"tasks loaded: {data['n_tasks']}",
        f"dry-run summary: {data['summary']}",
    ]
    if data["blocked"]:
        return Result(FAIL, "the default run attempted a network connection").with_evidence(
            *evidence, data["error"]
        )
    return Result(PASS, "default run completed with sockets blocked").with_evidence(*evidence)


@check("5.2", S5, "Model allowlist holds only released models")
def allowlist_review(ctx: Context) -> Result:
    text = ctx.read("evals/public_models.yaml")
    ids = re.findall(r"^\s*-?\s*(?:id|model|model_id):\s*\"?([^\"\n]+)\"?", text, re.MULTILINE)
    if not ids:
        ids = re.findall(r"^\s*-\s*\"?([A-Za-z0-9][\w.:\-/]+)\"?\s*$", text, re.MULTILINE)
    return Result(
        INFO,
        f"{len(ids)} entries on the allowlist. Confirm each is generally available and that "
        "no internal or unreleased name appears.",
    ).with_evidence(*ids[:25])


@check("5.3", S5, "No benchmark results are quoted anywhere while runs are dry-run")
def no_published_numbers(ctx: Context) -> Result:
    pattern = re.compile(
        r"(\b\d{1,3}(?:\.\d+)?\s*%\s*(?:pass|accuracy|correct|success))"
        r"|(?:pass rate\s*(?:of|:)?\s*\d)"
        r"|(?:scored\s+\d{1,3}\s*%)",
        re.IGNORECASE,
    )
    hits: list[str] = []
    targets = ["README.md", "docs/ARCHITECTURE.md", "docs/ROADMAP.md", "docs/DECISION_RECORD.md"]
    targets += [p.relative_to(ctx.repo).as_posix() for p in ctx.repo.glob("skills/*/SKILL.md")]
    for rel in targets:
        path = ctx.path(rel)
        if not path.is_file():
            continue
        for num, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            if pattern.search(line):
                hits.append(f"{rel}:{num}: {line.strip()[:140]}")
    if hits:
        return Result(
            WARN,
            f"{len(hits)} line(s) look like reported model performance; confirm each is a "
            "target or a threshold, not an unpublished result",
        ).with_evidence(*hits[:15])
    return Result(PASS, "no benchmark numbers quoted")


@check("5.4", S5, "Every task has a grader, a tolerance and a stated trap")
def task_completeness(ctx: Context) -> Result:
    code = """
        import json, re
        from pathlib import Path
        import yaml

        rows = []
        for path in sorted(Path("evals/tasks").glob("*.yaml")):
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            tasks = doc["tasks"] if isinstance(doc, dict) and "tasks" in doc else doc
            for task in tasks:
                grader = task.get("grader") or {}
                blob = json.dumps(grader)
                rows.append({
                    "file": path.name,
                    "id": task.get("id"),
                    "has_grader": bool(grader),
                    "grader_kind": (grader.get("kind") or grader.get("type")
                                    if isinstance(grader, dict) else str(grader)),
                    "has_tolerance": bool(re.search(r"tol|atol|rtol|within", blob, re.I)),
                    "has_trap": bool(task.get("trap")),
                    "has_reference": bool(task.get("reference_answer")),
                })
        print(json.dumps(rows))
        """
    rc, out, err = _snippet(ctx, code)
    if rc != 0:
        return _probe_failed(rc, err)
    rows = json.loads(out.strip().splitlines()[-1])
    missing_grader = [r["id"] for r in rows if not r["has_grader"]]
    missing_trap = [r["id"] for r in rows if not r["has_trap"]]
    missing_ref = [r["id"] for r in rows if not r["has_reference"]]
    kinds = sorted({str(r["grader_kind"]) for r in rows})
    evidence = [
        f"{len(rows)} tasks across {len({r['file'] for r in rows})} files",
        f"grader kinds: {kinds}",
        f"missing grader: {missing_grader or 'none'}",
        f"missing trap description: {missing_trap or 'none'}",
        f"missing reference answer: {missing_ref or 'none'}",
    ]
    if missing_grader or missing_ref:
        return Result(FAIL, "tasks cannot be graded deterministically").with_evidence(*evidence)
    if missing_trap:
        return Result(WARN, "some tasks do not state the failure mode they probe").with_evidence(
            *evidence
        )
    return Result(PASS, "every task is gradeable and documents its trap").with_evidence(*evidence)
