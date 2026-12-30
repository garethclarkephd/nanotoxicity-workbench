"""Section 4 checks: the test suite itself.

The static greps run anywhere; the suite runs need the project environment, so
invoke ``review.py`` under ``uv run`` (and pass ``--slow`` for the double run).
"""

from __future__ import annotations

import re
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
    run,
    tail,
    venv_env,
    venv_python,
)

S4 = "4. Tests"


def _test_files(ctx: Context) -> list[Path]:
    return sorted(ctx.repo.glob("tests/**/test_*.py"))


def _summary_line(output: str) -> str:
    for line in reversed(output.strip().splitlines()):
        if re.search(r"\d+ (passed|failed|error)", line):
            return line.strip()
    return output.strip().splitlines()[-1] if output.strip() else ""


def _pytest_argv(ctx: Context, *extra: str) -> list[str]:
    vp = venv_python(ctx.repo)
    if vp is not None:
        return [str(vp), "-m", "pytest", *extra]
    if have("uv"):
        return ["uv", "run", "pytest", *extra]
    return ["pytest", *extra]


@check("4.1", S4, "The whole suite passes, and you know how long it takes")
def suite_passes(ctx: Context) -> Result:
    argv = _pytest_argv(ctx, "-q")
    rc, out, err = run(argv, cwd=ctx.repo, timeout=3600, env=venv_env(ctx.repo))
    combined = out + err
    summary = _summary_line(combined)
    counts = {
        kind: int(n)
        for n, kind in re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed)", combined)
    }
    evidence = [
        f"command: {' '.join(argv)}",
        f"summary: {summary}",
        f"counts: {counts or 'not parsed'}",
        *tail(combined, 8),
    ]
    if rc == -2:
        return Result(INFO, "pytest not on PATH; run this under uv").with_evidence(*evidence)
    if rc != 0:
        return Result(FAIL, f"pytest exited {rc}: {summary}").with_evidence(*evidence)
    if counts.get("skipped"):
        return Result(
            WARN, f"green but {counts['skipped']} test(s) skipped — check why"
        ).with_evidence(*evidence)
    return Result(PASS, f"green — {summary}").with_evidence(*evidence)


@check("4.2", S4, "The suite is deterministic across two consecutive runs", needs=("slow",))
def suite_deterministic(ctx: Context) -> Result:
    argv = _pytest_argv(ctx, "-q", "-p", "no:randomly")
    summaries = []
    for _ in range(2):
        rc, out, err = run(argv, cwd=ctx.repo, timeout=3600, env=venv_env(ctx.repo))
        summaries.append((rc, _summary_line(out + err)))
    evidence = [f"run {i + 1}: exit {rc}, {summary}" for i, (rc, summary) in enumerate(summaries)]
    comparable = [(rc, re.sub(r"\s+in\s+\d+(?:\.\d+)?s\b.*$", "", s)) for rc, s in summaries]
    if comparable[0] != comparable[1]:
        return Result(
            FAIL,
            "the two runs disagree — an unseeded RDKit embedding, permutation test or dict "
            "ordering is leaking into the results",
        ).with_evidence(*evidence)
    if comparable[0][0] != 0:
        return Result(FAIL, "both runs failed identically").with_evidence(*evidence)
    return Result(PASS, "identical outcome twice").with_evidence(*evidence)


@check("4.3", S4, "The fetch command's failure paths are covered and offline")
def fetch_test_coverage(ctx: Context) -> Result:
    cli_tests = [p for p in _test_files(ctx) if "cli" in p.name]
    if not cli_tests:
        return Result(FAIL, "no CLI test module found")
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in cli_tests)
    wanted = {
        "checksum mismatch": r"mismatch|sha256|checksum",
        "network failure": r"URLError|HTTPError|OSError|timeout|ConnectionError",
        "--all": r"--all|fetch_all|all=True",
        "--cache-dir": r"cache_dir|--cache-dir",
        "--source": r"--source|source_ids",
        "unknown source id": r"unknown",
    }
    missing = [
        name for name, pattern in wanted.items() if not re.search(pattern, text, re.IGNORECASE)
    ]
    mocks = re.findall(r"(monkeypatch|_download|urlopen|mock)", text, re.IGNORECASE)
    real_network = re.search(r"urlopen\(\s*[\"']https?://", text)
    evidence = [
        f"modules: {[p.name for p in cli_tests]}",
        f"test functions: {len(re.findall(r'^def test_', text, re.MULTILINE))}",
        f"mock/monkeypatch mentions: {len(mocks)}",
        f"uncovered: {missing or 'none'}",
    ]
    if real_network:
        return Result(FAIL, "a CLI test appears to hit the live network").with_evidence(*evidence)
    if missing:
        return Result(WARN, f"no test matches: {', '.join(missing)}").with_evidence(*evidence)
    if not mocks:
        return Result(FAIL, "no mocking of the download path").with_evidence(*evidence)
    return Result(PASS, "failure paths covered with the download mocked").with_evidence(*evidence)


@check("4.4", S4, "Integration tests exercise the whole pipeline, not just imports")
def integration_depth(ctx: Context) -> Result:
    files = sorted(ctx.repo.glob("tests/integration/test_*.py"))
    if not files:
        return Result(FAIL, "no integration tests")
    stages = {
        "geometry": r"sav|geometry|exposed_core",
        "ligands": r"ligand|conformer|flory",
        "characterization QC": r"check_xrd|check_dls|bioassay|qc_",
        "MVA": r"pls|applicability|leakage",
        "corona": r"corona|debye|electrostatic",
        "scorecard": r"scorecard|verdict",
        "AOP": r"aop",
    }
    rows: list[str] = []
    covered_any: set[str] = set()
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        hit = {name for name, pat in stages.items() if re.search(pat, text, re.IGNORECASE)}
        covered_any |= hit
        rows.append(
            f"{path.name}: {len(re.findall(r'^def test_', text, re.MULTILINE))} test(s), "
            f"stages touched: {sorted(hit)}"
        )
    unit = len(list(ctx.repo.glob("tests/unit/test_*.py")))
    rows.append(f"{unit} unit modules vs {len(files)} integration modules")
    missing = sorted(set(stages) - covered_any)
    if missing:
        return Result(WARN, f"no integration test mentions: {', '.join(missing)}").with_evidence(
            *rows
        )
    return Result(PASS, "every pipeline stage appears in an integration test").with_evidence(*rows)


@check("4.5", S4, "Numeric assertions carry explicit tolerances")
def tolerances(ctx: Context) -> Result:
    approx = 0
    bare_float_eq = []
    for path in _test_files(ctx):
        text = path.read_text(encoding="utf-8", errors="replace")
        approx += len(re.findall(r"pytest\.approx", text))
        for num, line in enumerate(text.splitlines(), 1):
            match = re.search(r"assert\s+[^=<>!]+==\s*(-?\d+\.\d+)", line)
            if not match or "approx" in line:
                continue
            # Exact 0.0 / 1.0 comparisons are usually a deliberate boundary assertion.
            boundary = float(match.group(1)) in (0.0, 1.0, -1.0)
            bare_float_eq.append(
                f"{path.name}:{num}:{' (boundary value)' if boundary else ''} {line.strip()[:100]}"
            )
    interesting = [e for e in bare_float_eq if "(boundary value)" not in e]
    evidence = [
        f"pytest.approx uses: {approx}",
        f"exact float comparisons: {len(bare_float_eq)}, of which non-boundary: {len(interesting)}",
    ]
    evidence += (interesting or bare_float_eq)[:12]
    if interesting:
        return Result(
            WARN,
            f"{len(interesting)} float comparison(s) with neither a tolerance nor an exact "
            "boundary value",
        ).with_evidence(*evidence)
    if bare_float_eq:
        return Result(
            PASS,
            f"{approx} tolerance-bearing assertions; the {len(bare_float_eq)} exact comparisons "
            "are all against 0.0 or 1.0",
        ).with_evidence(*evidence)
    return Result(
        PASS, f"{approx} tolerance-bearing assertions, no bare float equality"
    ).with_evidence(*evidence)


@check("4.6", S4, "No test asserts only that nothing was raised")
def smoke_only_tests(ctx: Context) -> Result:
    weak: list[str] = []
    total = 0
    for path in _test_files(ctx):
        text = path.read_text(encoding="utf-8", errors="replace")
        for block in re.split(r"\n(?=def test_)", text):
            if not block.startswith("def test_"):
                continue
            total += 1
            name = block.split("(")[0][4:]
            asserts = re.findall(r"^\s*assert\b.*", block, re.MULTILINE)
            # pytest.raises / pytest.warns are assertions even without an `assert`.
            if not asserts:
                if re.search(r"pytest\.(raises|warns)|\.match\(", block):
                    continue
                weak.append(f"{path.name}::{name} has no assert and no pytest.raises")
                continue
            trivial = all(
                re.search(r"assert\s+\w+(\.\w+)*\s*(is not None|is None)?\s*$", a) for a in asserts
            )
            if trivial:
                weak.append(f"{path.name}::{name} only asserts truthiness")
    evidence = [f"{total} test functions scanned"] + weak[:15]
    if weak:
        return Result(WARN, f"{len(weak)} smoke-only test(s)").with_evidence(*evidence)
    return Result(PASS, "every test makes a substantive assertion").with_evidence(*evidence)


@check("4.7", S4, "Stochastic code paths are seeded in the tests")
def seeding(ctx: Context) -> Result:
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in _test_files(ctx))
    stochastic = {
        "RDKit embedding": (r"Embed|conformer|ETKDG", r"randomSeed|seed\s*=|seed=42"),
        "permutation test": (r"permutation", r"seed|random_state"),
        "GBDT/SHAP": (r"gbdt|shap", r"seed|random_state"),
        "numpy RNG": (r"default_rng|np\.random", r"default_rng\(\s*\d|seed"),
    }
    rows, unseeded = [], []
    for name, (present, seeded) in stochastic.items():
        if re.search(present, text, re.IGNORECASE):
            ok = bool(re.search(seeded, text, re.IGNORECASE))
            rows.append(f"{name}: present, {'seeded' if ok else 'NO SEED FOUND'}")
            if not ok:
                unseeded.append(name)
    if unseeded:
        return Result(WARN, f"unseeded: {', '.join(unseeded)}").with_evidence(*rows)
    return Result(PASS, "stochastic paths are seeded").with_evidence(*rows)


@check("4.8", S4, "Graders are tested on wrong answers, not only right ones")
def grader_negative_tests(ctx: Context) -> Result:
    candidates = [p for p in _test_files(ctx) if "grader" in p.name or "eval" in p.name]
    if not candidates:
        return Result(FAIL, "no grader test module found")
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in candidates)
    positive = len(re.findall(r"assert\s+[^\n]*\b(passed|is True|== True)\b", text))
    negative = len(re.findall(r"assert\s+(not\s+|[^\n]*\b(is False|== False|not passed)\b)", text))
    rejects = len(re.findall(r"(wrong|incorrect|bad|mismatch|fails|reject)", text, re.IGNORECASE))
    evidence = [
        f"modules: {[p.name for p in candidates]}",
        f"assertions that something passes: {positive}",
        f"assertions that something fails: {negative}",
        f"mentions of wrong/incorrect/reject: {rejects}",
    ]
    if negative == 0:
        return Result(
            FAIL,
            "no test asserts that a wrong answer is rejected — a grader that passes everything "
            "would look healthy",
        ).with_evidence(*evidence)
    if negative < positive / 3:
        return Result(WARN, "negative cases are thin relative to positive ones").with_evidence(
            *evidence
        )
    return Result(PASS, "graders are exercised in both directions").with_evidence(*evidence)
