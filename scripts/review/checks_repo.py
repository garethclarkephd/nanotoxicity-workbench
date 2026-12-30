"""Section 0, 2, 7 and 8 checks: tree state, claim-versus-code audit, docs, release.

Standard library only. These run with a bare ``py`` interpreter.
"""

from __future__ import annotations

import json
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
    count_yaml_list_items,
    head,
    relative_links,
    yaml_documents,
)

S0 = "0. Make the tree reviewable"
S2 = "2. Claim-versus-code audit"
S7 = "7. Docs, licence, provenance"
S8 = "8. Release readiness"

MARKDOWN_GLOBS = ("README.md", "CONTRIBUTING.md", "NOTICE", "docs/*.md", "skills/*/SKILL.md")


def _markdown_files(ctx: Context) -> list[Path]:
    files: list[Path] = []
    for pattern in MARKDOWN_GLOBS:
        files.extend(sorted(ctx.repo.glob(pattern)))
    return [f for f in files if f.is_file()]


# --------------------------------------------------------------------------
# Section 0 — tree state
# --------------------------------------------------------------------------


@check("0.1", S0, "Working tree is clean (no verdict on a dirty tree)")
def tree_clean(ctx: Context) -> Result:
    porcelain = ctx.git("status", "--porcelain").strip()
    if not porcelain:
        return Result(PASS, "working tree clean")
    lines = porcelain.splitlines()
    return Result(FAIL, f"{len(lines)} dirty path(s)").with_evidence(*head(porcelain, 20))


@check("0.2", S0, "Every asset referenced by docs is tracked (clean clone renders)")
def referenced_assets_tracked(ctx: Context) -> Result:
    tracked = set(ctx.tracked())
    missing: list[str] = []
    checked = 0
    for path in _markdown_files(ctx):
        rel_base = path.parent.relative_to(ctx.repo).as_posix()
        for target in relative_links(path.read_text(encoding="utf-8", errors="replace")):
            if target.startswith("/"):
                candidate = target.lstrip("/")
            elif rel_base in {"", "."}:
                candidate = target
            else:
                candidate = f"{rel_base}/{target}"
            candidate = Path(candidate).as_posix()
            # normalise ../ segments
            parts: list[str] = []
            for part in candidate.split("/"):
                if part == "..":
                    if parts:
                        parts.pop()
                elif part not in {"", "."}:
                    parts.append(part)
            candidate = "/".join(parts)
            checked += 1
            if candidate in tracked:
                continue
            # A link to a directory is satisfied when git tracks anything inside it.
            if any(t.startswith(candidate.rstrip("/") + "/") for t in tracked):
                continue
            if ctx.path(candidate).exists():
                missing.append(f"{path.name} -> {target} exists on disk but is UNTRACKED")
            else:
                missing.append(f"{path.name} -> {target} (resolved {candidate})")
    if missing:
        return Result(FAIL, f"{len(missing)} of {checked} link targets unusable").with_evidence(
            *missing[:20]
        )
    return Result(PASS, f"all {checked} relative link targets tracked")


@check("0.3", S0, "No unmerged branches holding work main claims as done")
def unmerged_branches(ctx: Context) -> Result:
    if ctx.git("rev-parse", "--verify", "main").strip():
        default = "main"
    elif ctx.git("rev-parse", "--verify", "master").strip():
        default = "master"
    else:
        return Result(INFO, "neither main nor master ref found (detached HEAD?)")
    raw = ctx.git("branch", "--no-merged", default, "--format=%(refname:short)|%(contents:subject)")
    branches = [ln for ln in raw.strip().splitlines() if ln.strip()]
    worktrees = [ln for ln in ctx.git("worktree", "list").splitlines() if ln.strip()]
    if not branches:
        return Result(PASS, f"all branches merged into {default}").with_evidence(
            f"{len(worktrees)} worktree(s) registered"
        )
    return Result(
        INFO,
        f"{len(branches)} branch(es) not merged into {default}; confirm none is load-bearing",
    ).with_evidence(*branches[:20])


@check("0.4", S0, "Clean clone builds (run scripts/review/clean_clone.ps1)", manual=True)
def clean_clone(ctx: Context) -> Result:
    if ctx.clone_dir is None:
        return Result(
            INFO,
            "not run here: execute scripts/review/clean_clone.ps1, then re-run with "
            "--clone-dir <path> to confirm the artefacts",
        )
    marker = ctx.clone_dir / "review-clone-report.json"
    if not marker.is_file():
        return Result(FAIL, f"no review-clone-report.json under {ctx.clone_dir}")
    # PowerShell 5.1 writes UTF-8 with a BOM, which json.loads rejects.
    data = json.loads(marker.read_text(encoding="utf-8-sig"))
    failures = [k for k, v in data.get("steps", {}).items() if v.get("exit_code") not in (0, None)]
    evidence = [
        f"{name}: exit={info.get('exit_code')} {info.get('seconds', '?')}s"
        for name, info in data.get("steps", {}).items()
    ]
    if failures:
        return Result(FAIL, f"failed step(s): {', '.join(failures)}").with_evidence(*evidence)
    return Result(PASS, "clean clone completed every step").with_evidence(*evidence)


# --------------------------------------------------------------------------
# Section 2 — claim-versus-code audit (static half)
# --------------------------------------------------------------------------


@check("2.5", S2, "Version string is consistent across all metadata")
def version_consistency(ctx: Context) -> Result:
    found: dict[str, str] = {}
    pyproject = ctx.read("pyproject.toml")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    if match:
        found["pyproject.toml"] = match.group(1)
    plugin = json.loads(ctx.read("plugin.json"))
    found["plugin.json"] = plugin.get("version", "?")
    citation = ctx.path("CITATION.cff")
    if citation.is_file():
        match = re.search(
            r'^version:\s*"?([^"\n]+)"?', citation.read_text(encoding="utf-8"), re.MULTILINE
        )
        if match:
            found["CITATION.cff"] = match.group(1).strip()
    init = ctx.path("src/nanotox_workbench/__init__.py")
    if init.is_file():
        match = re.search(r'__version__\s*=\s*"([^"]+)"', init.read_text(encoding="utf-8"))
        found["__init__.py"] = match.group(1) if match else "(no __version__)"
    for doc in ("README.md", "docs/ARCHITECTURE.md", "docs/ROADMAP.md"):
        text = ctx.read(doc)
        versions = sorted(set(re.findall(r"`?v?(\d+\.\d+\.\d+)`?", text)))
        found[doc] = ", ".join(versions) if versions else "(none)"
    declared = {found.get("pyproject.toml"), found.get("plugin.json")}
    declared.discard(None)
    evidence = [f"{k}: {v}" for k, v in found.items()]
    if len(declared) != 1:
        return Result(FAIL, f"pyproject/plugin disagree: {declared}").with_evidence(*evidence)
    version = next(iter(declared))
    mismatched = [
        k
        for k in ("CITATION.cff", "__init__.py")
        if k in found and found[k] not in {version, "(no __version__)"}
    ]
    if mismatched:
        return Result(FAIL, f"{', '.join(mismatched)} disagree with {version}").with_evidence(
            *evidence
        )
    if found.get("__init__.py") == "(no __version__)":
        return Result(
            WARN, f"package metadata is {version} but __init__.py exports no __version__"
        ).with_evidence(*evidence)
    return Result(PASS, f"all metadata reports {version}").with_evidence(*evidence)


@check("2.6", S2, "No stale 'citation file is planned' claim now CITATION.cff exists")
def citation_claim(ctx: Context) -> Result:
    has_cff = ctx.path("CITATION.cff").is_file()
    hits: list[str] = []
    for path in _markdown_files(ctx):
        for num, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            if re.search(r"citation file.*(planned|will be|to come)", line, re.IGNORECASE):
                hits.append(f"{path.relative_to(ctx.repo).as_posix()}:{num}: {line.strip()[:120]}")
    if has_cff and hits:
        return Result(FAIL, "CITATION.cff exists but docs still call it planned").with_evidence(
            *hits
        )
    if not has_cff and not hits:
        return Result(WARN, "no CITATION.cff and no statement about one")
    return Result(PASS, "citation claim matches reality")


@check("2.7", S2, "Ticked ROADMAP items are backed by tracked artefacts")
def roadmap_ticks(ctx: Context) -> Result:
    text = ctx.read("docs/ROADMAP.md")
    tracked = set(ctx.tracked())
    problems: list[str] = []
    ticked = 0
    for num, line in enumerate(text.splitlines(), 1):
        if not re.match(r"\s*-\s*\[x\]", line, re.IGNORECASE):
            continue
        ticked += 1
        for path in re.findall(r"`([A-Za-z0-9_./-]+\.(?:py|svg|md|yaml|yml|json|ipynb))`", line):
            normalised = path.lstrip("./")
            if normalised in tracked:
                continue
            matches = [t for t in tracked if t.endswith("/" + normalised) or t == normalised]
            if not matches:
                problems.append(f"ROADMAP.md:{num}: ticked item names untracked `{path}`")
    if problems:
        return Result(
            FAIL, f"{len(problems)} ticked item(s) reference missing files"
        ).with_evidence(*problems[:15])
    return Result(PASS, f"{ticked} ticked item(s); every named file is tracked")


@check("2.8", S2, "Tool list agrees across plugin.json, server, README and skills")
def tool_list_agreement(ctx: Context) -> Result:
    plugin = json.loads(ctx.read("plugin.json"))
    plugin_tools = set(plugin.get("tools", []))
    server_src = ctx.read("src/nanotox_workbench/mcp_server.py")
    block = re.search(r"TOOL_NAMES[^=]*=\s*\((.*?)\)", server_src, re.DOTALL)
    server_tools = set(re.findall(r'"([a-z0-9_]+)"', block.group(1))) if block else set()
    defined = set(re.findall(r"^def ([a-z0-9_]+)\(", server_src, re.MULTILINE))
    readme = ctx.read("README.md")
    readme_tools = {
        name
        for name in re.findall(r"`([a-z][a-z0-9_]{4,})`", readme)
        if name in plugin_tools | server_tools
    }
    skill_tools: set[str] = set()
    for skill in sorted(ctx.repo.glob("skills/*/SKILL.md")):
        text = skill.read_text(encoding="utf-8", errors="replace")
        skill_tools |= {
            name
            for name in re.findall(r"`([a-z][a-z0-9_]{4,})`", text)
            if name in plugin_tools | server_tools
        }
    evidence = [
        f"plugin.json: {len(plugin_tools)}",
        f"mcp_server.TOOL_NAMES: {len(server_tools)}",
        f"README mentions: {len(readme_tools)}",
        f"SKILL.md mentions: {len(skill_tools)}",
    ]
    problems: list[str] = []
    if plugin_tools != server_tools:
        problems.append(f"plugin.json vs TOOL_NAMES differ: {plugin_tools ^ server_tools}")
    undefined = server_tools - defined
    if undefined:
        problems.append(f"declared but not defined in mcp_server.py: {sorted(undefined)}")
    missing_readme = server_tools - readme_tools
    if missing_readme:
        problems.append(f"not mentioned in README: {sorted(missing_readme)}")
    missing_skills = server_tools - skill_tools
    if missing_skills:
        problems.append(f"not bound by any SKILL.md: {sorted(missing_skills)}")
    if problems:
        return Result(FAIL, "tool lists disagree").with_evidence(*evidence, *problems)
    return Result(PASS, f"{len(server_tools)} tools agree everywhere").with_evidence(*evidence)


@check("2.9", S2, "'Python API only' column names are genuinely not MCP tools")
def python_api_only_column(ctx: Context) -> Result:
    readme = ctx.read("README.md")
    server_src = ctx.read("src/nanotox_workbench/mcp_server.py")
    block = re.search(r"TOOL_NAMES[^=]*=\s*\((.*?)\)", server_src, re.DOTALL)
    tools = set(re.findall(r'"([a-z0-9_]+)"', block.group(1))) if block else set()
    rows = [ln for ln in readme.splitlines() if ln.count("|") >= 4 and "`" in ln]
    claims: list[str] = []
    for row in rows:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        last = cells[-1]
        if last.lower() in {"none", "python api only", ""}:
            continue
        for name in re.findall(r"`([a-z][a-z0-9_]{4,})`", last):
            if name in tools:
                claims.append(f"'{name}' is listed as Python-API-only but IS an MCP tool")
    if claims:
        return Result(FAIL, "over-claim in the skills table").with_evidence(*claims)
    return Result(
        INFO,
        f"{len(rows)} table rows parsed; no Python-API-only cell names an MCP tool. "
        "Confirm by hand that the prose descriptions are accurate.",
    )


@check("2.10", S2, "Evaluation task counts match the documented totals")
def eval_task_counts(ctx: Context) -> Result:
    counts: dict[str, int] = {}
    for path in sorted(ctx.repo.glob("evals/tasks/*.yaml")):
        text = path.read_text(encoding="utf-8", errors="replace")
        parsed = yaml_documents(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("tasks"), list):
            counts[path.name] = len(parsed["tasks"])
        elif isinstance(parsed, list):
            counts[path.name] = len(parsed)
        else:
            counts[path.name] = count_yaml_list_items(text, "tasks")
    total = sum(counts.values())
    readme = ctx.read("README.md")
    claimed = [int(n) for n in re.findall(r"comprises (\d+) tasks", readme)]
    per_file = dict(re.findall(r"v(\d+)_tasks\.yaml\)\s*\((\d+) tasks\)", readme))
    evidence = [f"{k}: {v}" for k, v in counts.items()] + [f"README claims: {claimed or '?'}"]
    if claimed and total != claimed[0]:
        return Result(FAIL, f"README says {claimed[0]}, YAML holds {total}").with_evidence(
            *evidence
        )
    for stem, n in per_file.items():
        actual = counts.get(f"v{stem}_tasks.yaml")
        if actual is not None and actual != int(n):
            return Result(
                FAIL, f"v{stem}_tasks.yaml: README says {n}, file holds {actual}"
            ).with_evidence(*evidence)
    return Result(PASS, f"{total} tasks, matching the docs").with_evidence(*evidence)


@check("2.11", S2, "Provenance badge table matches the ProvenanceBadge enum")
def badge_table(ctx: Context) -> Result:
    enum_src = ctx.read("src/nanotox_workbench/schemas/verification.py")
    block = re.search(r"class ProvenanceBadge\(StrEnum\):(.*?)(?=\nclass |\Z)", enum_src, re.DOTALL)
    enum_values = set(re.findall(r'=\s*"([a-z_]+)"', block.group(1))) if block else set()
    readme = ctx.read("README.md")
    table_rows = [ln for ln in readme.splitlines() if ln.strip().startswith("| `")]
    readme_badges = {
        m.group(1) for ln in table_rows if (m := re.match(r"\|\s*`([a-z_]+)`", ln.strip()))
    } & (enum_values | {"measured"})
    documented = {b for b in readme_badges if b in enum_values}
    evidence = [f"enum: {sorted(enum_values)}", f"README table: {sorted(documented)}"]
    if enum_values != documented:
        return Result(
            FAIL, f"symmetric difference: {sorted(enum_values ^ documented)}"
        ).with_evidence(*evidence)
    claimed_count = re.search(r"one of (\w+) `ProvenanceBadge` values", readme)
    words = {"four": 4, "five": 5, "six": 6, "seven": 7}
    if claimed_count:
        want = words.get(claimed_count.group(1).lower())
        if want is not None and want != len(enum_values):
            return Result(
                FAIL, f"README says {claimed_count.group(1)} badges, enum has {len(enum_values)}"
            ).with_evidence(*evidence)
    return Result(PASS, f"{len(enum_values)} badges documented exactly").with_evidence(*evidence)


# --------------------------------------------------------------------------
# Section 7 — docs, licence, provenance
# --------------------------------------------------------------------------


@check("7.1", S7, "Every relative documentation link resolves")
def links_resolve(ctx: Context) -> Result:
    broken: list[str] = []
    total = 0
    for path in _markdown_files(ctx):
        base = path.parent
        for target in relative_links(path.read_text(encoding="utf-8", errors="replace")):
            total += 1
            resolved = (base / target).resolve()
            if not resolved.exists():
                broken.append(f"{path.relative_to(ctx.repo).as_posix()} -> {target}")
    if broken:
        return Result(FAIL, f"{len(broken)}/{total} links broken").with_evidence(*broken[:20])
    return Result(PASS, f"all {total} relative links resolve")


@check("7.2", S7, "Dual-licence story is complete (CC-BY text present, not just named)")
def licence_texts(ctx: Context) -> Result:
    tracked = ctx.tracked()
    code_licence = [t for t in tracked if re.fullmatch(r"LICENSE(\.[A-Za-z]+)?", t)]
    cc_candidates = [t for t in tracked if re.search(r"(?i)licen[cs]e.*cc|cc.?by", t)]
    mentions_ccby = any(
        "CC-BY-4.0" in ctx.path(t).read_text(encoding="utf-8", errors="replace")
        for t in ("README.md",)
    )
    evidence = [f"code licence files: {code_licence}", f"CC-BY files: {cc_candidates or 'none'}"]
    if mentions_ccby and not cc_candidates:
        return Result(
            WARN,
            "docs are licensed CC-BY-4.0 but no CC-BY licence text is committed; "
            "reviewers of a dual-licensed repo look for one",
        ).with_evidence(*evidence)
    if not code_licence:
        return Result(FAIL, "no LICENSE file tracked").with_evidence(*evidence)
    return Result(PASS, "licence files present").with_evidence(*evidence)


@check("7.3", S7, "Every manifest source appears in NOTICE and docs/DATA_LICENCES.md")
def attribution_coverage(ctx: Context) -> Result:
    manifest_text = ctx.read("data/manifests/v01_sources.yaml")
    source_ids = re.findall(r"^\s*-\s*source_id:\s*([A-Za-z0-9_.-]+)", manifest_text, re.MULTILINE)
    notice = ctx.read("NOTICE")
    licences = ctx.read("docs/DATA_LICENCES.md")
    missing_notice = [sid for sid in source_ids if sid not in notice]
    missing_doc = [sid for sid in source_ids if sid not in licences]
    evidence = [
        f"{len(source_ids)} manifest sources",
        f"absent from NOTICE: {len(missing_notice)}",
        f"absent from DATA_LICENCES.md: {len(missing_doc)}",
    ]
    if missing_doc:
        return Result(
            FAIL, f"{len(missing_doc)} source(s) undocumented in docs/DATA_LICENCES.md"
        ).with_evidence(*evidence, *missing_doc[:15])
    if missing_notice:
        return Result(
            WARN,
            f"{len(missing_notice)} source id(s) not named in NOTICE "
            "(may be covered by a family-level entry — read it)",
        ).with_evidence(*evidence, *missing_notice[:15])
    return Result(PASS, "all sources attributed in both files").with_evidence(*evidence)


@check("7.4", S7, "No third-party data bytes committed; cache stays untracked")
def no_vendored_data(ctx: Context) -> Result:
    tracked = ctx.tracked()
    cached = [t for t in tracked if t.startswith("data/cache/")]
    heavy = []
    for rel in tracked:
        path = ctx.path(rel)
        if path.is_file() and path.stat().st_size > 1_000_000:
            heavy.append(f"{rel} ({path.stat().st_size // 1024} KiB)")
    structures = [t for t in tracked if t.endswith((".cif", ".pdb", ".mmcif", ".parquet"))]
    evidence = [
        f"tracked under data/cache/: {len(cached)}",
        f"tracked structure/table files: {structures or 'none'}",
        f"tracked files > 1 MiB: {heavy or 'none'}",
    ]
    if cached or structures:
        return Result(FAIL, "third-party data appears to be committed").with_evidence(*evidence)
    if heavy:
        return Result(WARN, "large tracked files; confirm each is first-party").with_evidence(
            *evidence
        )
    return Result(PASS, "no vendored datasets").with_evidence(*evidence)


@check("7.5", S7, "Synthetic tutorial data is labelled in the data, not only in prose")
def synthetic_labelling(ctx: Context) -> Result:
    hits: list[str] = []
    for path in sorted(ctx.repo.glob("tutorials/*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "unit_test_synthetic" in text:
            count = text.count("unit_test_synthetic")
            hits.append(f"{path.name}: {count} occurrence(s)")
    readme = ctx.read("README.md")
    claims_synthetic = "unit_test_synthetic" in readme
    if not hits and claims_synthetic:
        return Result(
            FAIL, "README promises a labelled synthetic table but no tutorial sets the label"
        )
    return Result(
        PASS if hits else INFO,
        "data_origin label present in tutorial source"
        if hits
        else "no synthetic label found; confirm no tutorial invents measurements",
    ).with_evidence(*hits)


@check("7.6", S7, "Visual-abstract alt text claims are checkable and ticked off", manual=True)
def alt_text_claims(ctx: Context) -> Result:
    readme = ctx.read("README.md")
    match = re.search(r'alt="([^"]+)"', readme, re.DOTALL)
    if not match:
        return Result(WARN, "no alt text found on the visual abstract")
    alt = " ".join(match.group(1).split())
    numbers = re.findall(r"\b\d+(?:\.\d+)?\s*(?:deg|Å|A\b|nm|pH|pI)?", alt)
    claims = re.findall(r"[^.;]*\b\d[^.;]*", alt)
    return Result(
        INFO,
        f"{len(alt)} chars of alt text making {len(claims)} numeric claim(s). "
        "Verify each against the code (3.1 recomputes the XRD numbers, 3.4 the pI claim).",
    ).with_evidence(*[c.strip()[:160] for c in claims[:12]], f"numbers cited: {numbers[:20]}")


@check("7.7", S7, "ROADMAP checkbox state is internally consistent")
def roadmap_state(ctx: Context) -> Result:
    text = ctx.read("docs/ROADMAP.md")
    ticked = len(re.findall(r"-\s*\[x\]", text, re.IGNORECASE))
    unticked = len(re.findall(r"-\s*\[ \]", text))
    note = "Top-level milestone checkboxes remain unchecked" in text
    return Result(
        INFO,
        f"{ticked} ticked, {unticked} unticked. The note explaining unchecked milestones is "
        f"{'present' if note else 'ABSENT'} — read the exit gates and confirm the state is deliberate.",
    )


# --------------------------------------------------------------------------
# Section 8 — release readiness
# --------------------------------------------------------------------------


@check("8.1", S8, "Declared version is tagged (or marked as a dev version)")
def tags_match_version(ctx: Context) -> Result:
    tags = [t for t in ctx.git("tag").split() if t]
    match = re.search(r'^version\s*=\s*"([^"]+)"', ctx.read("pyproject.toml"), re.MULTILINE)
    version = match.group(1) if match else "?"
    candidates = {version, f"v{version}"}
    evidence = [f"tags: {tags or 'none'}", f"pyproject version: {version}"]
    if candidates & set(tags):
        return Result(PASS, f"{version} is tagged").with_evidence(*evidence)
    is_rc = bool(re.search(r"(rc|dev|a|b)\d*$", version)) or "release candidate" in ctx.read(
        "README.md"
    )
    return Result(
        INFO if is_rc else WARN,
        f"{version} is not tagged; the README calls it a release candidate, so decide "
        "whether to tag it or add a dev suffix",
    ).with_evidence(*evidence)


@check("8.2", S8, "No co-author trailers and no absolute local paths anywhere")
def hygiene_full_tree(ctx: Context) -> Result:
    needle = "Co-Authored-By"
    # Split needles so this check does not trip the CI local-path hygiene scan.
    path_needles = [
        "C:/" + "Users/",
        "C:\\" + "Users\\",
        "/" + "home/",
        "/" + "Users/",
    ]
    failures: list[str] = []
    trailers = ctx.git("log", "--format=%B")
    if any(ln.lstrip().lower().startswith(needle.lower() + ":") for ln in trailers.splitlines()):
        failures.append("a commit message carries a co-author trailer")
    # Untracked files are invisible to the CI hygiene scan; check them here.
    untracked = [
        p for p in ctx.git("ls-files", "--others", "--exclude-standard").split("\n") if p.strip()
    ]
    scanned = ctx.tracked() + untracked
    for rel in scanned:
        path = ctx.path(rel)
        if not path.is_file():
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if b"\0" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        if any(ln.lstrip().lower().startswith(needle.lower() + ":") for ln in text.splitlines()):
            failures.append(f"{rel}: co-author trailer")
        if rel.startswith((".github/", "scripts/review/")):
            continue
        for line in text.splitlines():
            if "://" in line:
                continue
            if any(n in line for n in path_needles):
                failures.append(f"{rel}: local path")
                break
    evidence = [f"scanned {len(scanned)} files ({len(untracked)} untracked)"]
    if failures:
        return Result(FAIL, f"{len(failures)} hygiene failure(s)").with_evidence(
            *evidence, *failures[:20]
        )
    return Result(PASS, "clean").with_evidence(*evidence)


@check("8.3", S8, "Commit history is conventional and readable")
def commit_style(ctx: Context) -> Result:
    log = [ln for ln in ctx.git("log", "--format=%s").splitlines() if ln.strip()]
    pattern = re.compile(
        r"^((feat|fix|docs|chore|perf|refactor|test|ci|build|data|style|revert)(\([^)]+\))?!?: |Merge )"
    )
    offenders = [s for s in log if not pattern.match(s)]
    evidence = [f"{len(log)} commits, {len(offenders)} off-pattern"] + offenders[:10]
    if len(offenders) > 1:  # the initial commit is conventionally exempt
        return Result(WARN, "some subjects are not conventional commits").with_evidence(*evidence)
    return Result(PASS, "subjects follow conventional commits").with_evidence(*evidence)
