"""Reviewer checklist runner for nanotoxicity-workbench.

    uv run python scripts/review/review.py --list
    uv run python scripts/review/review.py --section 0 --section 7 --section 8
    uv run python scripts/review/review.py --all --slow --network

Every check prints PASS, FAIL, WARN, INFO or SKIP and the evidence behind it.
INFO means the script gathered the facts but the judgement is yours. Nothing here
writes to the repository. When ``.venv`` exists, running under a bare system
``python``/``py`` automatically re-executes inside ``.venv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import checks_ci  # noqa: F401

# Importing each module registers its checks.
import checks_repo  # noqa: F401
import checks_runtime  # noqa: F401
import checks_science  # noqa: F401
import checks_tests  # noqa: F401
from _harness import (
    FAIL,
    REPO_ROOT,
    Context,
    execute,
    reexec_in_venv,
    registry,
    render_json,
    render_markdown,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="review.py",
        description="Run the reviewer checklist for nanotoxicity-workbench.",
    )
    parser.add_argument("--list", action="store_true", help="list checks and exit")
    parser.add_argument(
        "--section",
        action="append",
        default=[],
        metavar="N",
        help="run one checklist section (repeatable): 0-8",
    )
    parser.add_argument(
        "--id", action="append", default=[], metavar="ID", help="run one check, e.g. 3.2"
    )
    parser.add_argument("--all", action="store_true", help="run every check")
    parser.add_argument("--slow", action="store_true", help="include long-running checks")
    parser.add_argument(
        "--network", action="store_true", help="include checks that use the network"
    )
    parser.add_argument("--repo", type=Path, default=REPO_ROOT, help="repository to review")
    parser.add_argument(
        "--clone-dir", type=Path, default=None, help="clean-clone directory from clean_clone.ps1"
    )
    parser.add_argument("--report", type=Path, default=None, help="write the Markdown report here")
    parser.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    args = parser.parse_args(argv)
    target_repo = args.repo.resolve()
    if argv is None:
        reexec_rc = reexec_in_venv(target_repo)
        if reexec_rc is not None:
            return reexec_rc

    checks = registry()
    if args.list:
        for item in checks:
            flags = ",".join(item.needs) or "-"
            print(f"{item.id:>5}  [{flags:>7}]  {item.section:<34} {item.title}")
        return 0

    if not args.all:
        if not args.section and not args.id:
            parser.error("pass --all, --section N, --id X.Y or --list")
        wanted_ids = set(args.id)
        sections = {s.strip().rstrip(".") for s in args.section}
        unknown = wanted_ids - {c.id for c in checks}
        if unknown:
            parser.error(f"unknown check id(s): {sorted(unknown)}")
        # --section and --id combine, so you can add one extra check to a section run.
        checks = [c for c in checks if c.id in wanted_ids or c.id.split(".")[0] in sections]
        if not checks:
            parser.error(f"nothing selected by sections {sorted(sections)}")

    ctx = Context(
        repo=args.repo.resolve(),
        network=args.network,
        slow=args.slow,
        clone_dir=args.clone_dir.resolve() if args.clone_dir else None,
    )
    print(f"Reviewing {ctx.repo} ({len(checks)} checks)", file=sys.stderr)
    rows = execute(checks, ctx)

    output = render_json(rows, ctx) if args.json else render_markdown(rows, ctx)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf-8")
        print(f"\nReport written to {args.report}", file=sys.stderr)
    else:
        print(output)

    failures = [r for _, r, _ in rows if r.status == FAIL]
    print(
        f"{len(failures)} FAIL of {len(rows)} checks run",
        file=sys.stderr,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
