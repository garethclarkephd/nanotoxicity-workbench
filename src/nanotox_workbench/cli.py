"""Command-line interface for the nanotoxicity workbench.

``nanotox doctor`` is the clean-machine verifier: it checks the Python version,
the MCP tool registry, a fixed RDKit conformer smoke test, that the v0.1 data
manifest is readable and how many structure files are cached. ``nanotox fetch``
downloads manifest sources into the local cache on demand.
"""

import argparse
import compileall
import importlib.util
import json
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path

import yaml

MANIFEST_PATH = Path("data/manifests/v01_sources.yaml")
CACHE_DIR = Path("data/cache")
STRUCTURE_PREFIXES = ("afdb_", "rcsb_pdb_")
HEAVY_MODULES = ("numpy", "scipy", "sklearn", "rdkit", "shap")
BYTECODE_PACKAGES = ("nanotox_workbench", "mcp", "pydantic")
_FETCH_TIMEOUT_S = 60
_PENDING = "pending_fetch"

CheckResult = dict[str, str]


def _result(name: str, passed: bool, detail: str) -> CheckResult:
    return {"name": name, "status": "pass" if passed else "fail", "detail": detail}


def _check_python_version() -> CheckResult:
    version = ".".join(str(part) for part in sys.version_info[:3])
    passed = sys.version_info >= (3, 12)
    return _result("python_version", passed, f"python {version} (requires >=3.12)")


def _check_mcp_registry() -> CheckResult:
    name = "mcp_tool_registry"
    # Snapshot first: the zero-heavy-import claim only holds if nothing loaded them earlier.
    preloaded = {mod for mod in HEAVY_MODULES if mod in sys.modules}
    try:
        import asyncio

        from nanotox_workbench import mcp_server

        tools = asyncio.run(mcp_server.build_server().list_tools())
        registered = [tool.name for tool in tools]
        expected = list(mcp_server.TOOL_NAMES)
    except Exception as exc:  # noqa: BLE001 - doctor reports any failure instead of crashing
        return _result(name, False, f"{type(exc).__name__}: {exc}")
    if len(expected) != 10 or sorted(registered) != sorted(expected):
        missing = sorted(set(expected) - set(registered))
        extra = sorted(set(registered) - set(expected))
        return _result(
            name,
            False,
            f"{len(registered)} tools registered, expected 10 (missing={missing}, extra={extra})",
        )
    eager = sorted(mod for mod in HEAVY_MODULES if mod in sys.modules and mod not in preloaded)
    if eager:
        return _result(name, False, f"building the server eagerly imported: {', '.join(eager)}")
    if len(preloaded) == len(HEAVY_MODULES):
        note = "lazy-import check skipped (heavy modules already loaded)"
    else:
        note = "no heavy stacks imported"
    return _result(name, True, f"10 tools registered; {note}")


def _check_rdkit_smoke() -> CheckResult:
    name = "rdkit_etkdgv3_smoke"
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles("CCO")
        if mol is None:
            return _result(name, False, "MolFromSmiles('CCO') returned None")
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        return_code = AllChem.EmbedMolecule(mol, params)
    except (ImportError, RuntimeError, TypeError, ValueError) as exc:  # report, don't crash
        return _result(name, False, f"{type(exc).__name__}: {exc}")
    return _result(name, return_code == 0, f"EmbedMolecule(CCO) returned {return_code}")


def _check_manifest(path: Path | None = None) -> CheckResult:
    name = "manifest_readable"
    manifest_path = path if path is not None else MANIFEST_PATH
    label = manifest_path.as_posix()
    if not manifest_path.is_file():
        return _result(name, False, f"manifest not found: {label}")
    try:
        from nanotox_workbench.data_loader import load_manifest

        manifest = load_manifest(manifest_path)
    except (ImportError, KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        return _result(name, False, f"{type(exc).__name__}: {exc}")
    return _result(name, True, f"{len(manifest.sources)} sources in {label}")


def _check_afdb_cache(
    manifest_path: Path | None = None, cache_dir: Path | None = None
) -> CheckResult:
    """Count verified AlphaFold DB / PDB structure files; a cold cache is not a failure."""
    name = "afdb_cache"
    manifest_path = manifest_path if manifest_path is not None else MANIFEST_PATH
    cache_dir = cache_dir if cache_dir is not None else CACHE_DIR
    if not manifest_path.is_file():
        return _result(name, False, f"manifest not found: {manifest_path.as_posix()}")
    try:
        from nanotox_workbench.data_loader import cache_status, load_manifest

        sources = [
            src
            for src in load_manifest(manifest_path).sources
            if src.source_id.startswith(STRUCTURE_PREFIXES)
        ]
        cached = sum(1 for src in sources if cache_status(src, cache_dir) == "hit")
    except (ImportError, KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        return _result(name, False, f"{type(exc).__name__}: {exc}")
    return _result(
        name,
        True,
        f"{cached}/{len(sources)} structure files cached "
        "(offline fetch on demand via 'nanotox fetch')",
    )


CHECKS: list[Callable[[], CheckResult]] = [
    _check_python_version,
    _check_mcp_registry,  # before RDKit so the lazy-import check sees a fresh interpreter
    _check_rdkit_smoke,
    _check_manifest,
    _check_afdb_cache,
]


def _compile_bytecode() -> dict[str, dict[str, str]]:
    """Pre-compile installed packages, reporting per package and skipping missing ones."""
    report: dict[str, dict[str, str]] = {}
    for package in BYTECODE_PACKAGES:
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError):
            spec = None
        locations = list(spec.submodule_search_locations or []) if spec else []
        if not locations:
            report[package] = {"status": "skipped", "detail": "package not installed"}
            continue
        ok = all(compileall.compile_dir(loc, quiet=1) for loc in locations)
        report[package] = {"status": "pass" if ok else "fail", "detail": ", ".join(locations)}
    return report


def _run_doctor(as_json: bool, compile_bytecode: bool = False) -> int:
    checks = [check() for check in CHECKS]
    status = "pass" if all(c["status"] == "pass" for c in checks) else "fail"
    bytecode = _compile_bytecode() if compile_bytecode else None
    if bytecode is not None and any(v["status"] == "fail" for v in bytecode.values()):
        status = "fail"
    if as_json:
        payload: dict[str, object] = {"tool": "nanotox doctor", "status": status, "checks": checks}
        if bytecode is not None:
            payload["bytecode"] = bytecode
        print(json.dumps(payload))
    else:
        for check in checks:
            print(f"[{check['status']}] {check['name']}: {check['detail']}")
        for package, info in (bytecode or {}).items():
            print(f"[{info['status']}] compile_bytecode {package}: {info['detail']}")
    return 0 if status == "pass" else 1


def _download(url: str) -> bytes:
    """Fetch one URL over http(s). Kept separate so tests can replace it."""
    if not url.startswith(("https://", "http://")):
        msg = f"unsupported URL scheme: {url}"
        raise ValueError(msg)
    with urllib.request.urlopen(url, timeout=_FETCH_TIMEOUT_S) as response:
        return response.read()


def _fetch_one(source, cache_dir: Path) -> dict[str, str]:
    from nanotox_workbench.data_loader import cache_status, resolve_cache_path, verify_sha256

    entry = {"source_id": source.source_id}
    if cache_status(source, cache_dir) == "hit":
        return {**entry, "status": "cached", "detail": "checksum already verified"}
    pending = source.sha256 == _PENDING
    partial: Path | None = None
    try:
        target = resolve_cache_path(source.source_id, cache_dir)
        data = _download(source.url)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(data)
        if not pending and not verify_sha256(partial, source.sha256):
            partial.unlink()
            return {**entry, "status": "failed", "detail": "sha256 mismatch; file discarded"}
        partial.replace(target)
    except (OSError, ValueError) as exc:  # URLError is an OSError
        if partial is not None:
            partial.unlink(missing_ok=True)
        return {**entry, "status": "failed", "detail": f"{type(exc).__name__}: {exc}"}
    detail = "downloaded (manifest sha256 pending, not verified)" if pending else "downloaded"
    return {**entry, "status": "downloaded", "detail": detail}


def _run_fetch(
    source_ids: list[str], fetch_all: bool, manifest_path: Path, cache_dir: Path, as_json: bool
) -> int:
    from nanotox_workbench.data_loader import load_manifest

    if not source_ids and not fetch_all:
        print("nanotox fetch: pass --source <id> (repeatable) or --all", file=sys.stderr)
        return 2
    try:
        manifest = load_manifest(manifest_path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"nanotox fetch: cannot read manifest {manifest_path}: {exc}", file=sys.stderr)
        return 2
    by_id = {src.source_id: src for src in manifest.sources}
    unknown = [sid for sid in source_ids if sid not in by_id]
    if unknown:
        print(f"nanotox fetch: unknown source id: {', '.join(unknown)}", file=sys.stderr)
        return 2
    selected = list(by_id.values()) if fetch_all else [by_id[sid] for sid in source_ids]
    results = [_fetch_one(src, cache_dir) for src in selected]
    status = "fail" if any(r["status"] == "failed" for r in results) else "pass"
    if as_json:
        print(json.dumps({"tool": "nanotox fetch", "status": status, "results": results}))
    else:
        for r in results:
            print(f"[{r['status']}] {r['source_id']}: {r['detail']}")
    return 0 if status == "pass" else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nanotox", description="Nanotoxicity workbench CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    doctor = subparsers.add_parser("doctor", help="verify the local installation")
    doctor.add_argument("--json", action="store_true", help="print a single JSON status object")
    doctor.add_argument(
        "--compile-bytecode",
        action="store_true",
        help="pre-compile nanotox_workbench, mcp and pydantic to speed up cold starts",
    )
    fetch = subparsers.add_parser(
        "fetch", help="download manifest sources into the local cache (needs network)"
    )
    fetch.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="ID",
        help="source_id to fetch; repeat the flag for several sources",
    )
    fetch.add_argument("--all", action="store_true", help="fetch every source in the manifest")
    fetch.add_argument("--manifest", type=Path, default=None, help="manifest YAML to read")
    fetch.add_argument("--cache-dir", type=Path, default=None, help="cache directory to fill")
    fetch.add_argument("--json", action="store_true", help="print a single JSON result object")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point. ``argv=None`` reads ``sys.argv[1:]``. Returns the exit code."""
    args = _build_parser().parse_args(argv)
    if args.command == "doctor":
        return _run_doctor(as_json=args.json, compile_bytecode=args.compile_bytecode)
    if args.command == "fetch":
        return _run_fetch(
            args.source,
            args.all,
            args.manifest if args.manifest is not None else MANIFEST_PATH,
            args.cache_dir if args.cache_dir is not None else CACHE_DIR,
            args.json,
        )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
