"""Command-line interface for the nanotoxicity workbench.

``nanotox doctor`` is the clean-machine verifier: it checks the Python version,
a fixed RDKit conformer smoke test, and that the v0.1 data manifest is readable.
"""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

MANIFEST_PATH = Path("data/manifests/v01_sources.yaml")

CheckResult = dict[str, str]


def _result(name: str, passed: bool, detail: str) -> CheckResult:
    return {"name": name, "status": "pass" if passed else "fail", "detail": detail}


def _check_python_version() -> CheckResult:
    version = ".".join(str(part) for part in sys.version_info[:3])
    passed = sys.version_info >= (3, 12)
    return _result("python_version", passed, f"python {version} (requires >=3.12)")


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


CHECKS: list[Callable[[], CheckResult]] = [
    _check_python_version,
    _check_rdkit_smoke,
    _check_manifest,
]


def _run_doctor(as_json: bool) -> int:
    checks = [check() for check in CHECKS]
    status = "pass" if all(c["status"] == "pass" for c in checks) else "fail"
    if as_json:
        payload = {"tool": "nanotox doctor", "status": status, "checks": checks}
        print(json.dumps(payload))
    else:
        for check in checks:
            print(f"[{check['status']}] {check['name']}: {check['detail']}")
    return 0 if status == "pass" else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nanotox", description="Nanotoxicity workbench CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    doctor = subparsers.add_parser("doctor", help="verify the local installation")
    doctor.add_argument("--json", action="store_true", help="print a single JSON status object")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point. ``argv=None`` reads ``sys.argv[1:]``. Returns the exit code."""
    args = _build_parser().parse_args(argv)
    if args.command == "doctor":
        return _run_doctor(as_json=args.json)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
