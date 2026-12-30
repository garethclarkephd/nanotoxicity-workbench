"""Unit tests for ``nanotox doctor`` (src/nanotox_workbench/cli.py)."""

import json
import sys
import types
from pathlib import Path

import pytest

from nanotox_workbench import cli

LOADER_MODULE = "nanotox_workbench.data_loader"


def _fake_loader(n_sources: int = 3, raises: Exception | None = None) -> types.ModuleType:
    """Stand-in for data_loader so these tests do not depend on its implementation."""
    module = types.ModuleType(LOADER_MODULE)

    def load_manifest(path: Path) -> types.SimpleNamespace:
        if raises is not None:
            raise raises
        return types.SimpleNamespace(sources=[{"source_id": f"s{i}"} for i in range(n_sources)])

    module.load_manifest = load_manifest  # type: ignore[attr-defined]
    return module


def _write_manifest(tmp_path: Path) -> Path:
    manifest = tmp_path / "v01_sources.yaml"
    manifest.write_text("sources: []\n", encoding="utf-8")
    return manifest


def _checks_by_name(payload: dict) -> dict[str, dict]:
    return {check["name"]: check for check in payload["checks"]}


def test_doctor_json_schema_and_exit_code_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "MANIFEST_PATH", _write_manifest(tmp_path))
    monkeypatch.setitem(sys.modules, LOADER_MODULE, _fake_loader(n_sources=3))

    rc = cli.main(["doctor", "--json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert set(payload) == {"tool", "status", "checks"}
    assert payload["tool"] == "nanotox doctor"
    assert payload["status"] == "pass"
    assert [c["name"] for c in payload["checks"]] == [
        "python_version",
        "rdkit_etkdgv3_smoke",
        "manifest_readable",
    ]
    for check in payload["checks"]:
        assert set(check) == {"name", "status", "detail"}
        assert check["status"] == "pass"
        assert isinstance(check["detail"], str) and check["detail"]
    assert "3 sources" in _checks_by_name(payload)["manifest_readable"]["detail"]


def test_forced_manifest_failure_returns_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "MANIFEST_PATH", _write_manifest(tmp_path))
    monkeypatch.setitem(
        sys.modules, LOADER_MODULE, _fake_loader(raises=ValueError("checksum mismatch"))
    )

    rc = cli.main(["doctor", "--json"])

    assert rc == 1
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["status"] == "fail"
    manifest_check = _checks_by_name(payload)["manifest_readable"]
    assert manifest_check["status"] == "fail"
    assert "checksum mismatch" in manifest_check["detail"]


def test_missing_manifest_file_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "MANIFEST_PATH", tmp_path / "absent.yaml")

    rc = cli.main(["doctor", "--json"])

    assert rc == 1
    payload = json.loads(capsys.readouterr().out.strip())
    assert _checks_by_name(payload)["manifest_readable"]["status"] == "fail"


def test_rdkit_etkdgv3_smoke_passes():
    result = cli._check_rdkit_smoke()

    assert result["name"] == "rdkit_etkdgv3_smoke"
    assert result["status"] == "pass", result["detail"]


def test_real_manifest_readable_when_present():
    real_manifest = Path("data/manifests/v01_sources.yaml")
    if not real_manifest.is_file():
        pytest.skip("real v0.1 manifest not present")
    pytest.importorskip(LOADER_MODULE)

    result = cli._check_manifest(real_manifest)

    assert result["status"] == "pass", result["detail"]
