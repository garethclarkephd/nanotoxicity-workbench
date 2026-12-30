"""Unit tests for ``nanotox doctor`` and ``nanotox fetch`` (src/nanotox_workbench/cli.py)."""

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from nanotox_workbench import cli

LOADER_MODULE = "nanotox_workbench.data_loader"
CHECK_NAMES = [
    "python_version",
    "mcp_tool_registry",
    "rdkit_etkdgv3_smoke",
    "manifest_readable",
    "afdb_cache",
]


def _fake_loader(n_sources: int = 3, raises: Exception | None = None) -> types.ModuleType:
    """Stand-in for data_loader so these tests do not depend on its implementation."""
    module = types.ModuleType(LOADER_MODULE)

    def load_manifest(path: Path) -> types.SimpleNamespace:
        if raises is not None:
            raise raises
        sources = [
            types.SimpleNamespace(source_id=f"afdb_s{i}", sha256="pending_fetch", url="")
            for i in range(n_sources)
        ]
        return types.SimpleNamespace(sources=sources)

    module.load_manifest = load_manifest  # type: ignore[attr-defined]
    module.cache_status = lambda source, cache_root: "miss"  # type: ignore[attr-defined]
    return module


def _write_manifest(tmp_path: Path) -> Path:
    manifest = tmp_path / "v01_sources.yaml"
    manifest.write_text("sources: []\n", encoding="utf-8")
    return manifest


def _checks_by_name(payload: dict) -> dict[str, dict]:
    return {check["name"]: check for check in payload["checks"]}


def _real_manifest(tmp_path: Path, payloads: dict[str, bytes], extra: str = "") -> Path:
    """A valid manifest whose sha256 values match the given payloads."""
    lines = ["schema_version: 1", "sources:"]
    for source_id, data in payloads.items():
        lines += [
            f"  - source_id: {source_id}",
            f"    name: {source_id}",
            f"    url: https://example.invalid/{source_id}",
            "    licence: CC0",
            "    redistribution: fetch_on_demand",
            "    data_origin: real_public",
            "    real_vs_synthetic: real_public",
            f"    sha256: {hashlib.sha256(data).hexdigest()}",
            "    verification_status: verified",
        ]
    path = tmp_path / "manifest.yaml"
    path.write_text("\n".join(lines) + "\n" + extra, encoding="utf-8")
    return path


def _doctor_env(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cli, "MANIFEST_PATH", _write_manifest(tmp_path))
    monkeypatch.setattr(cli, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setitem(sys.modules, LOADER_MODULE, _fake_loader(n_sources=3))


def test_doctor_json_schema_and_exit_code_zero(tmp_path, monkeypatch, capsys):
    _doctor_env(tmp_path, monkeypatch)

    rc = cli.main(["doctor", "--json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert set(payload) == {"tool", "status", "checks"}
    assert payload["tool"] == "nanotox doctor"
    assert payload["status"] == "pass"
    assert [c["name"] for c in payload["checks"]] == CHECK_NAMES
    for check in payload["checks"]:
        assert set(check) == {"name", "status", "detail"}
        assert check["status"] == "pass", check
        assert isinstance(check["detail"], str) and check["detail"]
    assert "3 sources" in _checks_by_name(payload)["manifest_readable"]["detail"]


def test_forced_manifest_failure_returns_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "MANIFEST_PATH", _write_manifest(tmp_path))
    monkeypatch.setattr(cli, "CACHE_DIR", tmp_path / "cache")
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
    monkeypatch.setattr(cli, "CACHE_DIR", tmp_path / "cache")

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


def test_mcp_registry_runs_before_rdkit_smoke():
    names = [check.__name__ for check in cli.CHECKS]

    assert names.index("_check_mcp_registry") < names.index("_check_rdkit_smoke")


def test_mcp_registry_passes_with_ten_tools():
    result = cli._check_mcp_registry()

    assert result["name"] == "mcp_tool_registry"
    assert result["status"] == "pass", result["detail"]
    assert "10 tools" in result["detail"]


def test_mcp_registry_fails_on_missing_tool(monkeypatch):
    from nanotox_workbench import mcp_server

    monkeypatch.setattr(mcp_server, "TOOL_NAMES", (*mcp_server.TOOL_NAMES, "ghost_tool"))

    result = cli._check_mcp_registry()

    assert result["status"] == "fail"
    assert "ghost_tool" in result["detail"]


def test_mcp_registry_fails_when_build_server_imports_heavy_stack(monkeypatch):
    from nanotox_workbench import mcp_server

    real_build = mcp_server.build_server
    for mod in cli.HEAVY_MODULES:
        monkeypatch.delitem(sys.modules, mod, raising=False)

    def eager_build():
        monkeypatch.setitem(sys.modules, "scipy", types.ModuleType("scipy"))
        return real_build()

    monkeypatch.setattr(mcp_server, "build_server", eager_build)

    result = cli._check_mcp_registry()

    assert result["status"] == "fail"
    assert "scipy" in result["detail"]


def test_mcp_registry_skips_lazy_check_when_heavy_modules_preloaded(monkeypatch):
    for mod in cli.HEAVY_MODULES:
        monkeypatch.setitem(sys.modules, mod, sys.modules.get(mod, types.ModuleType(mod)))

    result = cli._check_mcp_registry()

    assert result["status"] == "pass", result["detail"]
    assert "skipped" in result["detail"]


def test_afdb_cache_fresh_clone_passes_with_real_total(tmp_path):
    real_manifest = Path("data/manifests/v01_sources.yaml")
    if not real_manifest.is_file():
        pytest.skip("real v0.1 manifest not present")

    from nanotox_workbench.data_loader import load_manifest

    expected_total = sum(
        1
        for src in load_manifest(real_manifest).sources
        if src.source_id.startswith(cli.STRUCTURE_PREFIXES)
    )
    result = cli._check_afdb_cache(real_manifest, tmp_path / "absent-cache")

    assert result["name"] == "afdb_cache"
    assert result["status"] == "pass", result["detail"]
    assert result["detail"].startswith(f"0/{expected_total} structure files cached")
    assert "nanotox fetch" in result["detail"]


def test_afdb_cache_counts_only_verified_structure_files(tmp_path):
    good, other = b"cif-one", b"not-a-structure"
    manifest = _real_manifest(
        tmp_path,
        {"afdb_one": good, "rcsb_pdb_two": b"cif-two", "cod_three": other},
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "afdb_one").write_bytes(good)
    (cache / "rcsb_pdb_two").write_bytes(b"corrupt")  # checksum mismatch is a miss
    (cache / "cod_three").write_bytes(other)  # not a structure entry

    result = cli._check_afdb_cache(manifest, cache)

    assert result["status"] == "pass"
    assert result["detail"].startswith("1/2 structure files cached")


def test_afdb_cache_empty_directory_passes(tmp_path):
    manifest = _real_manifest(tmp_path, {"afdb_one": b"x"})
    cache = tmp_path / "cache"
    cache.mkdir()

    result = cli._check_afdb_cache(manifest, cache)

    assert result["status"] == "pass"
    assert result["detail"].startswith("0/1 structure files cached")


def test_doctor_without_flag_has_no_bytecode_section(tmp_path, monkeypatch, capsys):
    _doctor_env(tmp_path, monkeypatch)

    cli.main(["doctor", "--json"])

    assert "bytecode" not in json.loads(capsys.readouterr().out.strip())


def test_compile_bytecode_reports_each_package_and_skips_missing(tmp_path, monkeypatch, capsys):
    _doctor_env(tmp_path, monkeypatch)
    compiled: list[str] = []

    def fake_compile_dir(path, quiet=0, **kwargs):
        compiled.append(str(path))
        return True

    monkeypatch.setattr(cli, "BYTECODE_PACKAGES", ("nanotox_workbench", "no_such_pkg_xyz"))
    monkeypatch.setattr(cli.compileall, "compile_dir", fake_compile_dir)

    rc = cli.main(["doctor", "--json", "--compile-bytecode"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["bytecode"]["nanotox_workbench"]["status"] == "pass"
    assert payload["bytecode"]["no_such_pkg_xyz"]["status"] == "skipped"
    assert len(compiled) == 1 and "nanotox_workbench" in compiled[0]


def test_compile_bytecode_failure_fails_doctor(tmp_path, monkeypatch, capsys):
    _doctor_env(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "BYTECODE_PACKAGES", ("nanotox_workbench",))
    monkeypatch.setattr(cli.compileall, "compile_dir", lambda *a, **k: False)

    rc = cli.main(["doctor", "--json", "--compile-bytecode"])

    assert rc == 1
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["bytecode"]["nanotox_workbench"]["status"] == "fail"


def test_compile_bytecode_text_output(tmp_path, monkeypatch, capsys):
    _doctor_env(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "BYTECODE_PACKAGES", ("nanotox_workbench",))
    monkeypatch.setattr(cli.compileall, "compile_dir", lambda *a, **k: True)

    cli.main(["doctor", "--compile-bytecode"])

    assert "compile_bytecode nanotox_workbench" in capsys.readouterr().out


# --- nanotox fetch (all network access is mocked) ---------------------------------


@pytest.fixture
def no_network(monkeypatch):
    def _blocked(url, *args, **kwargs):
        raise AssertionError(f"unexpected network access: {url}")

    monkeypatch.setattr(cli.urllib.request, "urlopen", _blocked)


def test_fetch_requires_source_or_all(tmp_path, capsys, no_network):
    manifest = _real_manifest(tmp_path, {"afdb_one": b"x"})

    rc = cli.main(["fetch", "--manifest", str(manifest), "--cache-dir", str(tmp_path / "c")])

    assert rc == 2
    assert "--source" in capsys.readouterr().err


def test_fetch_unknown_source_id_errors(tmp_path, capsys, no_network):
    manifest = _real_manifest(tmp_path, {"afdb_one": b"x"})

    rc = cli.main(
        ["fetch", "--source", "nope", "--manifest", str(manifest), "--cache-dir", str(tmp_path)]
    )

    assert rc == 2
    assert "unknown source id: nope" in capsys.readouterr().err


def test_fetch_downloads_verifies_and_writes_cache(tmp_path, monkeypatch, capsys):
    data = b"structure bytes"
    manifest = _real_manifest(tmp_path, {"afdb_one": data, "afdb_two": b"other"})
    cache = tmp_path / "cache"
    seen: list[str] = []

    def fake_download(url: str) -> bytes:
        seen.append(url)
        return data

    monkeypatch.setattr(cli, "_download", fake_download)

    rc = cli.main(
        ["fetch", "--source", "afdb_one", "--manifest", str(manifest),
         "--cache-dir", str(cache), "--json"]
    )  # fmt: skip

    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["tool"] == "nanotox fetch"
    assert payload["status"] == "pass"
    assert payload["results"] == [
        {"source_id": "afdb_one", "status": "downloaded", "detail": "downloaded"}
    ]
    assert (cache / "afdb_one").read_bytes() == data
    assert not (cache / "afdb_two").exists()
    assert seen == ["https://example.invalid/afdb_one"]


def test_fetch_checksum_mismatch_discards_file(tmp_path, monkeypatch, capsys):
    manifest = _real_manifest(tmp_path, {"afdb_one": b"expected"})
    cache = tmp_path / "cache"
    monkeypatch.setattr(cli, "_download", lambda url: b"tampered")

    rc = cli.main(["fetch", "--all", "--manifest", str(manifest), "--cache-dir", str(cache)])

    assert rc == 1
    assert "sha256 mismatch" in capsys.readouterr().out
    assert list(cache.iterdir()) == []


def test_fetch_skips_verified_cache_hits(tmp_path, monkeypatch, capsys):
    data = b"already here"
    manifest = _real_manifest(tmp_path, {"afdb_one": data})
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "afdb_one").write_bytes(data)

    def _no_download(url: str) -> bytes:
        raise AssertionError("cache hit must not download")

    monkeypatch.setattr(cli, "_download", _no_download)

    rc = cli.main(["fetch", "--all", "--manifest", str(manifest), "--cache-dir", str(cache)])

    assert rc == 0
    assert "[cached] afdb_one" in capsys.readouterr().out


def test_fetch_all_reports_download_errors_as_failure(tmp_path, monkeypatch, capsys):
    manifest = _real_manifest(tmp_path, {"afdb_one": b"x"})

    def offline(url: str) -> bytes:
        raise OSError("network unreachable")

    monkeypatch.setattr(cli, "_download", offline)

    rc = cli.main(
        [
            "fetch",
            "--all",
            "--manifest",
            str(manifest),
            "--cache-dir",
            str(tmp_path / "c"),
            "--json",
        ]
    )

    assert rc == 1
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["status"] == "fail"
    assert "network unreachable" in payload["results"][0]["detail"]


def test_download_rejects_non_http_scheme(no_network):
    with pytest.raises(ValueError, match="unsupported URL scheme"):
        cli._download("file:///etc/passwd")


def test_doctor_plain_text_output(tmp_path, monkeypatch, capsys):
    _doctor_env(tmp_path, monkeypatch)

    rc = cli.main(["doctor"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "[pass]" in out
    assert "manifest_readable" in out


def test_fetch_missing_manifest_exits_two(tmp_path, capsys):
    rc = cli.main(
        [
            "fetch",
            "--all",
            "--manifest",
            str(tmp_path / "missing.yaml"),
            "--cache-dir",
            str(tmp_path),
        ]
    )

    assert rc == 2
    assert "cannot read manifest" in capsys.readouterr().err


def test_fetch_pending_sha256_downloads_without_verification(tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "pending.yaml"
    manifest.write_text(
        """
schema_version: 1
sources:
  - source_id: afdb_pending
    name: pending
    url: https://example.invalid/afdb_pending
    licence: CC-BY-4.0
    redistribution: fetch_on_demand
    data_origin: real_public
    real_vs_synthetic: real_public
    sha256: pending_fetch
    verification_status: pending
""".strip()
        + "\n",
        encoding="utf-8",
    )
    cache = tmp_path / "cache"
    monkeypatch.setattr(cli, "_download", lambda url: b"pending-bytes")

    rc = cli.main(
        ["fetch", "--all", "--manifest", str(manifest), "--cache-dir", str(cache), "--json"]
    )

    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["results"][0]["status"] == "downloaded"
    assert "not verified" in payload["results"][0]["detail"]
    assert (cache / "afdb_pending").read_bytes() == b"pending-bytes"


def test_fetch_cleans_up_partial_file_on_replace_failure(tmp_path, monkeypatch, capsys):
    manifest = _real_manifest(tmp_path, {"afdb_one": b"expected"})
    cache = tmp_path / "cache"
    monkeypatch.setattr(cli, "_download", lambda url: b"expected")
    real_replace = Path.replace

    def fail_replace(self, target):
        if self.name.endswith(".part"):
            raise OSError("disk full")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_replace)

    rc = cli.main(["fetch", "--all", "--manifest", str(manifest), "--cache-dir", str(cache)])

    assert rc == 1
    assert "disk full" in capsys.readouterr().out
    assert list(cache.iterdir()) == []


def test_nanotox_console_script_subprocess(tmp_path):
    import shutil
    import subprocess
    import sys

    bin_dir = Path(sys.executable).parent
    candidates = [bin_dir / "nanotox.exe", bin_dir / "nanotox"]
    exe_path = next((p for p in candidates if p.is_file()), None)
    exe = str(exe_path) if exe_path is not None else shutil.which("nanotox")
    if exe is None:
        pytest.skip("nanotox console script not installed in active environment")

    proc = subprocess.run(
        [exe, "doctor", "--json"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert payload["status"] == "pass"

    missing = subprocess.run(
        [exe, "fetch", "--all", "--manifest", str(tmp_path / "absent.yaml")],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert missing.returncode == 2
    assert "cannot read manifest" in missing.stderr
