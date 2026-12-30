"""Offline unit tests for manifest loading, checksums and cache lookup."""

import hashlib
from pathlib import Path

import pytest
import yaml

from nanotox_workbench.data_loader import (
    ManifestSource,
    cache_status,
    enforce_origin,
    load_manifest,
    resolve_cache_path,
    verify_sha256,
)

REAL_MANIFEST = Path(__file__).parents[2] / "data" / "manifests" / "v01_sources.yaml"


def _record(**overrides: str) -> dict[str, str]:
    record = {
        "source_id": "toy",
        "name": "Toy source",
        "url": "https://example.invalid/toy",
        "licence": "CC0-1.0",
        "redistribution": "fetch_on_demand",
        "data_origin": "unit_test_synthetic",
        "real_vs_synthetic": "unit_test_synthetic",
        "sha256": "pending_fetch",
        "verification_status": "verified",
    }
    return record | overrides


def _write_manifest(path: Path, body: object) -> Path:
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


def test_checksum_mismatch_returns_false(tmp_path: Path) -> None:
    target = tmp_path / "blob"
    target.write_bytes(b"abc")
    assert verify_sha256(target, "0" * 64) is False
    assert verify_sha256(target, "not-a-digest") is False


def test_pending_fetch_is_never_verified(tmp_path: Path) -> None:
    target = tmp_path / "blob"
    target.write_bytes(b"abc")
    with pytest.raises(ValueError, match="pending_fetch"):
        verify_sha256(target, "pending_fetch")


@pytest.mark.parametrize(
    "body",
    [
        {"schema_version": 1},
        {"schema_version": 1, "sources": [_record(redistribution="mirror")]},
    ],
)
def test_malformed_manifest_raises(tmp_path: Path, body: dict) -> None:
    with pytest.raises(ValueError):
        load_manifest(_write_manifest(tmp_path / "m.yaml", body))


def test_unparseable_yaml_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "m.yaml"
    path.write_text("sources: [", encoding="utf-8")
    with pytest.raises(ValueError):
        load_manifest(path)


def test_duplicate_source_id_raises(tmp_path: Path) -> None:
    body = {"schema_version": 1, "sources": [_record(), _record()]}
    with pytest.raises(ValueError, match="duplicate source_id"):
        load_manifest(_write_manifest(tmp_path / "m.yaml", body))


def test_cache_hit_and_miss_offline(tmp_path: Path) -> None:
    payload = b"cached bytes"
    source = ManifestSource(**_record(sha256=hashlib.sha256(payload).hexdigest()))
    assert cache_status(source, tmp_path) == "miss"
    (tmp_path / source.source_id).write_bytes(payload)
    assert cache_status(source, tmp_path) == "hit"
    assert cache_status(ManifestSource(**_record()), tmp_path) == "miss"


@pytest.mark.parametrize("source_id", ["../x", "a/b", "a\\b", "..", ".", "", "C:x"])
def test_resolve_cache_path_rejects_traversal(tmp_path: Path, source_id: str) -> None:
    with pytest.raises(ValueError):
        resolve_cache_path(source_id, tmp_path)


def test_synthetic_origin_rejected_outside_unit_tests() -> None:
    source = ManifestSource(**_record())
    with pytest.raises(ValueError):
        enforce_origin(source, in_unit_test=False)
    enforce_origin(source, in_unit_test=True)


def test_real_manifest_loads() -> None:
    assert len(load_manifest(REAL_MANIFEST).sources) == 27
