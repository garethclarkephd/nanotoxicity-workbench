"""Offline manifest parsing, checksum verification and cache lookup.

Nothing here downloads data or touches the network.
"""

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from nanotox_workbench.schemas.verification import DataOrigin, assert_origin_allowed

_PENDING = "pending_fetch"
_DIGEST = re.compile(r"[0-9a-fA-F]{64}")
_CHUNK_BYTES = 1024 * 1024
_DEFAULT_CACHE_ROOT = Path("data/cache")


class ManifestSource(BaseModel):
    """One external dataset or structure listed in a source manifest."""

    model_config = ConfigDict(extra="allow")

    source_id: str
    name: str
    url: str
    licence: str
    redistribution: Literal["vendored_small", "fetch_on_demand"]
    data_origin: DataOrigin
    real_vs_synthetic: str
    sha256: str
    verification_status: str


class Manifest(BaseModel):
    """A versioned list of sources with unique identifiers."""

    schema_version: int
    sources: list[ManifestSource]

    @model_validator(mode="after")
    def _unique_source_ids(self) -> "Manifest":
        counts = Counter(source.source_id for source in self.sources)
        duplicates = sorted(source_id for source_id, n in counts.items() if n > 1)
        if duplicates:
            msg = f"duplicate source_id: {', '.join(duplicates)}"
            raise ValueError(msg)
        return self


def load_manifest(path: Path) -> Manifest:
    """Parse and validate a YAML manifest, raising ValueError if it is invalid."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        msg = f"invalid YAML in manifest {path.name}: {exc}"
        raise ValueError(msg) from exc
    return Manifest.model_validate(raw)


def verify_sha256(file_path: Path, expected: str) -> bool:
    """Return True only when the file matches a real 64-hex-digit SHA-256."""
    if expected == _PENDING:
        msg = "sha256 is pending_fetch; there is no digest to verify against"
        raise ValueError(msg)
    if not _DIGEST.fullmatch(expected):
        return False
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest() == expected.lower()


def resolve_cache_path(source_id: str, cache_root: Path = _DEFAULT_CACHE_ROOT) -> Path:
    """Return the cache location for a source, rejecting path traversal."""
    # ":" blocks Windows drive-relative names such as "C:x", which escape cache_root.
    if source_id in ("", ".") or ".." in source_id or any(c in source_id for c in "/\\:"):
        msg = f"unsafe source_id: {source_id!r}"
        raise ValueError(msg)
    return cache_root / source_id


def cache_status(source: ManifestSource, cache_root: Path) -> Literal["hit", "miss"]:
    """Report a hit only for a cached file that passes checksum verification."""
    path = resolve_cache_path(source.source_id, cache_root)
    if source.sha256 == _PENDING or not path.is_file():
        return "miss"
    return "hit" if verify_sha256(path, source.sha256) else "miss"


def enforce_origin(source: ManifestSource, *, in_unit_test: bool) -> None:
    """Raise ValueError if the source's data origin is not allowed in this context."""
    assert_origin_allowed(source.data_origin, in_unit_test=in_unit_test)
