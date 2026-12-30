"""Deterministic QC guardrails and FAIR Parquet/JSON-LD bundle I/O for v0.1 modalities."""

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Any

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from nanotox_workbench.data_loader import verify_sha256
from nanotox_workbench.schemas.characterization import (
    XRD_WAVELENGTH_ANGSTROM,
    AssayType,
    BioassayRecord,
    DLSZetaRecord,
    RadiationSource,
    TEMRecord,
    XRDRecord,
)
from nanotox_workbench.schemas.verification import (
    CheckStatus,
    DataOrigin,
    VerificationCheck,
    assert_origin_allowed,
)

# Cubic spinel magnetite Fe3O4 (COD:9007644, Fd-3m, ambient pressure).
MAGNETITE_FE3O4_A_ANGSTROM: float = 8.3941
MAGNETITE_FE3O4_311_D_ANGSTROM: float = MAGNETITE_FE3O4_A_ANGSTROM / math.sqrt(3**2 + 1**2 + 1**2)

DEFAULT_XRD_D_TOLERANCE_ANGSTROM: float = 0.05
DEFAULT_DLS_TEM_MAX_DELTA_NM: float = 20.0
DEFAULT_DLS_TEM_MAX_RATIO: float = 1.5

COLORIMETRIC_ASSAYS: frozenset[AssayType] = frozenset(
    {AssayType.MTT, AssayType.LDH, AssayType.HEMOLYSIS}
)
FLUORESCENT_ASSAYS: frozenset[AssayType] = frozenset({AssayType.DCFH_DA})

BUNDLE_MANIFEST_FILENAME: str = "manifest.jsonld"
BUNDLE_SCHEMA_VERSION: str = "1"

_CHUNK_BYTES = 1024 * 1024
_JSONLD_CONTEXT: dict[str, Any] = {
    "schema": "https://schema.org/",
    "nanotox": "https://nanotoxicity-workbench.org/schema/v1/",
    "bundle_id": "schema:identifier",
    "schema_version": "schema:version",
    "data_origin": "nanotox:dataOrigin",
    "tables": "nanotox:tables",
    "qc_checks": "nanotox:qcChecks",
    "path": "schema:contentUrl",
    "row_count": "nanotox:rowCount",
    "sha256": "nanotox:sha256",
}

_TABLE_MODELS: dict[str, type[BaseModel]] = {
    "dls_zeta": DLSZetaRecord,
    "tem": TEMRecord,
    "xrd": XRDRecord,
    "bioassay": BioassayRecord,
}

# Nested/heterogeneous fields stored as JSON strings in Parquet for lossless round-trips.
_JSON_COLUMNS: dict[str, tuple[str, ...]] = {
    "dls_zeta": ("instrument_metadata", "units", "uncertainty", "qc_flags"),
}

NonEmptyStr = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]


class CharacterizationBundle(BaseModel):
    """Validated multimodal characterization bundle ready for FAIR Parquet/JSON-LD storage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bundle_id: NonEmptyStr
    data_origin: DataOrigin
    dls_zeta: list[DLSZetaRecord] = Field(default_factory=list)
    tem: list[TEMRecord] = Field(default_factory=list)
    xrd: list[XRDRecord] = Field(default_factory=list)
    bioassay: list[BioassayRecord] = Field(default_factory=list)
    qc_checks: list[VerificationCheck] = Field(default_factory=list)


def bragg_d_spacing_angstrom(two_theta_deg: float, wavelength_angstrom: float) -> float:
    """Compute interplanar spacing ``d`` (Angstrom) from ``2-theta`` (deg) and wavelength."""
    if not math.isfinite(two_theta_deg) or not (0.0 < two_theta_deg < 180.0):
        msg = f"two_theta_deg must be finite and in (0, 180), got {two_theta_deg!r}"
        raise ValueError(msg)
    if not math.isfinite(wavelength_angstrom) or wavelength_angstrom <= 0.0:
        msg = f"wavelength_angstrom must be finite and > 0, got {wavelength_angstrom!r}"
        raise ValueError(msg)
    return wavelength_angstrom / (2.0 * math.sin(math.radians(two_theta_deg) / 2.0))


def bragg_two_theta_deg(d_spacing_angstrom: float, wavelength_angstrom: float) -> float:
    """Compute Bragg peak position ``2-theta`` (deg) from ``d``-spacing and wavelength."""
    if not math.isfinite(d_spacing_angstrom) or d_spacing_angstrom <= 0.0:
        msg = f"d_spacing_angstrom must be finite and > 0, got {d_spacing_angstrom!r}"
        raise ValueError(msg)
    if not math.isfinite(wavelength_angstrom) or wavelength_angstrom <= 0.0:
        msg = f"wavelength_angstrom must be finite and > 0, got {wavelength_angstrom!r}"
        raise ValueError(msg)
    sin_theta = wavelength_angstrom / (2.0 * d_spacing_angstrom)
    if sin_theta >= 1.0:
        msg = (
            f"no Bragg reflection possible for d_spacing_angstrom={d_spacing_angstrom} "
            f"at wavelength_angstrom={wavelength_angstrom} (sin(theta)={sin_theta:.4f} >= 1)"
        )
        raise ValueError(msg)
    return 2.0 * math.degrees(math.asin(sin_theta))


def check_xrd_wavelength_consistency(
    observed_two_theta_deg: float,
    declared_source: RadiationSource | str,
    reference_d_spacing_angstrom: float = MAGNETITE_FE3O4_311_D_ANGSTROM,
    *,
    tolerance_angstrom: float = DEFAULT_XRD_D_TOLERANCE_ANGSTROM,
    reference_label: str = "Fe3O4 (311) COD:9007644",
) -> VerificationCheck:
    """Back-calculate Bragg d-spacing to catch Co K-alpha vs Cu K-alpha peak mismatches."""
    if not math.isfinite(reference_d_spacing_angstrom) or reference_d_spacing_angstrom <= 0.0:
        msg = (
            "reference_d_spacing_angstrom must be finite and > 0, "
            f"got {reference_d_spacing_angstrom!r}"
        )
        raise ValueError(msg)
    if not math.isfinite(tolerance_angstrom) or tolerance_angstrom <= 0.0:
        msg = f"tolerance_angstrom must be finite and > 0, got {tolerance_angstrom!r}"
        raise ValueError(msg)

    source = RadiationSource(declared_source)
    wavelength = XRD_WAVELENGTH_ANGSTROM[source]
    d_obs = bragg_d_spacing_angstrom(observed_two_theta_deg, wavelength)
    delta_d = abs(d_obs - reference_d_spacing_angstrom)
    passed = delta_d <= tolerance_angstrom

    alt_note = ""
    if not passed:
        for alt_source, alt_wavelength in XRD_WAVELENGTH_ANGSTROM.items():
            if alt_source is source:
                continue
            d_alt = bragg_d_spacing_angstrom(observed_two_theta_deg, alt_wavelength)
            if abs(d_alt - reference_d_spacing_angstrom) <= tolerance_angstrom:
                alt_note = (
                    f"; peak matches {alt_source.value} "
                    f"(lambda={alt_wavelength:.5f} A, d={d_alt:.4f} A)"
                )
                break

    comparison = "<=" if passed else ">"
    return VerificationCheck(
        check_name="xrd_wavelength_consistency",
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        mechanism=(
            "Bragg d-spacing back-calculation d = lambda / (2 sin(theta)) using declared "
            "radiation source wavelength vs reference lattice spacing"
        ),
        trigger_condition=f"|d_obs - d_ref| > {tolerance_angstrom:.3f} A for {reference_label}",
        scientific_rationale=(
            "Confusing Co K-alpha (1.78897 A) with Cu K-alpha (1.5406 A) shifts Fe3O4 (311) "
            "by ~6 deg 2-theta (~41.4 deg vs ~35.4 deg), causing erroneous d-spacings, "
            "misassigned crystal phases, and invalid Scherrer crystallite sizes."
        ),
        measured_vs_threshold=(
            f"source={source.value} (lambda={wavelength:.5f} A), "
            f"2theta={observed_two_theta_deg:.3f} deg -> d_obs={d_obs:.4f} A vs "
            f"d_ref={reference_d_spacing_angstrom:.4f} A "
            f"(|delta|={delta_d:.4f} A {comparison} {tolerance_angstrom:.3f} A){alt_note}"
        ),
    )


def check_dls_vs_tem_delta(
    dls_record: DLSZetaRecord,
    tem_record: TEMRecord,
    *,
    max_delta_nm: float = DEFAULT_DLS_TEM_MAX_DELTA_NM,
    max_ratio: float = DEFAULT_DLS_TEM_MAX_RATIO,
) -> VerificationCheck:
    """Warn when DLS hydrodynamic diameter diverges beyond hydration limits from dry TEM size."""
    if not math.isfinite(max_delta_nm) or max_delta_nm <= 0.0:
        msg = f"max_delta_nm must be finite and > 0, got {max_delta_nm!r}"
        raise ValueError(msg)
    if not math.isfinite(max_ratio) or max_ratio <= 1.0:
        msg = f"max_ratio must be finite and > 1, got {max_ratio!r}"
        raise ValueError(msg)

    shell_nm = tem_record.shell_thickness_nm or 0.0
    d_tem_total = tem_record.d_TEM_nm + 2.0 * shell_nm
    if not (math.isfinite(dls_record.Dh_nm) and math.isfinite(d_tem_total)):
        msg = (
            "DLS hydrodynamic diameter and TEM diameter must be finite; "
            f"got Dh_nm={dls_record.Dh_nm!r}, d_tem_total={d_tem_total!r}"
        )
        raise ValueError(msg)
    if d_tem_total <= 0.0:
        msg = f"TEM diameter must be > 0, got {d_tem_total!r}"
        raise ValueError(msg)
    delta_nm = dls_record.Dh_nm - d_tem_total
    ratio = dls_record.Dh_nm / d_tem_total

    if delta_nm < 0.0:
        status = CheckStatus.WARN
        note = " (hydrodynamic diameter below dry TEM diameter; check shape/sampling)"
    elif delta_nm > max_delta_nm or ratio > max_ratio:
        status = CheckStatus.WARN
        note = " (excess hydration/ligand corona or colloidal aggregation suspected)"
    else:
        status = CheckStatus.PASS
        note = ""

    return VerificationCheck(
        check_name="dls_vs_tem_delta",
        status=status,
        mechanism=(
            "Comparison of DLS hydrodynamic diameter (D_h) against dry TEM diameter "
            "(d_TEM + 2 * t_shell) by both absolute delta and ratio"
        ),
        trigger_condition=(
            f"D_h - d_TEM_total > {max_delta_nm:.1f} nm or "
            f"D_h / d_TEM_total > {max_ratio:.2f} or D_h < d_TEM_total"
        ),
        scientific_rationale=(
            "DLS measures intensity-weighted solvated diffusion diameter while TEM measures "
            "dry core/shell dimensions. Large excess D_h indicates aggregation or thick corona "
            "swelling, making D_h unsuitable as a core size in SA/V or shell-dilution equations."
        ),
        measured_vs_threshold=(
            f"D_h={dls_record.Dh_nm:.2f} nm, d_TEM_total={d_tem_total:.2f} nm, "
            f"delta={delta_nm:.2f} nm (limit <= {max_delta_nm:.1f} nm), "
            f"ratio={ratio:.2f} (limit <= {max_ratio:.2f}){note}"
        ),
    )


def check_bioassay_interference(
    record: BioassayRecord,
    *,
    has_absorbance_control: bool = False,
    has_fluorescence_control: bool = False,
) -> VerificationCheck:
    """Warn when optical interference controls are absent for colorimetric/fluorescent assays."""
    assay = record.assay_type
    if assay in COLORIMETRIC_ASSAYS:
        passed = has_absorbance_control
        trigger = f"{assay.value} colorimetric assay without cell-free absorbance control"
        measured = (
            f"assay_type={assay.value}, has_absorbance_control={has_absorbance_control} "
            "(required: True)"
        )
    elif assay in FLUORESCENT_ASSAYS:
        passed = has_fluorescence_control
        trigger = f"{assay.value} fluorescent assay without cell-free fluorescence control"
        measured = (
            f"assay_type={assay.value}, has_fluorescence_control={has_fluorescence_control} "
            "(required: True)"
        )
    else:
        passed = True
        trigger = (
            "Colorimetric/fluorescent assays require matching cell-free optical controls "
            "(not required for bioluminescence readout)"
        )
        measured = (
            f"assay_type={assay.value}, has_absorbance_control={has_absorbance_control}, "
            f"has_fluorescence_control={has_fluorescence_control} (optical control not required)"
        )

    return VerificationCheck(
        check_name="bioassay_interference",
        status=CheckStatus.PASS if passed else CheckStatus.WARN,
        mechanism=(
            "Assay readout modality lookup verifying presence of cell-free nanoparticle "
            "absorbance or fluorescence interference controls"
        ),
        trigger_condition=trigger,
        scientific_rationale=(
            "Light-absorbing, scattering, or quenching nanoparticles bias colorimetric and "
            "fluorescent viability/ROS assays (e.g., MTT, LDH, hemolysis, DCFH-DA), producing "
            "false-positive or false-negative toxicity estimates without cell-free controls."
        ),
        measured_vs_threshold=measured,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_safe_table_path(table_path: str) -> str:
    if table_path in ("", ".") or ".." in table_path or any(c in table_path for c in "/\\:"):
        msg = f"unsafe table path in manifest: {table_path!r}"
        raise ValueError(msg)
    return table_path


def _validate_bundle_origins(bundle: CharacterizationBundle) -> None:
    expected = bundle.data_origin
    for modality in _TABLE_MODELS:
        for idx, record in enumerate(getattr(bundle, modality)):
            if record.data_origin is not expected:
                msg = (
                    f"data_origin mismatch in {modality}[{idx}]: "
                    f"got {record.data_origin.value!r}, expected {expected.value!r}"
                )
                raise ValueError(msg)


def _serialize_records(modality: str, records: list[BaseModel]) -> list[dict[str, Any]]:
    json_cols = _JSON_COLUMNS.get(modality, ())
    rows: list[dict[str, Any]] = []
    for record in records:
        row = record.model_dump(mode="json")
        for col in json_cols:
            row[col] = json.dumps(row[col], sort_keys=True)
        rows.append(row)
    return rows


def _deserialize_records(
    modality: str,
    model_cls: type[BaseModel],
    rows: list[dict[str, Any]],
) -> list[BaseModel]:
    json_cols = _JSON_COLUMNS.get(modality, ())
    parsed: list[BaseModel] = []
    for row in rows:
        item = dict(row)
        for col in json_cols:
            raw = item.get(col)
            if not isinstance(raw, str):
                msg = f"expected JSON string for {modality}.{col}, got {type(raw).__name__}"
                raise TypeError(msg)
            item[col] = json.loads(raw)
        parsed.append(model_cls.model_validate(item))
    return parsed


def write_fair_bundle(
    bundle: CharacterizationBundle,
    bundle_dir: Path,
    *,
    in_unit_test: bool = False,
) -> Path:
    """Write a validated bundle as Parquet tables plus a JSON-LD manifest."""
    assert_origin_allowed(bundle.data_origin, in_unit_test=in_unit_test)
    _validate_bundle_origins(bundle)

    target_dir = Path(bundle_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    tables_manifest: dict[str, dict[str, Any]] = {}
    for modality in _TABLE_MODELS:
        records: list[BaseModel] = getattr(bundle, modality)
        if not records:
            continue
        rows = _serialize_records(modality, records)
        filename = f"{modality}.parquet"
        table_path = target_dir / filename
        pq.write_table(pa.Table.from_pylist(rows), table_path)
        tables_manifest[modality] = {
            "path": filename,
            "row_count": len(records),
            "sha256": _sha256_file(table_path),
        }

    manifest: dict[str, Any] = {
        "@context": _JSONLD_CONTEXT,
        "@type": "nanotox:CharacterizationBundle",
        "bundle_id": bundle.bundle_id,
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "data_origin": bundle.data_origin.value,
        "tables": tables_manifest,
        "qc_checks": [check.model_dump(mode="json") for check in bundle.qc_checks],
    }
    manifest_path = target_dir / BUNDLE_MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def read_fair_bundle(
    bundle_dir: Path,
    *,
    in_unit_test: bool = False,
) -> CharacterizationBundle:
    """Read and validate a FAIR Parquet/JSON-LD bundle, verifying table checksums."""
    source_dir = Path(bundle_dir)
    manifest_path = source_dir / BUNDLE_MANIFEST_FILENAME
    if not manifest_path.is_file():
        msg = f"missing bundle manifest: {manifest_path}"
        raise FileNotFoundError(msg)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        msg = "bundle manifest must be a JSON object"
        raise TypeError(msg)
    if "data_origin" not in manifest:
        msg = "bundle manifest is missing required data_origin"
        raise ValueError(msg)

    origin = DataOrigin(manifest["data_origin"])
    assert_origin_allowed(origin, in_unit_test=in_unit_test)

    raw_tables = manifest.get("tables", {})
    if not isinstance(raw_tables, dict):
        msg = "bundle manifest 'tables' must be a JSON object"
        raise TypeError(msg)

    unknown = sorted(set(raw_tables) - set(_TABLE_MODELS))
    if unknown:
        msg = f"unknown modality tables in manifest: {', '.join(unknown)}"
        raise ValueError(msg)

    loaded_tables: dict[str, list[BaseModel]] = {}
    for modality, model_cls in _TABLE_MODELS.items():
        if modality not in raw_tables:
            loaded_tables[modality] = []
            continue
        entry = raw_tables[modality]
        if not isinstance(entry, dict) or "path" not in entry or "sha256" not in entry:
            msg = f"invalid manifest entry for table {modality!r}"
            raise ValueError(msg)
        rel_path = _validate_safe_table_path(str(entry["path"]))
        table_path = source_dir / rel_path
        if not table_path.is_file():
            msg = f"missing parquet table for {modality!r}: {table_path}"
            raise FileNotFoundError(msg)
        if not verify_sha256(table_path, str(entry["sha256"])):
            msg = f"checksum mismatch for table {modality!r} ({rel_path})"
            raise ValueError(msg)
        rows = pq.read_table(table_path).to_pylist()
        loaded_tables[modality] = _deserialize_records(modality, model_cls, rows)

    qc_checks = [
        VerificationCheck.model_validate(item) for item in manifest.get("qc_checks", [])
    ]
    bundle = CharacterizationBundle(
        bundle_id=manifest["bundle_id"],
        data_origin=origin,
        dls_zeta=loaded_tables["dls_zeta"],  # type: ignore[arg-type]
        tem=loaded_tables["tem"],  # type: ignore[arg-type]
        xrd=loaded_tables["xrd"],  # type: ignore[arg-type]
        bioassay=loaded_tables["bioassay"],  # type: ignore[arg-type]
        qc_checks=qc_checks,
    )
    _validate_bundle_origins(bundle)
    return bundle


__all__ = [
    "BUNDLE_MANIFEST_FILENAME",
    "BUNDLE_SCHEMA_VERSION",
    "COLORIMETRIC_ASSAYS",
    "DEFAULT_DLS_TEM_MAX_DELTA_NM",
    "DEFAULT_DLS_TEM_MAX_RATIO",
    "DEFAULT_XRD_D_TOLERANCE_ANGSTROM",
    "FLUORESCENT_ASSAYS",
    "MAGNETITE_FE3O4_311_D_ANGSTROM",
    "MAGNETITE_FE3O4_A_ANGSTROM",
    "CharacterizationBundle",
    "bragg_d_spacing_angstrom",
    "bragg_two_theta_deg",
    "check_bioassay_interference",
    "check_dls_vs_tem_delta",
    "check_xrd_wavelength_consistency",
    "read_fair_bundle",
    "write_fair_bundle",
]
