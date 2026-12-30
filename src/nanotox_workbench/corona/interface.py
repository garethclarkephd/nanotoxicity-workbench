"""Offline AFDB/PDB corona structure cache, Debye-Huckel screening, and ZP/pH electrostatics.

All structure lookups are strictly read-only against a caller-supplied local cache
directory; this module never performs network I/O.
"""

from __future__ import annotations

import hashlib
import math
import re
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from nanotox_workbench.schemas.verification import (
    CheckStatus,
    DataOrigin,
    ProvenanceBadge,
    VerificationCheck,
)

# Exact SI / CODATA physical constants for aqueous Debye-Huckel electrostatics.
VACUUM_PERMITTIVITY_F_PER_M: float = 8.8541878128e-12
BOLTZMANN_CONSTANT_J_PER_K: float = 1.380649e-23
ELEMENTARY_CHARGE_C: float = 1.602176634e-19
AVOGADRO_CONSTANT_PER_MOL: float = 6.02214076e23
WATER_RELATIVE_PERMITTIVITY_25C: float = 78.36
DEFAULT_TEMPERATURE_C: float = 25.0
DEFAULT_IONIC_STRENGTH_MOL_L: float = 0.15
DEFAULT_SEPARATION_NM: float = 1.0
DEFAULT_ATTRACTION_WARN_KT: float = 1.0
DEFAULT_TITRATION_SLOPE: float = 5.0
PHYSIOLOGICAL_PH: float = 7.4
LYSOSOMAL_PH: float = 5.0

_KELVIN_OFFSET: float = 273.15
_METERS_TO_NM: float = 1.0e9
_MOL_PER_L_TO_MOL_PER_M3: float = 1000.0
_VOLTS_TO_MV: float = 1000.0
_CHUNK_BYTES: int = 1024 * 1024

_AFDB_ENTRY_RE = re.compile(r"^AF-([A-Z0-9]+)-F\d+$", re.IGNORECASE)
_PDB_ID_RE = re.compile(r"^[0-9][A-Z0-9]{3}$", re.IGNORECASE)


class CacheLookupStatus(StrEnum):
    """Outcome of a read-only local AFDB/PDB structure cache lookup."""

    HIT = "hit"
    NOT_AVAILABLE = "not_available"


class ElectrostaticRegime(StrEnum):
    """Sign classification of the screened nanoparticle-protein electrostatic proxy."""

    ATTRACTION = "attraction"
    REPULSION = "repulsion"
    NEUTRAL = "neutral"


class CoronaChainReference(BaseModel):
    """Per-chain AlphaFold DB metadata for multimeric corona proteins."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chain_key: str
    chain_label: str
    uniprot_id: str
    afdb_source_id: str
    afdb_entry_id: str
    afdb_filename: str


class CoronaProteinReference(BaseModel):
    """Manifest-aligned reference metadata for a serum corona panel protein."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protein_key: str
    name: str
    uniprot_id: str
    afdb_source_id: str
    afdb_entry_id: str
    afdb_filename: str
    pdb_id: str
    pdb_source_id: str
    pdb_filename: str
    isoelectric_point: float
    net_charge_ph_74: float
    net_charge_ph_50: float
    molecular_weight_kda: float
    chains: tuple[CoronaChainReference, ...] = ()
    aliases: tuple[str, ...] = ()
    data_origin: DataOrigin = DataOrigin.REAL_PUBLIC

    @property
    def uniprot_ids(self) -> tuple[str, ...]:
        """Return all canonical UniProt accessions associated with this protein."""
        if self.chains:
            return tuple(chain.uniprot_id for chain in self.chains)
        return (self.uniprot_id,)


SERUM_CORONA_PROTEINS: dict[str, CoronaProteinReference] = {
    "hsa": CoronaProteinReference(
        protein_key="hsa",
        name="Human Serum Albumin (HSA)",
        uniprot_id="P02768",
        afdb_source_id="afdb_hsa_p02768",
        afdb_entry_id="AF-P02768-F1",
        afdb_filename="AF-P02768-F1-model_v6.cif",
        pdb_id="1AO6",
        pdb_source_id="rcsb_pdb_1ao6_hsa",
        pdb_filename="1AO6.cif",
        isoelectric_point=4.7,
        net_charge_ph_74=-15.0,
        net_charge_ph_50=-2.0,
        molecular_weight_kda=66.5,
    ),
    "transferrin": CoronaProteinReference(
        protein_key="transferrin",
        name="Human Serotransferrin",
        uniprot_id="P02787",
        afdb_source_id="afdb_transferrin_p02787",
        afdb_entry_id="AF-P02787-F1",
        afdb_filename="AF-P02787-F1-model_v6.cif",
        pdb_id="3V83",
        pdb_source_id="rcsb_pdb_3v83_transferrin",
        pdb_filename="3V83.cif",
        isoelectric_point=5.8,
        net_charge_ph_74=-8.0,
        net_charge_ph_50=9.0,
        molecular_weight_kda=77.0,
    ),
    "c3": CoronaProteinReference(
        protein_key="c3",
        name="Human Complement C3",
        uniprot_id="P01024",
        afdb_source_id="afdb_c3_p01024",
        afdb_entry_id="AF-P01024-F1",
        afdb_filename="AF-P01024-F1-model_v6.cif",
        pdb_id="2A73",
        pdb_source_id="rcsb_pdb_2a73_c3",
        pdb_filename="2A73.cif",
        isoelectric_point=6.0,
        net_charge_ph_74=-25.0,
        net_charge_ph_50=30.0,
        molecular_weight_kda=187.0,
    ),
    "apoa1": CoronaProteinReference(
        protein_key="apoa1",
        name="Human Apolipoprotein A-I (ApoA1)",
        uniprot_id="P02647",
        afdb_source_id="afdb_apoa1_p02647",
        afdb_entry_id="AF-P02647-F1",
        afdb_filename="AF-P02647-F1-model_v6.cif",
        pdb_id="3R2P",
        pdb_source_id="rcsb_pdb_3r2p_apoa1",
        pdb_filename="3R2P.cif",
        isoelectric_point=5.5,
        net_charge_ph_74=-6.0,
        net_charge_ph_50=5.0,
        molecular_weight_kda=28.1,
        aliases=("apo-a1", "apolipoprotein_a1"),
    ),
    "igg_fc": CoronaProteinReference(
        protein_key="igg_fc",
        name="Human IgG1 Fc Fragment (IGHG1)",
        uniprot_id="P01857",
        afdb_source_id="afdb_igg_fc_p01857",
        afdb_entry_id="AF-P01857-F1",
        afdb_filename="AF-P01857-F1-model_v6.cif",
        pdb_id="3AVE",
        pdb_source_id="rcsb_pdb_3ave_igg_fc",
        pdb_filename="3AVE.cif",
        isoelectric_point=7.2,
        net_charge_ph_74=-1.0,
        net_charge_ph_50=12.0,
        molecular_weight_kda=52.0,
        aliases=("igg", "igg1_fc", "ighg1"),
    ),
    "fibrinogen": CoronaProteinReference(
        protein_key="fibrinogen",
        name="Human Fibrinogen (alpha/beta/gamma)",
        uniprot_id="P02671",
        afdb_source_id="afdb_fibrinogen_alpha_p02671",
        afdb_entry_id="AF-P02671-F1",
        afdb_filename="AF-P02671-F1-model_v6.cif",
        pdb_id="3GHG",
        pdb_source_id="rcsb_pdb_3ghg_fibrinogen",
        pdb_filename="3GHG.cif",
        isoelectric_point=5.5,
        net_charge_ph_74=-18.0,
        net_charge_ph_50=15.0,
        molecular_weight_kda=340.0,
        chains=(
            CoronaChainReference(
                chain_key="fibrinogen_alpha",
                chain_label="alpha",
                uniprot_id="P02671",
                afdb_source_id="afdb_fibrinogen_alpha_p02671",
                afdb_entry_id="AF-P02671-F1",
                afdb_filename="AF-P02671-F1-model_v6.cif",
            ),
            CoronaChainReference(
                chain_key="fibrinogen_beta",
                chain_label="beta",
                uniprot_id="P02675",
                afdb_source_id="afdb_fibrinogen_beta_p02675",
                afdb_entry_id="AF-P02675-F1",
                afdb_filename="AF-P02675-F1-model_v6.cif",
            ),
            CoronaChainReference(
                chain_key="fibrinogen_gamma",
                chain_label="gamma",
                uniprot_id="P02679",
                afdb_source_id="afdb_fibrinogen_gamma_p02679",
                afdb_entry_id="AF-P02679-F1",
                afdb_filename="AF-P02679-F1-model_v6.cif",
            ),
        ),
        aliases=("fga", "fgb", "fgg"),
    ),
}

V01_CORONA_PROTEINS: dict[str, CoronaProteinReference] = {
    key: SERUM_CORONA_PROTEINS[key] for key in ("hsa", "transferrin", "c3")
}
V10_CORONA_PROTEINS: dict[str, CoronaProteinReference] = SERUM_CORONA_PROTEINS


def _build_protein_alias_index() -> dict[
    str, tuple[CoronaProteinReference, Literal["afdb", "pdb"], CoronaChainReference | None]
]:
    index: dict[
        str,
        tuple[CoronaProteinReference, Literal["afdb", "pdb"], CoronaChainReference | None],
    ] = {}
    for ref in SERUM_CORONA_PROTEINS.values():
        index[ref.protein_key.lower()] = (ref, "afdb", None)
        for alias in ref.aliases:
            index[alias.lower()] = (ref, "afdb", None)
        index[ref.uniprot_id.lower()] = (ref, "afdb", None)
        index[ref.afdb_entry_id.lower()] = (ref, "afdb", None)
        index[ref.afdb_source_id.lower()] = (ref, "afdb", None)
        index[ref.pdb_id.lower()] = (ref, "pdb", None)
        index[ref.pdb_source_id.lower()] = (ref, "pdb", None)
        for chain in ref.chains:
            index[chain.chain_key.lower()] = (ref, "afdb", chain)
            index[chain.uniprot_id.lower()] = (ref, "afdb", chain)
            index[chain.afdb_entry_id.lower()] = (ref, "afdb", chain)
            index[chain.afdb_source_id.lower()] = (ref, "afdb", chain)
    return index


_PROTEIN_ALIAS_INDEX = _build_protein_alias_index()


class StructureCacheResult(BaseModel):
    """Structured result of a read-only local AFDB/PDB cache lookup."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str
    available: bool
    status: CacheLookupStatus
    source_kind: Literal["afdb", "pdb"] | None = None
    source_id: str | None = None
    uniprot_id: str | None = None
    pdb_id: str | None = None
    protein_name: str | None = None
    file_path: Path | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    checked_candidates: tuple[str, ...] = ()
    provenance_badge: ProvenanceBadge
    data_origin: DataOrigin | None = None
    verification_check: VerificationCheck
    message: str


class ElectrostaticInteractionResult(BaseModel):
    """Screened electrostatic interaction proxy for one NP-protein pH condition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    zeta_potential_mv: float
    protein_net_charge: float
    ph: float = Field(ge=0.0, le=14.0)
    ionic_strength_mol_l: float = Field(gt=0.0)
    temperature_c: float
    separation_nm: float = Field(ge=0.0)
    debye_length_nm: float = Field(gt=0.0)
    screening_factor: float = Field(ge=0.0, le=1.0)
    interaction_score: float
    regime: ElectrostaticRegime
    verification_check: VerificationCheck
    provenance_badge: ProvenanceBadge = ProvenanceBadge.MECHANISTIC_MODEL


class PhElectrostaticComparisonResult(BaseModel):
    """Comparison of electrostatic corona interactions at pH 7.4 vs endosomal pH 5.0."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protein_label: str
    physiological_ph_74: ElectrostaticInteractionResult
    lysosomal_ph_50: ElectrostaticInteractionResult
    sign_flipped: bool
    delta_score: float
    verification_check: VerificationCheck
    provenance_badge: ProvenanceBadge = ProvenanceBadge.MECHANISTIC_MODEL


class CoronaInterfaceResult(BaseModel):
    """Combined offline structure-cache status and pH 7.4/5.0 electrostatic screen."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str
    structure_cache: StructureCacheResult
    electrostatics: PhElectrostaticComparisonResult
    verification_checks: tuple[VerificationCheck, ...]
    provenance_badge: ProvenanceBadge = ProvenanceBadge.MECHANISTIC_MODEL


def _validate_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return val


def _validate_positive_finite(value: float, name: str) -> float:
    val = _validate_finite(value, name)
    if val <= 0.0:
        msg = f"{name} must be > 0, got {value!r}"
        raise ValueError(msg)
    return val


def _validate_safe_identifier(identifier: str) -> str:
    if not isinstance(identifier, str):
        msg = f"identifier must be a string, got {type(identifier).__name__}"
        raise TypeError(msg)
    cleaned = identifier.strip()
    if (
        cleaned in ("", ".")
        or ".." in cleaned
        or any(char in cleaned for char in "/\\:")
    ):
        msg = f"unsafe or empty identifier: {identifier!r}"
        raise ValueError(msg)
    return cleaned


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_protein_reference(
    identifier: str,
) -> tuple[
    CoronaProteinReference | None, Literal["afdb", "pdb"], CoronaChainReference | None
]:
    cleaned = _validate_safe_identifier(identifier)
    hit = _PROTEIN_ALIAS_INDEX.get(cleaned.lower())
    if hit is not None:
        return hit
    if _PDB_ID_RE.fullmatch(cleaned):
        return None, "pdb", None
    return None, "afdb", None


def _afdb_filenames_for_chain(
    uniprot_id: str,
    afdb_entry_id: str,
    afdb_filename: str,
    afdb_source_id: str,
) -> tuple[str, ...]:
    return (
        afdb_filename,
        f"AF-{uniprot_id}-F1-model_v4.cif",
        f"AF-{uniprot_id}-F1-model_v6.pdb",
        f"AF-{uniprot_id}-F1-model_v4.pdb",
        f"{afdb_entry_id}.cif",
        f"{afdb_entry_id}.pdb",
        f"{uniprot_id}.cif",
        f"{uniprot_id}.pdb",
        afdb_source_id,
        f"{afdb_source_id}.cif",
        f"{afdb_source_id}.pdb",
        f"afdb/{afdb_filename}",
        f"afdb/{uniprot_id}.cif",
        f"afdb/{uniprot_id}.pdb",
    )


def _candidate_specs(
    cleaned_id: str,
    ref: CoronaProteinReference | None,
    chain: CoronaChainReference | None,
    prefer_source: Literal["auto", "afdb", "pdb"],
    inferred_kind: Literal["afdb", "pdb"],
) -> list[tuple[Literal["afdb", "pdb"], str | None, str | None, str]]:
    """Build ordered (source_kind, source_id, uniprot_id, relative_path) candidates."""
    afdb_candidates: list[tuple[Literal["afdb", "pdb"], str | None, str | None, str]] = []
    pdb_candidates: list[tuple[Literal["afdb", "pdb"], str | None, str | None, str]] = []

    if ref is not None:
        if chain is not None:
            for rel in _afdb_filenames_for_chain(
                chain.uniprot_id,
                chain.afdb_entry_id,
                chain.afdb_filename,
                chain.afdb_source_id,
            ):
                afdb_candidates.append(("afdb", chain.afdb_source_id, chain.uniprot_id, rel))
        elif ref.chains:
            for subchain in ref.chains:
                for rel in _afdb_filenames_for_chain(
                    subchain.uniprot_id,
                    subchain.afdb_entry_id,
                    subchain.afdb_filename,
                    subchain.afdb_source_id,
                ):
                    afdb_candidates.append(
                        ("afdb", subchain.afdb_source_id, subchain.uniprot_id, rel)
                    )
        else:
            for rel in _afdb_filenames_for_chain(
                ref.uniprot_id,
                ref.afdb_entry_id,
                ref.afdb_filename,
                ref.afdb_source_id,
            ):
                afdb_candidates.append(("afdb", ref.afdb_source_id, ref.uniprot_id, rel))

        p = ref.pdb_id
        pdb_uniprot = chain.uniprot_id if chain is not None else ref.uniprot_id
        pdb_names = (
            ref.pdb_filename,
            f"{p.lower()}.cif",
            f"{p}.pdb",
            f"{p.lower()}.pdb",
            ref.pdb_source_id,
            f"{ref.pdb_source_id}.cif",
            f"{ref.pdb_source_id}.pdb",
            f"pdb/{ref.pdb_filename}",
            f"pdb/{p}.pdb",
        )
        for rel in pdb_names:
            pdb_candidates.append(("pdb", ref.pdb_source_id, pdb_uniprot, rel))
    else:
        afdb_match = _AFDB_ENTRY_RE.fullmatch(cleaned_id)
        uniprot_token = afdb_match.group(1).upper() if afdb_match else cleaned_id.upper()
        pdb_token = cleaned_id.upper()

        for rel in (
            f"AF-{uniprot_token}-F1-model_v6.cif",
            f"AF-{uniprot_token}-F1-model_v4.cif",
            f"AF-{uniprot_token}-F1-model_v6.pdb",
            f"AF-{uniprot_token}-F1-model_v4.pdb",
            f"{uniprot_token}.cif",
            f"{uniprot_token}.pdb",
            f"afdb/AF-{uniprot_token}-F1-model_v6.cif",
            f"afdb/{uniprot_token}.cif",
        ):
            afdb_candidates.append(("afdb", None, uniprot_token, rel))

        for rel in (
            f"{pdb_token}.cif",
            f"{pdb_token.lower()}.cif",
            f"{pdb_token}.pdb",
            f"{pdb_token.lower()}.pdb",
            f"pdb/{pdb_token}.cif",
            f"pdb/{pdb_token}.pdb",
        ):
            pdb_candidates.append(("pdb", None, None, rel))

    if prefer_source == "afdb":
        return afdb_candidates
    if prefer_source == "pdb":
        return pdb_candidates
    if inferred_kind == "pdb":
        return pdb_candidates + afdb_candidates
    return afdb_candidates + pdb_candidates


def lookup_structure_cache(
    identifier: str,
    cache_dir: Path | str,
    *,
    prefer_source: Literal["auto", "afdb", "pdb"] = "auto",
) -> StructureCacheResult:
    """Look up an AFDB or PDB structure file strictly read-only from ``cache_dir``.

    Accepts UniProt accessions (``P02768``, ``P02787``, ``P01024``, ``P02647``,
    ``P01857``, ``P02671``, ``P02675``, ``P02679``), PDB IDs (``1AO6``, ``3V83``,
    ``2A73``, ``3R2P``, ``3AVE``, ``3GHG``), AFDB entry IDs, manifest ``source_id``
    values, or panel keys (``hsa``, ``transferrin``, ``c3``, ``apoa1``, ``igg_fc``,
    ``fibrinogen``). Never fetches from the network or mutates the filesystem.
    """
    cleaned = _validate_safe_identifier(identifier)
    ref, inferred_kind, chain = _resolve_protein_reference(cleaned)
    candidates = _candidate_specs(cleaned, ref, chain, prefer_source, inferred_kind)
    checked_rel = tuple(dict.fromkeys(rel for _, _, _, rel in candidates))

    root = Path(cache_dir)
    default_uniprot_id = (
        chain.uniprot_id
        if chain is not None
        else (
            ref.uniprot_id
            if ref is not None
            else (cleaned.upper() if inferred_kind == "afdb" else None)
        )
    )
    pdb_id = (
        ref.pdb_id
        if ref is not None
        else (cleaned.upper() if inferred_kind == "pdb" else None)
    )

    if root.is_dir():
        resolved_root = root.resolve()
        for source_kind, source_id, candidate_uniprot_id, rel in candidates:
            candidate_path = root / rel
            if not candidate_path.is_file():
                continue
            try:
                candidate_path.resolve().relative_to(resolved_root)
            except ValueError:
                continue
            digest = _sha256_file(candidate_path)
            size_bytes = candidate_path.stat().st_size
            badge = (
                ProvenanceBadge.MEASURED
                if source_kind == "pdb"
                else ProvenanceBadge.MECHANISTIC_MODEL
            )
            check = VerificationCheck(
                check_name="corona_structure_cache_lookup",
                status=CheckStatus.PASS,
                mechanism=(
                    "Read-only local filesystem lookup of pinned AFDB/PDB coordinate file "
                    "with SHA-256 integrity digest"
                ),
                trigger_condition="Structure coordinate file absent from local cache directory",
                scientific_rationale=(
                    "Verified local AFDB/PDB structures allow offline, reproducible corona "
                    "interface screening without unpinned runtime downloads."
                ),
                measured_vs_threshold=(
                    f"query={cleaned}, status=hit, source_kind={source_kind}, "
                    f"size_bytes={size_bytes}"
                ),
            )
            return StructureCacheResult(
                query=cleaned,
                available=True,
                status=CacheLookupStatus.HIT,
                source_kind=source_kind,
                source_id=source_id,
                uniprot_id=candidate_uniprot_id or default_uniprot_id,
                pdb_id=pdb_id,
                protein_name=ref.name if ref is not None else None,
                file_path=candidate_path,
                sha256=digest,
                size_bytes=size_bytes,
                checked_candidates=checked_rel,
                provenance_badge=badge,
                data_origin=ref.data_origin if ref is not None else None,
                verification_check=check,
                message=f"Found cached {source_kind.upper()} structure ({candidate_path.name}).",
            )

    miss_source_id: str | None = None
    if chain is not None:
        miss_source_id = chain.afdb_source_id
    elif ref is not None:
        miss_source_id = ref.pdb_source_id if inferred_kind == "pdb" else ref.afdb_source_id

    miss_check = VerificationCheck(
        check_name="corona_structure_cache_lookup",
        status=CheckStatus.WARN,
        mechanism=(
            "Read-only local filesystem lookup of pinned AFDB/PDB coordinate file "
            "(network fetch disabled)"
        ),
        trigger_condition="Structure coordinate file absent from local cache directory",
        scientific_rationale=(
            "Without a locally cached AFDB or PDB structure, 3D surface-patch and docking "
            "analyses are unavailable; downstream consumers must degrade gracefully rather "
            "than silently imputing structural descriptors."
        ),
        measured_vs_threshold=(
            f"query={cleaned}, status=not_available, checked={len(checked_rel)} candidates"
        ),
    )
    return StructureCacheResult(
        query=cleaned,
        available=False,
        status=CacheLookupStatus.NOT_AVAILABLE,
        source_kind=None,
        source_id=miss_source_id,
        uniprot_id=default_uniprot_id,
        pdb_id=pdb_id,
        protein_name=ref.name if ref is not None else None,
        file_path=None,
        sha256=None,
        size_bytes=None,
        checked_candidates=checked_rel,
        provenance_badge=ProvenanceBadge.UNAVAILABLE,
        data_origin=ref.data_origin if ref is not None else None,
        verification_check=miss_check,
        message=(
            f"Structure for {cleaned!r} is not available in local cache; "
            "network fetch is disabled."
        ),
    )


def compute_debye_length_nm(
    ionic_strength_mol_l: float,
    *,
    temperature_c: float = DEFAULT_TEMPERATURE_C,
    relative_permittivity: float = WATER_RELATIVE_PERMITTIVITY_25C,
) -> float:
    """Compute aqueous Debye-Huckel screening length ``kappa^-1`` in nanometres.

    Uses the standard electrolyte expression:

        kappa^-1 = sqrt(eps_r * eps_0 * k_B * T / (2 * N_A * e^2 * I_SI))

    with ``I_SI = 1000 * ionic_strength_mol_l`` (mol/m^3). At 25 C in water
    (``eps_r = 78.36``), this yields ``kappa^-1 ~= 0.304 / sqrt(I)`` nm and
    decreases strictly monotonically as ionic strength increases.
    """
    strength = _validate_positive_finite(ionic_strength_mol_l, "ionic_strength_mol_l")
    temp_c = _validate_finite(temperature_c, "temperature_c")
    temp_k = temp_c + _KELVIN_OFFSET
    if temp_k <= 0.0:
        msg = f"temperature_c must be > -273.15 C, got {temperature_c!r}"
        raise ValueError(msg)
    eps_r = _validate_positive_finite(relative_permittivity, "relative_permittivity")

    ionic_strength_si = strength * _MOL_PER_L_TO_MOL_PER_M3
    numerator = eps_r * VACUUM_PERMITTIVITY_F_PER_M * BOLTZMANN_CONSTANT_J_PER_K * temp_k
    denominator = (
        2.0 * AVOGADRO_CONSTANT_PER_MOL * (ELEMENTARY_CHARGE_C**2) * ionic_strength_si
    )
    debye_length_m = math.sqrt(numerator / denominator)
    return float(debye_length_m * _METERS_TO_NM)


def estimate_protein_net_charge(
    isoelectric_point: float,
    ph: float,
    *,
    titration_slope: float = DEFAULT_TITRATION_SLOPE,
) -> float:
    """Estimate protein net charge (elementary charges) around its isoelectric point ``pI``.

    Returns ``titration_slope * (pI - pH)`` so ``pH > pI`` yields a negative net
    charge, ``pH < pI`` yields a positive net charge, and ``pH == pI`` is neutral.
    """
    pi_val = _validate_finite(isoelectric_point, "isoelectric_point")
    if not (0.0 <= pi_val <= 14.0):
        msg = f"isoelectric_point must be in [0, 14], got {isoelectric_point!r}"
        raise ValueError(msg)
    ph_val = _validate_finite(ph, "ph")
    if not (0.0 <= ph_val <= 14.0):
        msg = f"ph must be in [0, 14], got {ph!r}"
        raise ValueError(msg)
    slope = _validate_positive_finite(titration_slope, "titration_slope")
    return float(slope * (pi_val - ph_val))


def evaluate_electrostatic_interaction(
    zeta_potential_mv: float,
    protein_net_charge: float,
    *,
    ph: float = PHYSIOLOGICAL_PH,
    ionic_strength_mol_l: float = DEFAULT_IONIC_STRENGTH_MOL_L,
    separation_nm: float = DEFAULT_SEPARATION_NM,
    temperature_c: float = DEFAULT_TEMPERATURE_C,
    relative_permittivity: float = WATER_RELATIVE_PERMITTIVITY_25C,
    attraction_warn_threshold_kt: float = DEFAULT_ATTRACTION_WARN_KT,
) -> ElectrostaticInteractionResult:
    """Evaluate a Debye-screened electrostatic attraction proxy between NP and protein.

    Computes the dimensionless attraction score in ``k_B T`` units:

        score = -(protein_net_charge * zeta_potential_mv / V_T) * exp(-d / kappa^-1)

    where ``V_T = k_B T / e`` (~25.69 mV at 25 C). Opposite-sign charges give a
    positive score (``attraction``), like-sign charges give a negative score
    (``repulsion``), and zero zeta potential or charge gives ``0.0`` (``neutral``).
    """
    zp = _validate_finite(zeta_potential_mv, "zeta_potential_mv")
    charge = _validate_finite(protein_net_charge, "protein_net_charge")
    ph_val = _validate_finite(ph, "ph")
    if not (0.0 <= ph_val <= 14.0):
        msg = f"ph must be in [0, 14], got {ph!r}"
        raise ValueError(msg)
    sep = _validate_finite(separation_nm, "separation_nm")
    if sep < 0.0:
        msg = f"separation_nm must be >= 0, got {separation_nm!r}"
        raise ValueError(msg)
    warn_thresh = _validate_positive_finite(
        attraction_warn_threshold_kt, "attraction_warn_threshold_kt"
    )

    debye_nm = compute_debye_length_nm(
        ionic_strength_mol_l,
        temperature_c=temperature_c,
        relative_permittivity=relative_permittivity,
    )
    temp_k = float(temperature_c) + _KELVIN_OFFSET
    thermal_voltage_mv = (BOLTZMANN_CONSTANT_J_PER_K * temp_k / ELEMENTARY_CHARGE_C) * _VOLTS_TO_MV
    screening = math.exp(-sep / debye_nm)

    raw_score = -(charge * (zp / thermal_voltage_mv)) * screening
    score = 0.0 if raw_score == 0.0 else float(raw_score)

    if score > 0.0:
        regime = ElectrostaticRegime.ATTRACTION
    elif score < 0.0:
        regime = ElectrostaticRegime.REPULSION
    else:
        regime = ElectrostaticRegime.NEUTRAL

    status = CheckStatus.WARN if score >= warn_thresh else CheckStatus.PASS
    comparison = ">=" if status is CheckStatus.WARN else "<"

    check = VerificationCheck(
        check_name="corona_electrostatic_screening",
        status=status,
        mechanism=(
            "Debye-Huckel screened electrostatic proxy "
            "S = -(q_protein * zeta / V_T) * exp(-d / kappa^-1) in k_B T units"
        ),
        trigger_condition=f"interaction_score >= {warn_thresh:.2f} k_B T (electrostatic attraction)",
        scientific_rationale=(
            "Opposite-sign nanoparticle zeta potential and protein net charge drive "
            "electrostatic corona adsorption and opsonization, modulated by pH-dependent "
            "protein ionization and ionic-strength Debye screening."
        ),
        measured_vs_threshold=(
            f"pH={ph_val:.2f}, zeta={zp:.2f} mV, q_protein={charge:.2f} e, "
            f"kappa^-1={debye_nm:.3f} nm, regime={regime.value}, "
            f"score={score:.3f} k_B T ({comparison} {warn_thresh:.2f} k_B T)"
        ),
    )

    return ElectrostaticInteractionResult(
        zeta_potential_mv=zp,
        protein_net_charge=charge,
        ph=ph_val,
        ionic_strength_mol_l=float(ionic_strength_mol_l),
        temperature_c=float(temperature_c),
        separation_nm=sep,
        debye_length_nm=debye_nm,
        screening_factor=float(screening),
        interaction_score=score,
        regime=regime,
        verification_check=check,
        provenance_badge=ProvenanceBadge.MECHANISTIC_MODEL,
    )


def evaluate_ph_shift_electrostatics(
    zeta_potential_mv: float,
    *,
    zeta_potential_ph_50_mv: float | None = None,
    protein_id: str | None = None,
    protein_charge_ph_74: float | None = None,
    protein_charge_ph_50: float | None = None,
    isoelectric_point: float | None = None,
    titration_slope: float = DEFAULT_TITRATION_SLOPE,
    ionic_strength_mol_l: float = DEFAULT_IONIC_STRENGTH_MOL_L,
    separation_nm: float = DEFAULT_SEPARATION_NM,
    temperature_c: float = DEFAULT_TEMPERATURE_C,
    protein_label: str | None = None,
    attraction_warn_threshold_kt: float = DEFAULT_ATTRACTION_WARN_KT,
) -> PhElectrostaticComparisonResult:
    """Compare NP-protein electrostatic interaction at blood pH 7.4 vs endosomal pH 5.0.

    Supply exactly one charge specification:
    - ``protein_charge_ph_74`` and ``protein_charge_ph_50`` (explicit charges),
    - ``isoelectric_point`` (linear titration proxy around ``pI``), or
    - ``protein_id`` matching a serum corona panel protein (HSA/P02768,
      transferrin/P02787, C3/P01024, ApoA1/P02647, IgG1 Fc/P01857, or
      fibrinogen P02671/P02675/P02679).
    """
    has_explicit = protein_charge_ph_74 is not None or protein_charge_ph_50 is not None
    has_pi = isoelectric_point is not None
    has_id = protein_id is not None

    if sum((has_explicit, has_pi, has_id)) != 1:
        msg = (
            "provide exactly one of (protein_charge_ph_74 & protein_charge_ph_50), "
            "isoelectric_point, or protein_id"
        )
        raise ValueError(msg)

    if has_explicit:
        if protein_charge_ph_74 is None or protein_charge_ph_50 is None:
            msg = "both protein_charge_ph_74 and protein_charge_ph_50 are required together"
            raise ValueError(msg)
        q_74 = _validate_finite(protein_charge_ph_74, "protein_charge_ph_74")
        q_50 = _validate_finite(protein_charge_ph_50, "protein_charge_ph_50")
        label = protein_label or "custom_protein"
    elif has_pi:
        assert isoelectric_point is not None
        q_74 = estimate_protein_net_charge(
            isoelectric_point, PHYSIOLOGICAL_PH, titration_slope=titration_slope
        )
        q_50 = estimate_protein_net_charge(
            isoelectric_point, LYSOSOMAL_PH, titration_slope=titration_slope
        )
        label = protein_label or f"protein_pI_{isoelectric_point:.2f}"
    else:
        assert protein_id is not None
        ref, _, _ = _resolve_protein_reference(protein_id)
        if ref is None:
            msg = (
                f"unknown serum corona protein_id {protein_id!r}; "
                "supply explicit charges or isoelectric_point"
            )
            raise ValueError(msg)
        q_74 = ref.net_charge_ph_74
        q_50 = ref.net_charge_ph_50
        label = protein_label or ref.name

    zp_74 = _validate_finite(zeta_potential_mv, "zeta_potential_mv")
    zp_50 = (
        zp_74
        if zeta_potential_ph_50_mv is None
        else _validate_finite(zeta_potential_ph_50_mv, "zeta_potential_ph_50_mv")
    )

    res_74 = evaluate_electrostatic_interaction(
        zeta_potential_mv=zp_74,
        protein_net_charge=q_74,
        ph=PHYSIOLOGICAL_PH,
        ionic_strength_mol_l=ionic_strength_mol_l,
        separation_nm=separation_nm,
        temperature_c=temperature_c,
        attraction_warn_threshold_kt=attraction_warn_threshold_kt,
    )
    res_50 = evaluate_electrostatic_interaction(
        zeta_potential_mv=zp_50,
        protein_net_charge=q_50,
        ph=LYSOSOMAL_PH,
        ionic_strength_mol_l=ionic_strength_mol_l,
        separation_nm=separation_nm,
        temperature_c=temperature_c,
        attraction_warn_threshold_kt=attraction_warn_threshold_kt,
    )

    sign_flipped = (res_74.interaction_score * res_50.interaction_score) < 0.0
    delta_score = float(res_50.interaction_score - res_74.interaction_score)

    warn = (
        sign_flipped
        or res_74.verification_check.status is CheckStatus.WARN
        or res_50.verification_check.status is CheckStatus.WARN
    )
    check = VerificationCheck(
        check_name="corona_ph_charge_reversal",
        status=CheckStatus.WARN if warn else CheckStatus.PASS,
        mechanism=(
            "Comparison of Debye-screened electrostatic interaction sign and magnitude "
            "between blood pH 7.4 and endosomal/lysosomal pH 5.0"
        ),
        trigger_condition=(
            "Electrostatic interaction flips sign between pH 7.4 and pH 5.0, or attraction "
            f"exceeds {attraction_warn_threshold_kt:.2f} k_B T at either pH"
        ),
        scientific_rationale=(
            "Acidification from serum (pH 7.4) to endosomes/lysosomes (pH 5.0) protonates "
            "proteins with intermediate pI (e.g., transferrin, complement C3), reversing "
            "electrostatic attraction/repulsion and driving corona remodeling or destabilization."
        ),
        measured_vs_threshold=(
            f"protein={label}, score(pH 7.4)={res_74.interaction_score:.3f} k_B T "
            f"({res_74.regime.value}), score(pH 5.0)={res_50.interaction_score:.3f} k_B T "
            f"({res_50.regime.value}), sign_flipped={sign_flipped}"
        ),
    )

    return PhElectrostaticComparisonResult(
        protein_label=label,
        physiological_ph_74=res_74,
        lysosomal_ph_50=res_50,
        sign_flipped=sign_flipped,
        delta_score=delta_score,
        verification_check=check,
        provenance_badge=ProvenanceBadge.MECHANISTIC_MODEL,
    )


def screen_corona_interface(
    identifier: str,
    cache_dir: Path | str,
    *,
    zeta_potential_mv: float,
    zeta_potential_ph_50_mv: float | None = None,
    ionic_strength_mol_l: float = DEFAULT_IONIC_STRENGTH_MOL_L,
    separation_nm: float = DEFAULT_SEPARATION_NM,
    temperature_c: float = DEFAULT_TEMPERATURE_C,
    protein_charge_ph_74: float | None = None,
    protein_charge_ph_50: float | None = None,
    isoelectric_point: float | None = None,
    prefer_source: Literal["auto", "afdb", "pdb"] = "auto",
) -> CoronaInterfaceResult:
    """Run offline local AFDB/PDB cache lookup plus pH 7.4 vs 5.0 electrostatic screening."""
    cache_result = lookup_structure_cache(
        identifier,
        cache_dir,
        prefer_source=prefer_source,
    )
    if protein_charge_ph_74 is not None or protein_charge_ph_50 is not None:
        electrostatics = evaluate_ph_shift_electrostatics(
            zeta_potential_mv=zeta_potential_mv,
            zeta_potential_ph_50_mv=zeta_potential_ph_50_mv,
            protein_charge_ph_74=protein_charge_ph_74,
            protein_charge_ph_50=protein_charge_ph_50,
            ionic_strength_mol_l=ionic_strength_mol_l,
            separation_nm=separation_nm,
            temperature_c=temperature_c,
            protein_label=cache_result.protein_name or cache_result.query,
        )
    elif isoelectric_point is not None:
        electrostatics = evaluate_ph_shift_electrostatics(
            zeta_potential_mv=zeta_potential_mv,
            zeta_potential_ph_50_mv=zeta_potential_ph_50_mv,
            isoelectric_point=isoelectric_point,
            ionic_strength_mol_l=ionic_strength_mol_l,
            separation_nm=separation_nm,
            temperature_c=temperature_c,
            protein_label=cache_result.protein_name or cache_result.query,
        )
    else:
        electrostatics = evaluate_ph_shift_electrostatics(
            zeta_potential_mv=zeta_potential_mv,
            zeta_potential_ph_50_mv=zeta_potential_ph_50_mv,
            protein_id=cache_result.query,
            ionic_strength_mol_l=ionic_strength_mol_l,
            separation_nm=separation_nm,
            temperature_c=temperature_c,
            protein_label=cache_result.protein_name or cache_result.query,
        )

    checks = (
        cache_result.verification_check,
        electrostatics.physiological_ph_74.verification_check,
        electrostatics.lysosomal_ph_50.verification_check,
        electrostatics.verification_check,
    )
    return CoronaInterfaceResult(
        query=cache_result.query,
        structure_cache=cache_result,
        electrostatics=electrostatics,
        verification_checks=checks,
        provenance_badge=ProvenanceBadge.MECHANISTIC_MODEL,
    )


__all__ = [
    "AVOGADRO_CONSTANT_PER_MOL",
    "BOLTZMANN_CONSTANT_J_PER_K",
    "DEFAULT_ATTRACTION_WARN_KT",
    "DEFAULT_IONIC_STRENGTH_MOL_L",
    "DEFAULT_SEPARATION_NM",
    "DEFAULT_TEMPERATURE_C",
    "DEFAULT_TITRATION_SLOPE",
    "ELEMENTARY_CHARGE_C",
    "LYSOSOMAL_PH",
    "PHYSIOLOGICAL_PH",
    "SERUM_CORONA_PROTEINS",
    "V01_CORONA_PROTEINS",
    "V10_CORONA_PROTEINS",
    "VACUUM_PERMITTIVITY_F_PER_M",
    "WATER_RELATIVE_PERMITTIVITY_25C",
    "CacheLookupStatus",
    "CoronaChainReference",
    "CoronaInterfaceResult",
    "CoronaProteinReference",
    "ElectrostaticInteractionResult",
    "ElectrostaticRegime",
    "PhElectrostaticComparisonResult",
    "StructureCacheResult",
    "compute_debye_length_nm",
    "estimate_protein_net_charge",
    "evaluate_electrostatic_interaction",
    "evaluate_ph_shift_electrostatics",
    "lookup_structure_cache",
    "screen_corona_interface",
]
