# new-file: corona module has no existing tests
"""Unit tests for offline corona cache lookup, Debye-Huckel screening, and electrostatics.

Uses strictly synthetic fixtures and pytest tmp_path; never accesses the network.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import socket
from pathlib import Path

import pytest
import yaml

from nanotox_workbench.corona import (
    V01_CORONA_PROTEINS,
    CacheLookupStatus,
    CoronaInterfaceResult,
    ElectrostaticInteractionResult,
    ElectrostaticRegime,
    PhElectrostaticComparisonResult,
    StructureCacheResult,
    compute_debye_length_nm,
    estimate_protein_net_charge,
    evaluate_electrostatic_interaction,
    evaluate_ph_shift_electrostatics,
    lookup_structure_cache,
    screen_corona_interface,
)
from nanotox_workbench.corona.interface import (
    SERUM_CORONA_PROTEINS,
    V10_CORONA_PROTEINS,
)
from nanotox_workbench.schemas.verification import (
    CheckStatus,
    ProvenanceBadge,
    VerificationCheck,
)


def test_debye_length_monotonic_decay_and_reference_scale() -> None:
    """Debye screening length kappa^-1 (nm) decreases monotonically as ionic strength rises."""
    ionic_strengths = [0.0005, 0.001, 0.01, 0.05, 0.15, 0.5, 1.0, 2.0]
    lengths = [compute_debye_length_nm(strength) for strength in ionic_strengths]

    assert all(math.isfinite(val) and val > 0.0 for val in lengths)
    for earlier, later in itertools.pairwise(lengths):
        assert earlier > later

    # Textbook 25 C aqueous Debye scaling: kappa^-1 ~= 0.304 / sqrt(I) nm.
    assert math.isclose(compute_debye_length_nm(1.0), 0.304, rel_tol=0.01)
    assert math.isclose(compute_debye_length_nm(0.01), 3.04, rel_tol=0.01)
    assert math.isclose(compute_debye_length_nm(0.15), 0.785, rel_tol=0.01)


@pytest.mark.parametrize("bad_strength", [0.0, -0.1, float("nan"), float("inf")])
def test_debye_length_rejects_non_positive_or_non_finite_ionic_strength(
    bad_strength: float,
) -> None:
    """Non-positive or non-finite ionic strength raises ValueError."""
    with pytest.raises(ValueError, match="ionic_strength_mol_l"):
        compute_debye_length_nm(bad_strength)


def test_electrostatic_proxy_opposite_vs_like_charge_sign_flip() -> None:
    """Opposite-sign charges attract (positive); like-sign repel (negative); ZP flip inverts."""
    # Synthetic nanoparticle zeta potentials (mV) and synthetic protein net charges (e).
    neg_zp_pos_prot = evaluate_electrostatic_interaction(
        zeta_potential_mv=-30.0,
        protein_net_charge=8.0,
        ph=7.4,
        ionic_strength_mol_l=0.15,
    )
    neg_zp_neg_prot = evaluate_electrostatic_interaction(
        zeta_potential_mv=-30.0,
        protein_net_charge=-8.0,
        ph=7.4,
        ionic_strength_mol_l=0.15,
    )
    pos_zp_neg_prot = evaluate_electrostatic_interaction(
        zeta_potential_mv=30.0,
        protein_net_charge=-8.0,
        ph=7.4,
        ionic_strength_mol_l=0.15,
    )
    pos_zp_pos_prot = evaluate_electrostatic_interaction(
        zeta_potential_mv=30.0,
        protein_net_charge=8.0,
        ph=7.4,
        ionic_strength_mol_l=0.15,
    )

    assert isinstance(neg_zp_pos_prot, ElectrostaticInteractionResult)
    assert neg_zp_pos_prot.interaction_score > 0.0
    assert neg_zp_pos_prot.regime is ElectrostaticRegime.ATTRACTION

    assert neg_zp_neg_prot.interaction_score < 0.0
    assert neg_zp_neg_prot.regime is ElectrostaticRegime.REPULSION

    assert pos_zp_neg_prot.interaction_score > 0.0
    assert pos_zp_neg_prot.regime is ElectrostaticRegime.ATTRACTION

    assert pos_zp_pos_prot.interaction_score < 0.0
    assert pos_zp_pos_prot.regime is ElectrostaticRegime.REPULSION

    # Exact antisymmetry under ZP sign flip.
    assert math.isclose(
        neg_zp_pos_prot.interaction_score,
        -pos_zp_pos_prot.interaction_score,
        rel_tol=1e-12,
    )
    assert math.isclose(
        pos_zp_neg_prot.interaction_score,
        -neg_zp_neg_prot.interaction_score,
        rel_tol=1e-12,
    )

    # Mandatory VerificationCheck and ProvenanceBadge.MECHANISTIC_MODEL.
    for result in (neg_zp_pos_prot, neg_zp_neg_prot, pos_zp_neg_prot, pos_zp_pos_prot):
        assert isinstance(result.verification_check, VerificationCheck)
        assert result.provenance_badge is ProvenanceBadge.MECHANISTIC_MODEL


def test_electrostatic_proxy_neutral_and_salt_screening() -> None:
    """Zero ZP or charge gives neutral zero score; higher salt screens interaction magnitude."""
    neutral = evaluate_electrostatic_interaction(
        zeta_potential_mv=0.0,
        protein_net_charge=-10.0,
        ph=7.4,
    )
    assert neutral.interaction_score == 0.0
    assert neutral.regime is ElectrostaticRegime.NEUTRAL
    assert neutral.verification_check.status is CheckStatus.PASS
    assert neutral.provenance_badge is ProvenanceBadge.MECHANISTIC_MODEL

    low_salt = evaluate_electrostatic_interaction(
        zeta_potential_mv=-25.0,
        protein_net_charge=6.0,
        ph=5.0,
        ionic_strength_mol_l=0.01,
        separation_nm=1.0,
    )
    high_salt = evaluate_electrostatic_interaction(
        zeta_potential_mv=-25.0,
        protein_net_charge=6.0,
        ph=5.0,
        ionic_strength_mol_l=0.5,
        separation_nm=1.0,
    )
    assert low_salt.interaction_score > high_salt.interaction_score > 0.0


def test_ph_74_vs_50_flips_sign_for_charged_at_ph_protein() -> None:
    """A protein with pI between 5.0 and 7.4 flips electrostatic sign between pH 7.4 and 5.0."""
    # Synthetic protein with pI = 6.2: negative at pH 7.4, positive at pH 5.0.
    q_74 = estimate_protein_net_charge(isoelectric_point=6.2, ph=7.4, titration_slope=6.0)
    q_50 = estimate_protein_net_charge(isoelectric_point=6.2, ph=5.0, titration_slope=6.0)
    assert q_74 < 0.0
    assert q_50 > 0.0

    comparison = evaluate_ph_shift_electrostatics(
        zeta_potential_mv=-28.0,
        isoelectric_point=6.2,
        titration_slope=6.0,
        ionic_strength_mol_l=0.15,
        protein_label="synthetic_pi62_protein",
    )

    assert isinstance(comparison, PhElectrostaticComparisonResult)
    assert comparison.physiological_ph_74.ph == pytest.approx(7.4)
    assert comparison.lysosomal_ph_50.ph == pytest.approx(5.0)
    # Negatively charged NP repels negative protein at pH 7.4, attracts positive protein at pH 5.0.
    assert comparison.physiological_ph_74.interaction_score < 0.0
    assert comparison.physiological_ph_74.regime is ElectrostaticRegime.REPULSION
    assert comparison.lysosomal_ph_50.interaction_score > 0.0
    assert comparison.lysosomal_ph_50.regime is ElectrostaticRegime.ATTRACTION
    assert comparison.sign_flipped is True
    assert comparison.verification_check.status is CheckStatus.WARN
    assert comparison.provenance_badge is ProvenanceBadge.MECHANISTIC_MODEL


def test_ph_74_vs_50_explicit_charges_no_flip_case() -> None:
    """Explicit same-sign synthetic charges at pH 7.4 and 5.0 report sign_flipped=False."""
    comparison = evaluate_ph_shift_electrostatics(
        zeta_potential_mv=-20.0,
        protein_charge_ph_74=-12.0,
        protein_charge_ph_50=-2.0,
        ionic_strength_mol_l=0.15,
        protein_label="synthetic_acidic_protein",
    )
    assert comparison.physiological_ph_74.interaction_score < 0.0
    assert comparison.lysosomal_ph_50.interaction_score < 0.0
    assert comparison.sign_flipped is False
    assert comparison.verification_check.status is CheckStatus.PASS
    assert comparison.provenance_badge is ProvenanceBadge.MECHANISTIC_MODEL


def test_cache_miss_returns_structured_not_available_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing AFDB/PDB cache files return structured not-available without any network call."""

    def _forbid_network(*args: object, **kwargs: object) -> None:
        msg = "network access is strictly forbidden during cache lookup"
        raise AssertionError(msg)

    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    missing_cache = tmp_path / "nonexistent_cache"

    for identifier in ("P02768", "P02787", "P01024", "1AO6", "3V83", "2A73"):
        res_empty = lookup_structure_cache(identifier, empty_cache)
        assert isinstance(res_empty, StructureCacheResult)
        assert res_empty.available is False
        assert res_empty.status is CacheLookupStatus.NOT_AVAILABLE
        assert res_empty.file_path is None
        assert res_empty.sha256 is None
        assert res_empty.provenance_badge is ProvenanceBadge.UNAVAILABLE
        assert isinstance(res_empty.verification_check, VerificationCheck)
        assert res_empty.verification_check.status is CheckStatus.WARN

        res_missing = lookup_structure_cache(identifier, missing_cache)
        assert res_missing.available is False
        assert res_missing.status is CacheLookupStatus.NOT_AVAILABLE

    # Cache lookup must be strictly read-only: missing directory was not created.
    assert not missing_cache.exists()


@pytest.mark.parametrize(
    ("identifier", "filename", "expected_kind", "expected_uniprot", "expected_pdb"),
    [
        ("P02768", "AF-P02768-F1-model_v6.cif", "afdb", "P02768", "1AO6"),
        ("P02787", "AF-P02787-F1-model_v6.cif", "afdb", "P02787", "3V83"),
        ("P01024", "AF-P01024-F1-model_v6.cif", "afdb", "P01024", "2A73"),
        ("1AO6", "1AO6.cif", "pdb", "P02768", "1AO6"),
        ("3V83", "3V83.cif", "pdb", "P02787", "3V83"),
        ("2A73", "2A73.cif", "pdb", "P01024", "2A73"),
    ],
)
def test_cache_hit_reads_synthetic_local_file_by_uniprot_or_pdb_id(
    tmp_path: Path,
    identifier: str,
    filename: str,
    expected_kind: str,
    expected_uniprot: str,
    expected_pdb: str,
) -> None:
    """Cache lookup finds local AFDB/PDB files by UniProt accession or PDB ID with SHA-256."""
    payload = b"data_synthetic_structure\n# synthetic placeholder for unit test\n"
    target = tmp_path / filename
    target.write_bytes(payload)

    result = lookup_structure_cache(identifier, tmp_path)

    assert result.available is True
    assert result.status is CacheLookupStatus.HIT
    assert result.source_kind == expected_kind
    assert result.uniprot_id == expected_uniprot
    assert result.pdb_id == expected_pdb
    assert result.file_path == target
    assert result.size_bytes == len(payload)
    assert result.sha256 == hashlib.sha256(payload).hexdigest()
    assert result.verification_check.status is CheckStatus.PASS


def test_cache_lookup_rejects_path_traversal(tmp_path: Path) -> None:
    """Identifiers containing path traversal tokens raise ValueError."""
    for unsafe in ("", "   ", "../P02768", "a/b", "a\\b", "C:P02768"):
        with pytest.raises(ValueError, match="identifier"):
            lookup_structure_cache(unsafe, tmp_path)


def test_v01_panel_and_screen_corona_interface_offline(tmp_path: Path) -> None:
    """v0.1 panel includes HSA, transferrin, C3 and screens offline with cache fallback."""
    assert set(V01_CORONA_PROTEINS) == {"hsa", "transferrin", "c3"}

    result = screen_corona_interface(
        identifier="P02787",
        cache_dir=tmp_path,
        zeta_potential_mv=-25.0,
        ionic_strength_mol_l=0.15,
    )
    assert isinstance(result, CoronaInterfaceResult)
    assert result.structure_cache.available is False
    assert result.structure_cache.status is CacheLookupStatus.NOT_AVAILABLE
    assert result.electrostatics.sign_flipped is True
    assert result.provenance_badge is ProvenanceBadge.MECHANISTIC_MODEL
    assert len(result.verification_checks) >= 2


def test_full_six_protein_serum_corona_panel_and_manifest_alignment() -> None:
    """Full v1.0 serum corona panel covers 6 proteins and aligns with pinned manifest sources."""
    expected_keys = {"hsa", "transferrin", "c3", "apoa1", "igg_fc", "fibrinogen"}
    assert set(SERUM_CORONA_PROTEINS) == expected_keys
    assert V10_CORONA_PROTEINS == SERUM_CORONA_PROTEINS
    assert set(V01_CORONA_PROTEINS) == {"hsa", "transferrin", "c3"}

    fib = SERUM_CORONA_PROTEINS["fibrinogen"]
    assert fib.uniprot_ids == ("P02671", "P02675", "P02679")
    assert fib.pdb_id == "3GHG"
    assert SERUM_CORONA_PROTEINS["apoa1"].uniprot_id == "P02647"
    assert SERUM_CORONA_PROTEINS["apoa1"].pdb_id == "3R2P"
    assert SERUM_CORONA_PROTEINS["igg_fc"].uniprot_id == "P01857"
    assert SERUM_CORONA_PROTEINS["igg_fc"].pdb_id == "3AVE"

    manifest_path = Path(__file__).resolve().parents[2] / "data" / "manifests" / "v01_sources.yaml"
    manifest_raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    by_id = {entry["source_id"]: entry for entry in manifest_raw["sources"]}

    for ref in SERUM_CORONA_PROTEINS.values():
        assert ref.afdb_source_id in by_id
        assert ref.pdb_source_id in by_id
        assert by_id[ref.afdb_source_id]["data_origin"] == "real_public"
        assert by_id[ref.pdb_source_id]["data_origin"] == "real_public"
        assert "CC-BY-4.0" in by_id[ref.afdb_source_id]["licence"]
        assert "CC0" in by_id[ref.pdb_source_id]["licence"]
        for chain in ref.chains:
            assert chain.afdb_source_id in by_id
            assert by_id[chain.afdb_source_id]["data_origin"] == "real_public"
            assert "CC-BY-4.0" in by_id[chain.afdb_source_id]["licence"]


def test_v10_corona_cache_miss_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing ApoA1, IgG Fc, and fibrinogen chain/PDB files degrade offline without network."""

    def _forbid_network(*args: object, **kwargs: object) -> None:
        msg = "network access is strictly forbidden during cache lookup"
        raise AssertionError(msg)

    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    empty_cache = tmp_path / "empty_v10_cache"
    empty_cache.mkdir()

    for identifier in (
        "P02647",
        "P01857",
        "P02671",
        "P02675",
        "P02679",
        "3R2P",
        "3AVE",
        "3GHG",
        "apoa1",
        "igg_fc",
        "fibrinogen",
    ):
        res = lookup_structure_cache(identifier, empty_cache)
        assert res.available is False
        assert res.status is CacheLookupStatus.NOT_AVAILABLE
        assert res.provenance_badge is ProvenanceBadge.UNAVAILABLE
        assert res.verification_check.status is CheckStatus.WARN
        assert res.source_id is not None


@pytest.mark.parametrize(
    ("identifier", "filename", "expected_kind", "expected_uniprot", "expected_pdb", "expected_sid"),
    [
        (
            "P02647",
            "AF-P02647-F1-model_v6.cif",
            "afdb",
            "P02647",
            "3R2P",
            "afdb_apoa1_p02647",
        ),
        ("3R2P", "3R2P.cif", "pdb", "P02647", "3R2P", "rcsb_pdb_3r2p_apoa1"),
        (
            "P01857",
            "AF-P01857-F1-model_v6.cif",
            "afdb",
            "P01857",
            "3AVE",
            "afdb_igg_fc_p01857",
        ),
        ("3AVE", "3AVE.cif", "pdb", "P01857", "3AVE", "rcsb_pdb_3ave_igg_fc"),
        (
            "P02671",
            "AF-P02671-F1-model_v6.cif",
            "afdb",
            "P02671",
            "3GHG",
            "afdb_fibrinogen_alpha_p02671",
        ),
        (
            "P02675",
            "AF-P02675-F1-model_v6.cif",
            "afdb",
            "P02675",
            "3GHG",
            "afdb_fibrinogen_beta_p02675",
        ),
        (
            "P02679",
            "AF-P02679-F1-model_v6.cif",
            "afdb",
            "P02679",
            "3GHG",
            "afdb_fibrinogen_gamma_p02679",
        ),
        ("3GHG", "3GHG.cif", "pdb", "P02671", "3GHG", "rcsb_pdb_3ghg_fibrinogen"),
        (
            "fibrinogen",
            "AF-P02675-F1-model_v6.cif",
            "afdb",
            "P02675",
            "3GHG",
            "afdb_fibrinogen_beta_p02675",
        ),
    ],
)
def test_v10_corona_cache_hit_by_uniprot_pdb_or_panel_key(
    tmp_path: Path,
    identifier: str,
    filename: str,
    expected_kind: str,
    expected_uniprot: str,
    expected_pdb: str,
    expected_sid: str,
) -> None:
    """Cache lookup resolves ApoA1, IgG1 Fc, and fibrinogen alpha/beta/gamma chain structures."""
    payload = b"data_synthetic_v10_structure\n# synthetic placeholder\n"
    target = tmp_path / filename
    target.write_bytes(payload)

    result = lookup_structure_cache(identifier, tmp_path)

    assert result.available is True
    assert result.status is CacheLookupStatus.HIT
    assert result.source_kind == expected_kind
    assert result.source_id == expected_sid
    assert result.uniprot_id == expected_uniprot
    assert result.pdb_id == expected_pdb
    assert result.file_path == target
    assert result.sha256 == hashlib.sha256(payload).hexdigest()
    assert result.verification_check.status is CheckStatus.PASS


@pytest.mark.parametrize(
    "identifier",
    ["apoa1", "igg_fc", "fibrinogen", "P02647", "P01857", "P02671", "P02675", "P02679"],
)
def test_v10_corona_screen_interface_offline_electrostatics(
    tmp_path: Path,
    identifier: str,
) -> None:
    """All newly added panel proteins screen offline with pH 7.4 -> 5.0 charge reversal."""
    result = screen_corona_interface(
        identifier=identifier,
        cache_dir=tmp_path,
        zeta_potential_mv=-25.0,
        ionic_strength_mol_l=0.15,
    )
    assert isinstance(result, CoronaInterfaceResult)
    assert result.structure_cache.available is False
    assert result.electrostatics.physiological_ph_74.interaction_score < 0.0
    assert result.electrostatics.lysosomal_ph_50.interaction_score > 0.0
    assert result.electrostatics.sign_flipped is True
    assert result.provenance_badge is ProvenanceBadge.MECHANISTIC_MODEL
    assert len(result.verification_checks) == 4


def test_corona_cache_prefer_source_subdirs_and_v4_fallback(tmp_path: Path) -> None:
    """Exercise prefer_source, afdb/ and pdb/ subdirectories, and v4/unknown-ID fallbacks."""
    from nanotox_workbench.corona.interface import lookup_structure_cache

    afdb_dir = tmp_path / "afdb"
    afdb_dir.mkdir()
    afdb_file = afdb_dir / "AF-Q99999-F1-model_v6.cif"
    afdb_file.write_bytes(b"data_unknown_afdb\n")
    hit_afdb = lookup_structure_cache("Q99999", tmp_path, prefer_source="afdb")
    assert hit_afdb.available is True
    assert hit_afdb.source_kind == "afdb"

    pdb_dir = tmp_path / "pdb"
    pdb_dir.mkdir()
    pdb_file = pdb_dir / "9XYZ.pdb"
    pdb_file.write_bytes(b"HEADER TEST\n")
    hit_pdb = lookup_structure_cache("9xyz", tmp_path, prefer_source="pdb")
    assert hit_pdb.available is True
    assert hit_pdb.source_kind == "pdb"

    v4_file = tmp_path / "AF-Q88888-F1-model_v4.cif"
    v4_file.write_bytes(b"data_v4\n")
    hit_v4 = lookup_structure_cache("AF-Q88888-F1", tmp_path)
    assert hit_v4.available is True
    assert hit_v4.file_path == v4_file.resolve()


def test_corona_charge_spec_validation_and_ph50_zeta_reversal() -> None:
    """Reject ambiguous/partial charge specs and handle distinct NP zeta at pH 5.0."""
    from nanotox_workbench.corona.interface import evaluate_ph_shift_electrostatics

    with pytest.raises(ValueError, match="exactly one"):
        evaluate_ph_shift_electrostatics(
            zeta_potential_mv=-20.0,
            isoelectric_point=5.5,
            protein_id="hsa",
        )
    with pytest.raises(ValueError, match="both protein_charge_ph_74"):
        evaluate_ph_shift_electrostatics(
            zeta_potential_mv=-20.0,
            protein_charge_ph_74=-5.0,
        )
    with pytest.raises(ValueError, match="unknown serum corona protein_id"):
        evaluate_ph_shift_electrostatics(
            zeta_potential_mv=-20.0,
            protein_id="not_a_protein",
        )
    with pytest.raises(ValueError, match="finite"):
        evaluate_ph_shift_electrostatics(
            zeta_potential_mv=float("nan"),
            protein_charge_ph_74=-5.0,
            protein_charge_ph_50=2.0,
        )

    # Distinct NP zeta reversal at lysosomal pH 5.0 (-20 mV -> +10 mV)
    cmp = evaluate_ph_shift_electrostatics(
        zeta_potential_mv=-20.0,
        zeta_potential_ph_50_mv=10.0,
        protein_charge_ph_74=-5.0,
        protein_charge_ph_50=-5.0,
    )
    assert cmp.physiological_ph_74.interaction_score < 0.0
    assert cmp.lysosomal_ph_50.interaction_score > 0.0
    assert cmp.sign_flipped is True
