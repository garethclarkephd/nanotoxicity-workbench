"""Unit tests for RDKit ligand conformers, Flory regimes, steric burial, SASA, and charge."""

from pathlib import Path

import pytest
import yaml

from nanotox_workbench.ligands import (
    ConformerAnalysisResult,
    FloryRegime,
    ReactiveSASAResult,
    StericBurialResult,
    analyze_ligand_conformers,
    analyze_ligand_spec,
    charge_estimate,
    classify_flory_regime,
    compute_reactive_sasa,
    compute_steric_burial,
)
from nanotox_workbench.schemas.nanoparticle import fe3o4_sio2_peg_rgd_fixture
from nanotox_workbench.schemas.verification import ProvenanceBadge


def _load_manifest_smiles() -> dict[str, str]:
    """Load verified PubChem ligand SMILES from data/manifests/v01_sources.yaml."""
    manifest_path = Path(__file__).resolve().parents[2] / "data" / "manifests" / "v01_sources.yaml"
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    return {
        entry["source_id"]: entry["smiles"]
        for entry in raw["sources"]
        if str(entry.get("source_id", "")).startswith("pubchem_") and "smiles" in entry
    }


MANIFEST_SMILES = _load_manifest_smiles()
PEG4_SMILES = MANIFEST_SMILES["pubchem_cid_8200_peg4"]
PEG8_SMILES = MANIFEST_SMILES["pubchem_cid_78798_peg8"]
MPEG8_SMILES = MANIFEST_SMILES["pubchem_cid_526558_mpeg8"]
APTES_SMILES = MANIFEST_SMILES["pubchem_cid_13521_aptes"]
THIOL_PEG4_SMILES = MANIFEST_SMILES["pubchem_cid_10465720_thiol_peg4"]
LINEAR_RGD_SMILES = MANIFEST_SMILES["pubchem_cid_3328704_linear_rgd"]
CYCLIC_RGDFK_SMILES = MANIFEST_SMILES["pubchem_cid_10196873_cyclic_rgdfk"]


def test_peg_grafting_sweep_transitions_mushroom_to_brush() -> None:
    """Increasing PEG grafting density must transition mushroom -> transition -> brush."""
    # PEG-like monomer: a = 0.35 nm, N = 45 (PEG2000-scale) -> R_F = 0.35 * 45^0.6 ~ 3.437 nm
    a_nm = 0.35
    n_monomers = 45
    expected_rf = a_nm * (n_monomers**0.6)
    sigma_crossover = 1.0 / (expected_rf**2)

    densities = [
        sigma_crossover * 0.25,  # D = 2.0 * R_F -> mushroom
        sigma_crossover * 1.0,  # D = 1.0 * R_F -> transition
        sigma_crossover * 4.0,  # D = 0.5 * R_F -> brush
    ]
    results = [
        classify_flory_regime(
            sigma,
            monomer_length_nm=a_nm,
            degree_of_polymerization=n_monomers,
            transition_tolerance=0.15,
        )
        for sigma in densities
    ]

    assert [r.regime for r in results] == [
        FloryRegime.MUSHROOM,
        FloryRegime.TRANSITION,
        FloryRegime.BRUSH,
    ]
    assert results[0].flory_radius_nm == pytest.approx(expected_rf, rel=1e-6)
    assert (
        results[0].anchor_spacing_nm > results[1].anchor_spacing_nm > results[2].anchor_spacing_nm
    )
    assert results[0].ratio_d_over_rf == pytest.approx(2.0, rel=1e-6)
    assert results[1].ratio_d_over_rf == pytest.approx(1.0, rel=1e-6)
    assert results[2].ratio_d_over_rf == pytest.approx(0.5, rel=1e-6)
    assert results[2].estimated_brush_height_nm > results[0].estimated_brush_height_nm
    assert results[0].transition_band == pytest.approx((0.85, 1.15))
    assert results[0].provenance_badge is ProvenanceBadge.MECHANISTIC_MODEL


def test_classify_flory_regime_accepts_direct_flory_radius() -> None:
    """classify_flory_regime must accept explicit flory_radius_nm without monomer params."""
    mushroom = classify_flory_regime(0.05, flory_radius_nm=2.0)
    brush = classify_flory_regime(1.0, flory_radius_nm=2.0)

    assert mushroom.regime is FloryRegime.MUSHROOM
    assert brush.regime is FloryRegime.BRUSH
    assert brush.monomer_length_nm is None
    assert brush.degree_of_polymerization is None


def test_buried_short_peptide_has_lower_accessible_fraction_than_exposed_linker() -> None:
    """A short co-grafted RGD peptide under a taller PEG brush must be less accessible."""
    rgd_conf = analyze_ligand_conformers(LINEAR_RGD_SMILES, n_conformers=5, seed=101)
    peg8_conf = analyze_ligand_conformers(PEG8_SMILES, n_conformers=5, seed=101)

    brush_height_nm = max(peg8_conf.end_to_end_distance_nm.mean_nm, 2.5)
    short_reach_nm = min(rgd_conf.end_to_end_distance_nm.mean_nm, brush_height_nm * 0.45)
    long_reach_nm = brush_height_nm * 1.25

    buried: StericBurialResult = compute_steric_burial(
        target_reach_nm=short_reach_nm,
        brush_height_nm=brush_height_nm,
        brush_grafting_density_per_nm2=1.2,
        brush_flory_radius_nm=1.8,
    )
    exposed: StericBurialResult = compute_steric_burial(
        target_reach_nm=long_reach_nm,
        brush_height_nm=brush_height_nm,
        brush_grafting_density_per_nm2=1.2,
        brush_flory_radius_nm=1.8,
    )

    assert buried.brush_regime is FloryRegime.BRUSH
    assert 0.0 < buried.burial_ratio <= 1.0
    assert buried.accessible_fraction == pytest.approx(1.0 - buried.burial_ratio)
    assert exposed.burial_ratio == pytest.approx(0.0)
    assert exposed.accessible_fraction == pytest.approx(1.0)
    assert buried.accessible_fraction < exposed.accessible_fraction
    assert buried.recess_depth_nm > 0.0
    assert exposed.recess_depth_nm == pytest.approx(0.0)

    # Higher brush density in the mushroom regime increases occlusion monotonically.
    sparse_burial = compute_steric_burial(
        target_reach_nm=short_reach_nm,
        brush_height_nm=brush_height_nm,
        brush_grafting_density_per_nm2=0.05,
        brush_flory_radius_nm=1.8,
    )
    assert sparse_burial.brush_regime is FloryRegime.MUSHROOM
    assert sparse_burial.burial_ratio < buried.burial_ratio


def test_deterministic_seed_reproducibility() -> None:
    """Two runs with the same seed must produce identical conformer and SASA outputs."""
    run1: ConformerAnalysisResult = analyze_ligand_conformers(PEG8_SMILES, n_conformers=6, seed=42)
    run2: ConformerAnalysisResult = analyze_ligand_conformers(PEG8_SMILES, n_conformers=6, seed=42)
    assert run1 == run2
    assert run1.force_field == "MMFF94s"
    assert run1.n_conformers_generated == 6
    assert run1.end_to_end_distance_nm.mean_nm > 0.0
    assert run1.radius_of_gyration_nm.mean_nm > 0.0
    assert run1.descriptors.molecular_weight_da == pytest.approx(370.44, abs=0.2)
    assert run1.descriptors.hbd == 2
    assert run1.descriptors.hba == 9
    assert run1.descriptors.rotatable_bonds > 10
    assert run1.descriptors.formal_charge == 0
    assert run1.provenance_badge is ProvenanceBadge.MECHANISTIC_MODEL

    sasa1: ReactiveSASAResult = compute_reactive_sasa(
        LINEAR_RGD_SMILES, n_conformers=5, seed=42, accessible_fraction=0.6
    )
    sasa2: ReactiveSASAResult = compute_reactive_sasa(
        LINEAR_RGD_SMILES, n_conformers=5, seed=42, accessible_fraction=0.6
    )
    assert sasa1 == sasa2


def test_reactive_sasa_partitioning_and_accessibility_scaling() -> None:
    """Reactive SASA must partition polar/apolar areas and scale with accessible fraction."""
    exposed = compute_reactive_sasa(
        LINEAR_RGD_SMILES, n_conformers=4, seed=7, accessible_fraction=1.0
    )
    buried = compute_reactive_sasa(
        LINEAR_RGD_SMILES, n_conformers=4, seed=7, accessible_fraction=0.25
    )

    assert exposed.total_sasa_a2 > 0.0
    assert exposed.reactive_atom_sasa_a2 > 0.0
    assert exposed.polar_sasa_a2 + exposed.apolar_sasa_a2 == pytest.approx(
        exposed.total_sasa_a2, rel=1e-6
    )
    assert exposed.total_sasa_nm2 == pytest.approx(exposed.total_sasa_a2 / 100.0, rel=1e-6)
    assert buried.reactive_atom_sasa_nm2 == pytest.approx(exposed.reactive_atom_sasa_nm2, rel=1e-6)
    assert buried.accessible_reactive_sasa_nm2 == pytest.approx(
        exposed.accessible_reactive_sasa_nm2 * 0.25, rel=1e-6
    )
    assert buried.accessible_reactive_sasa_nm2 < exposed.accessible_reactive_sasa_nm2


def test_charge_estimate_ph_74_vs_50() -> None:
    """Henderson-Hasselbalch charge must capture lysosomal pH 5.0 vs physiological 7.4 shifts."""
    peg8_74 = charge_estimate(PEG8_SMILES, ph=7.4)
    peg8_50 = charge_estimate(PEG8_SMILES, ph=5.0)
    assert peg8_74.estimated_charge == pytest.approx(0.0, abs=1e-6)
    assert peg8_50.estimated_charge == pytest.approx(0.0, abs=1e-6)

    rgd_74 = charge_estimate(LINEAR_RGD_SMILES, ph=7.4)
    rgd_50 = charge_estimate(LINEAR_RGD_SMILES, ph=5.0)
    assert rgd_50.estimated_charge > rgd_74.estimated_charge
    assert len(rgd_74.groups) >= 3

    aptes_74 = charge_estimate(APTES_SMILES, ph=7.4)
    assert aptes_74.estimated_charge == pytest.approx(1.0, abs=0.02)

    thiol_74 = charge_estimate(THIOL_PEG4_SMILES, ph=7.4)
    thiol_50 = charge_estimate(THIOL_PEG4_SMILES, ph=5.0)
    assert thiol_74.estimated_charge < thiol_50.estimated_charge
    assert thiol_50.estimated_charge == pytest.approx(0.0, abs=0.01)

    cyclic_74 = charge_estimate(CYCLIC_RGDFK_SMILES, ph=7.4)
    cyclic_50 = charge_estimate(CYCLIC_RGDFK_SMILES, ph=5.0)
    assert cyclic_50.estimated_charge > cyclic_74.estimated_charge
    assert cyclic_74.estimated_charge == pytest.approx(1.0, abs=0.05)


def test_peg8_longer_than_peg4_and_ligand_spec_reuse() -> None:
    """PEG8 must be longer than PEG4, and benchmark LigandSpec objects must analyze cleanly."""
    peg4 = analyze_ligand_conformers(PEG4_SMILES, n_conformers=6, seed=11)
    peg8 = analyze_ligand_conformers(PEG8_SMILES, n_conformers=6, seed=11)
    assert peg8.end_to_end_distance_nm.mean_nm > peg4.end_to_end_distance_nm.mean_nm
    assert peg8.descriptors.molecular_weight_da > peg4.descriptors.molecular_weight_da

    spec = fe3o4_sio2_peg_rgd_fixture()
    mpeg8_spec = spec.ligands[1]
    result = analyze_ligand_spec(mpeg8_spec, n_conformers=4, seed=11)
    assert result.ligand.name == mpeg8_spec.name
    assert (
        result.conformers.canonical_smiles
        == analyze_ligand_conformers(MPEG8_SMILES, n_conformers=1, seed=11).canonical_smiles
    )
    assert result.flory_regime.grafting_density_per_nm2 == pytest.approx(
        mpeg8_spec.grafting_density_per_nm2
    )
    assert result.charge_ph_74.estimated_charge == pytest.approx(0.0, abs=1e-6)
    assert result.charge_ph_50.estimated_charge == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    "fn,args,kwargs",
    [
        (analyze_ligand_conformers, ("not-a-valid-smiles",), {}),
        (analyze_ligand_conformers, ("",), {}),
        (analyze_ligand_conformers, (PEG4_SMILES,), {"n_conformers": 0}),
        (classify_flory_regime, (0.0,), {"flory_radius_nm": 2.0}),
        (classify_flory_regime, (1.0,), {}),
        (
            classify_flory_regime,
            (1.0,),
            {"flory_radius_nm": 2.0, "monomer_length_nm": 0.35, "degree_of_polymerization": 10},
        ),
        (compute_steric_burial, (1.0, 0.0, 1.0), {}),
        (compute_reactive_sasa, (PEG4_SMILES,), {"accessible_fraction": 1.2}),
        (charge_estimate, (PEG4_SMILES, -0.5), {}),
        (charge_estimate, (PEG4_SMILES, 14.5), {}),
    ],
)
def test_invalid_inputs_raise_value_error(fn: object, args: tuple, kwargs: dict) -> None:
    """Invalid chemical or physical parameters must raise ValueError."""
    with pytest.raises(ValueError):
        fn(*args, **kwargs)  # type: ignore[operator]


def test_analyze_ligand_spec_converts_rg_to_flory_radius() -> None:
    """analyze_ligand_spec must convert R_g to R_F = sqrt(6) * R_g unless overridden."""
    import math

    spec = fe3o4_sio2_peg_rgd_fixture()
    mpeg8_spec = spec.ligands[1]
    result = analyze_ligand_spec(mpeg8_spec, n_conformers=4, seed=11)
    expected_rf = math.sqrt(6.0) * result.conformers.radius_of_gyration_nm.mean_nm
    assert result.flory_regime.flory_radius_nm == pytest.approx(expected_rf, rel=1e-6)

    overridden = analyze_ligand_spec(mpeg8_spec, n_conformers=4, seed=11, flory_radius_nm=3.2)
    assert overridden.flory_regime.flory_radius_nm == pytest.approx(3.2, rel=1e-6)


def test_compute_steric_burial_inverts_alexander_de_gennes_when_rf_omitted() -> None:
    """Omitting brush_flory_radius_nm must invert H = R_F * (R_F / D)^((1-nu)/nu)."""
    flory = classify_flory_regime(1.0, flory_radius_nm=2.0, flory_exponent=0.6)
    burial = compute_steric_burial(
        target_reach_nm=1.0,
        brush_height_nm=flory.estimated_brush_height_nm,
        brush_grafting_density_per_nm2=1.0,
        flory_exponent=0.6,
    )
    assert burial.brush_flory_radius_nm == pytest.approx(2.0, rel=1e-6)
    assert burial.brush_flory_radius_nm < flory.estimated_brush_height_nm


def test_charge_estimate_handles_protonated_amines_quaternary_and_anilides() -> None:
    """Pre-protonated amines must titrate like neutral forms; anilides stay neutral."""
    # Pre-protonated primary, secondary, tertiary amines match neutral forms across pH
    for neutral, protonated in [
        ("CCN", "CC[NH3+]"),
        ("CCNC", "CC[NH2+]C"),
        ("CCN(C)C", "CC[NH+](C)C"),
    ]:
        assert charge_estimate(protonated, ph=7.4).estimated_charge == pytest.approx(
            charge_estimate(neutral, ph=7.4).estimated_charge, abs=1e-6
        )
        assert charge_estimate(protonated, ph=13.0).estimated_charge == pytest.approx(
            charge_estimate(neutral, ph=13.0).estimated_charge, abs=1e-6
        )
        assert charge_estimate(protonated, ph=13.0).estimated_charge < 0.05

    # Permanent quaternary ammonium remains +1 even at pH 13
    assert charge_estimate("C[N+](C)(C)C", ph=13.0).estimated_charge == pytest.approx(1.0, abs=1e-6)

    # Acetanilide (anilide amide) must not match basic aromatic_amine even at pH 2
    assert charge_estimate("CC(=O)Nc1ccccc1", ph=2.0).estimated_charge == pytest.approx(
        0.0, abs=1e-6
    )
    # Aniline itself remains basic at pH 2
    assert charge_estimate("Nc1ccccc1", ph=2.0).estimated_charge > 0.99


def test_conformer_embedding_retry_uff_fallback_and_bad_smiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover random-coord retry, UFF fallback when MMFF lacks params, and invalid SMILES."""
    from rdkit.Chem import AllChem

    from nanotox_workbench.ligands import sterics

    with pytest.raises(ValueError):
        analyze_ligand_conformers("NOT_A_SMILES_%%%", n_conformers=2, seed=1)
    with pytest.raises(ValueError):
        analyze_ligand_conformers("C(C)(C)(C)(C)C", n_conformers=2, seed=1)

    # Force first ETKDGv3 attempt empty -> succeeds on useRandomCoords=True retry
    real_embed = AllChem.EmbedMultipleConfs
    calls = {"n": 0}

    def _retry_embed(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return []
        return real_embed(*args, **kwargs)

    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", _retry_embed)
    monkeypatch.setattr(AllChem, "MMFFHasAllMoleculeParams", lambda mol: False)
    res = analyze_ligand_conformers("CCO", n_conformers=2, seed=42)
    assert calls["n"] == 2
    assert res.force_field == "UFF"

    # Both embed attempts empty -> raises ValueError
    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", lambda *a, **k: [])
    with pytest.raises(ValueError, match="failed to embed"):
        sterics._embed_and_optimize(
            sterics.Chem.MolFromSmiles("CCO"),
            n_conformers=1,
            seed=42,
            max_iters=50,
        )


def test_silane_anchor_buried_under_peg8_brush() -> None:
    """Short APTES silane anchor beneath a PEG8 brush reports reduced accessible_fraction."""
    import math

    aptes = analyze_ligand_conformers("NCCCCC", n_conformers=3, seed=42)
    peg8 = analyze_ligand_conformers("COCCOCCOCCOCCOCCOCCOCCOCCO", n_conformers=3, seed=42)
    peg8_rf = math.sqrt(6.0) * peg8.radius_of_gyration_nm.mean_nm
    peg8_flory = classify_flory_regime(1.0, flory_radius_nm=peg8_rf)
    burial = compute_steric_burial(
        target_reach_nm=aptes.end_to_end_distance_nm.mean_nm,
        brush_height_nm=peg8_flory.estimated_brush_height_nm,
        brush_grafting_density_per_nm2=1.0,
        brush_flory_radius_nm=peg8_flory.flory_radius_nm,
    )
    assert 0.0 <= burial.accessible_fraction < 1.0
