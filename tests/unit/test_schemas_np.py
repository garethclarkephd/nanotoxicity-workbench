"""Unit tests for nanoparticle core-shell schemas and benchmark fixture invariants."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from rdkit import Chem
from rdkit.Chem import Descriptors

from nanotox_workbench.schemas.nanoparticle import (
    AnchorType,
    CoreDistribution,
    DataOrigin,
    DistributionKind,
    LayerSpec,
    NanoparticleSpec,
    fe3o4_au_thiol_peg_fixture,
    fe3o4_sio2_peg_rgd_fixture,
)


def _make_layer(**overrides: object) -> LayerSpec:
    payload: dict[str, object] = {
        "material": "SiO2",
        "density_g_cm3": 2.20,
        "thickness_nm": 4.0,
        "thickness_sd_nm": 0.3,
        "porosity": 0.1,
        "eccentricity_offset_nm": (0.2, 0.0, 0.0),
        "coverage_fraction": 0.95,
        "data_origin": DataOrigin.UNIT_TEST_SYNTHETIC,
    }
    payload.update(overrides)
    return LayerSpec.model_validate(payload)


@pytest.mark.parametrize("valid_porosity", [0.0, 0.25, 0.999])
def test_layer_porosity_accepts_half_open_unit_interval(valid_porosity: float) -> None:
    """Layer porosity must accept values in [0, 1)."""
    layer = _make_layer(porosity=valid_porosity)
    assert layer.porosity == pytest.approx(valid_porosity)


@pytest.mark.parametrize("invalid_porosity", [-0.01, 1.0, 1.2])
def test_layer_porosity_rejects_outside_half_open_interval(invalid_porosity: float) -> None:
    """Layer porosity must reject negative values and values >= 1.0."""
    with pytest.raises(ValidationError):
        _make_layer(porosity=invalid_porosity)


@pytest.mark.parametrize("valid_coverage", [0.01, 0.5, 1.0])
def test_layer_coverage_accepts_positive_up_to_one(valid_coverage: float) -> None:
    """Patchy coverage fraction must accept values in (0, 1]."""
    layer = _make_layer(coverage_fraction=valid_coverage)
    assert layer.coverage_fraction == pytest.approx(valid_coverage)


@pytest.mark.parametrize("invalid_coverage", [-0.1, 0.0, 1.01])
def test_layer_coverage_rejects_zero_negative_or_above_one(invalid_coverage: float) -> None:
    """Patchy coverage fraction must reject <= 0.0 and > 1.0."""
    with pytest.raises(ValidationError):
        _make_layer(coverage_fraction=invalid_coverage)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"distribution": DistributionKind.MONODISPERSE, "radius_nm": 0.0},
        {"distribution": DistributionKind.MONODISPERSE, "radius_nm": -5.0},
        {
            "distribution": DistributionKind.LOGNORMAL,
            "radius_nm": 6.0,
            "sigma_ln": 0.2,
            "min_radius_nm": 0.0,
            "max_radius_nm": 15.0,
        },
        {
            "distribution": DistributionKind.LOGNORMAL,
            "radius_nm": 6.0,
            "sigma_ln": 0.2,
            "min_radius_nm": -1.0,
            "max_radius_nm": 15.0,
        },
        {
            "distribution": DistributionKind.LOGNORMAL,
            "radius_nm": 6.0,
            "sigma_ln": 0.2,
            "min_radius_nm": 8.0,
            "max_radius_nm": 15.0,
        },
        {
            "distribution": DistributionKind.LOGNORMAL,
            "radius_nm": 6.0,
            "sigma_ln": 0.2,
            "min_radius_nm": 2.5,
            "max_radius_nm": 5.0,
        },
        {
            "distribution": DistributionKind.LOGNORMAL,
            "radius_nm": 6.0,
            "sigma_ln": 0.0,
            "min_radius_nm": 2.5,
            "max_radius_nm": 15.0,
        },
        {
            "distribution": DistributionKind.MONODISPERSE,
            "radius_nm": 6.0,
            "sigma_ln": 0.15,
        },
    ],
)
def test_core_distribution_enforces_positive_radii_and_truncation(
    bad_kwargs: dict[str, object],
) -> None:
    """CoreDistribution must reject non-positive radii, inverted bounds, and invalid sigma."""
    with pytest.raises(ValidationError):
        CoreDistribution.model_validate(bad_kwargs)


def test_real_public_spec_rejects_synthetic_layer() -> None:
    """A real_public NanoparticleSpec must not contain unit_test_synthetic layers."""
    synthetic_layer = _make_layer(data_origin=DataOrigin.UNIT_TEST_SYNTHETIC)
    with pytest.raises(ValidationError, match="unit_test_synthetic"):
        NanoparticleSpec(
            name="InvalidMixedOriginNP",
            core_material="Fe3O4",
            core_density_g_cm3=5.20,
            core=CoreDistribution(radius_nm=5.0),
            layers=(synthetic_layer,),
            data_origin=DataOrigin.REAL_PUBLIC,
        )


def test_fe3o4_sio2_peg_rgd_fixture_roundtrip_and_rdkit_smiles() -> None:
    """Benchmark fixture must round-trip, match manifest PubChem SMILES, and parse in RDKit."""
    manifest_path = (
        Path(__file__).resolve().parents[2] / "data" / "manifests" / "v01_sources.yaml"
    )
    manifest_raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    pubchem_smiles = {
        entry["source_id"]: entry["smiles"]
        for entry in manifest_raw["sources"]
        if str(entry.get("source_id", "")).startswith("pubchem_") and "smiles" in entry
    }

    spec = fe3o4_sio2_peg_rgd_fixture()
    assert spec.data_origin is DataOrigin.REAL_PUBLIC
    assert len(spec.layers) >= 1
    assert len(spec.ligands) >= 2

    restored = NanoparticleSpec.model_validate_json(spec.model_dump_json())
    assert restored == spec

    for ligand in spec.ligands:
        assert ligand.source_id in pubchem_smiles
        assert ligand.smiles == pubchem_smiles[ligand.source_id]
        mol = Chem.MolFromSmiles(ligand.smiles)
        assert mol is not None
        assert mol.GetNumHeavyAtoms() > 0


def test_fe3o4_au_thiol_peg_fixture_roundtrip_and_rdkit_smiles() -> None:
    """Fe3O4@Au@thiol-PEG fixture must round-trip, match manifest SMILES, and validate in RDKit."""
    manifest_path = (
        Path(__file__).resolve().parents[2] / "data" / "manifests" / "v01_sources.yaml"
    )
    manifest_raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest_ids = {entry["source_id"] for entry in manifest_raw["sources"]}
    pubchem_smiles = {
        entry["source_id"]: entry["smiles"]
        for entry in manifest_raw["sources"]
        if str(entry.get("source_id", "")).startswith("pubchem_") and "smiles" in entry
    }

    spec = fe3o4_au_thiol_peg_fixture()
    assert spec.data_origin is DataOrigin.REAL_PUBLIC
    assert spec.core_material == "Fe3O4"
    assert spec.core_density_g_cm3 == pytest.approx(5.20)
    assert len(spec.layers) == 1
    assert spec.layers[0].material == "Au"
    assert spec.layers[0].density_g_cm3 == pytest.approx(19.32)
    assert spec.layers[0].source_id == "cod_9008463_gold_au"
    assert spec.layers[0].data_origin is DataOrigin.REAL_PUBLIC

    assert len(spec.ligands) == 2
    assert spec.ligands[0].anchor_type is AnchorType.THIOL
    assert spec.ligands[0].source_id == "pubchem_cid_10465720_thiol_peg4"
    assert spec.ligands[1].anchor_type is AnchorType.COVALENT_CONJUGATE
    assert spec.ligands[1].source_id == "pubchem_cid_10196873_cyclic_rgdfk"

    assert set(spec.source_ids).issubset(manifest_ids)
    assert "cod_9007644_magnetite_fe3o4" in spec.source_ids
    assert "cod_9008463_gold_au" in spec.source_ids

    restored = NanoparticleSpec.model_validate_json(spec.model_dump_json())
    assert restored == spec

    for ligand in spec.ligands:
        assert ligand.source_id in pubchem_smiles
        assert ligand.smiles == pubchem_smiles[ligand.source_id]
        mol = Chem.MolFromSmiles(ligand.smiles)
        assert mol is not None
        assert mol.GetNumHeavyAtoms() > 0
        assert ligand.mw_da == pytest.approx(Descriptors.MolWt(mol), abs=0.05)
