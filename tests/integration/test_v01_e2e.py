# new-file: v0.1 end-to-end integration test has no existing tests
"""End-to-end v0.1 integration tests covering CLI doctor, 4-stage spine, and Tutorial 01."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import marimo
import numpy as np
import pytest

from nanotox_workbench.characterization import (
    MAGNETITE_FE3O4_311_D_ANGSTROM,
    bragg_two_theta_deg,
    check_bioassay_interference,
    check_dls_vs_tem_delta,
    check_xrd_wavelength_consistency,
)
from nanotox_workbench.cli import main as cli_main
from nanotox_workbench.corona import screen_corona_interface
from nanotox_workbench.data_loader import load_manifest
from nanotox_workbench.geometry import (
    ParticleDoseBasis,
    compute_exposed_core_fraction,
    compute_sav_polydisperse,
    compute_surface_atom_fraction,
    convert_dose_metrics,
)
from nanotox_workbench.ligands import (
    analyze_ligand_conformers,
    analyze_ligand_spec,
    compute_reactive_sasa,
    compute_steric_burial,
)
from nanotox_workbench.mva import (
    audit_replicate_leakage,
    evaluate_applicability_domain,
    fit_leakage_safe_pls,
)
from nanotox_workbench.schemas.characterization import (
    XRD_WAVELENGTH_ANGSTROM,
    AssayType,
    BioassayRecord,
    DLSAnalysisMethod,
    DLSZetaRecord,
    DoseMetric,
    RadiationSource,
    TEMRecord,
)
from nanotox_workbench.schemas.nanoparticle import (
    AnchorType,
    LigandSpec,
    fe3o4_sio2_peg_rgd_fixture,
)
from nanotox_workbench.schemas.verification import CheckStatus, DataOrigin, ProvenanceBadge
from nanotox_workbench.toxicity import SafetyVerdict, build_endpoint_scorecard

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "data" / "manifests" / "v01_sources.yaml"
TUTORIAL_PATH = REPO_ROOT / "tutorials" / "01_core_shell_sterics.py"


def test_nanotox_doctor_json_passes(capsys: pytest.CaptureFixture[str]) -> None:
    """``nanotox doctor --json`` succeeds offline via CLI main and reports all pass checks."""
    exit_code = cli_main(["doctor", "--json"])
    captured = capsys.readouterr()

    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["tool"] == "nanotox doctor"
    assert payload["status"] == "pass"

    checks_by_name = {entry["name"]: entry for entry in payload["checks"]}
    assert {"python_version", "rdkit_etkdgv3_smoke", "manifest_readable"} <= set(checks_by_name)
    assert all(entry["status"] == "pass" for entry in payload["checks"])


def test_v01_four_stage_spine_e2e(tmp_path: Path) -> None:
    """Exercise geometry -> ligand sterics -> QC/MVA -> corona/scorecard on manifest fixtures."""
    manifest = load_manifest(MANIFEST_PATH)
    manifest_by_id = {source.source_id: source for source in manifest.sources}
    spec = fe3o4_sio2_peg_rgd_fixture()

    assert spec.data_origin is DataOrigin.REAL_PUBLIC
    for source_id in spec.source_ids:
        assert source_id in manifest_by_id
        assert manifest_by_id[source_id].data_origin is DataOrigin.REAL_PUBLIC

    # Stage 1: Core-shell geometry & dose conversions
    sav = compute_sav_polydisperse(spec.core, density_g_cm3=spec.core_density_g_cm3)
    exposed = compute_exposed_core_fraction(spec, pinhole_threshold_nm=0.5)
    surface_frac = float(
        compute_surface_atom_fraction(
            2.0 * spec.core.radius_nm,
            surface_lattice_density_per_nm2=11.35,
            bulk_atom_density_per_nm3=94.68,
        )
    )
    basis = ParticleDoseBasis.from_core(spec.core, density_g_cm3=spec.core_density_g_cm3)
    dose_cm2 = convert_dose_metrics(100.0, "ug", "cm2", basis=basis)

    assert math.isfinite(sav.sa_to_volume_per_nm) and sav.sa_to_volume_per_nm > 0.0
    assert sav.ssa_m2_per_g is not None and math.isfinite(sav.ssa_m2_per_g)
    assert sav.naive_sa_to_volume_per_nm > sav.sa_to_volume_per_nm
    assert math.isfinite(exposed) and 0.0 < exposed < 1.0
    assert math.isfinite(surface_frac) and 0.0 < surface_frac < 1.0
    assert math.isfinite(dose_cm2) and dose_cm2 > 0.0

    # Stage 2: RDKit ligand sterics on manifest PEG8 + fixture ligands
    peg8_src = manifest_by_id["pubchem_cid_78798_peg8"]
    peg8_spec = LigandSpec(
        name=peg8_src.name,
        smiles=str(peg8_src.smiles),
        mw_da=370.44,
        anchor_type=AnchorType.COVALENT_CONJUGATE,
        grafting_density_per_nm2=1.2,
        source_id=peg8_src.source_id,
    )
    peg8_res = analyze_ligand_spec(peg8_spec, n_conformers=5, seed=42)
    fixture_ligand_results = tuple(
        analyze_ligand_spec(ligand, n_conformers=5, seed=42) for ligand in spec.ligands
    )
    mpeg8_res = fixture_ligand_results[1]
    rgd_res = fixture_ligand_results[2]

    burial = compute_steric_burial(
        target_reach_nm=rgd_res.conformers.end_to_end_distance_nm.mean_nm,
        brush_height_nm=mpeg8_res.flory_regime.estimated_brush_height_nm,
        brush_grafting_density_per_nm2=mpeg8_res.ligand.grafting_density_per_nm2,
        brush_flory_radius_nm=mpeg8_res.flory_regime.flory_radius_nm,
    )
    rgd_sasa = compute_reactive_sasa(
        rgd_res.ligand.smiles,
        n_conformers=3,
        seed=42,
        accessible_fraction=burial.accessible_fraction,
    )

    for res in (peg8_res, *fixture_ligand_results):
        assert math.isfinite(res.conformers.end_to_end_distance_nm.mean_nm)
        assert math.isfinite(res.flory_regime.ratio_d_over_rf)
        assert math.isfinite(res.charge_ph_74.estimated_charge)
        assert math.isfinite(res.charge_ph_50.estimated_charge)
    assert math.isfinite(burial.burial_ratio) and 0.0 <= burial.burial_ratio <= 1.0
    assert math.isfinite(rgd_sasa.accessible_reactive_sasa_nm2)

    # Stage 3: Characterization QC & leakage-safe MVA on compact manifest-derived matrix
    co_two_theta = bragg_two_theta_deg(
        MAGNETITE_FE3O4_311_D_ANGSTROM,
        XRD_WAVELENGTH_ANGSTROM[RadiationSource.CO_KALPHA],
    )
    xrd_pass = check_xrd_wavelength_consistency(co_two_theta, RadiationSource.CO_KALPHA)
    xrd_fail = check_xrd_wavelength_consistency(co_two_theta, RadiationSource.CU_KALPHA)
    assert xrd_pass.status is CheckStatus.PASS
    assert xrd_fail.status is CheckStatus.FAIL

    dls_rec = DLSZetaRecord(
        solvent="PBS",
        viscosity_mPa_s=0.89,
        refractive_index=1.333,
        temperature_C=25.0,
        pH=7.4,
        ionic_strength_mM=150.0,
        scattering_angle_deg=173.0,
        analysis_method=DLSAnalysisMethod.CUMULANT,
        Dh_nm=26.5,
        PDI=0.18,
        zeta_mV=-18.0,
        data_origin=DataOrigin.REAL_PUBLIC,
    )
    tem_rec = TEMRecord(
        accelerating_voltage_kV=200.0,
        pixel_calibration_nm_per_px=0.25,
        stained=False,
        n_particles_counted=150,
        d_TEM_nm=12.0,
        shell_thickness_nm=4.0,
        data_origin=DataOrigin.REAL_PUBLIC,
    )
    bio_rec = BioassayRecord(
        cell_line="A549",
        serum_percent=10.0,
        assay_type=AssayType.MTT,
        dose_metric=DoseMetric.SURFACE_AREA,
        exposure_time_h=24.0,
        replicate_group_id="fe3o4_sio2_peg_rgd_batch_1",
        data_origin=DataOrigin.REAL_PUBLIC,
    )
    assert check_dls_vs_tem_delta(dls_rec, tem_rec).status is CheckStatus.PASS
    assert check_bioassay_interference(bio_rec, has_absorbance_control=True).status is (
        CheckStatus.PASS
    )

    ligand_sources = [s for s in manifest.sources if getattr(s, "smiles", None)]
    x_rows: list[list[float]] = []
    y_vals: list[float] = []
    groups: list[str] = []
    sample_ids: list[str] = []
    for src in ligand_sources:
        for rep_idx, seed in enumerate((42, 43), start=1):
            conf = analyze_ligand_conformers(str(src.smiles), n_conformers=3, seed=seed)
            desc = conf.descriptors
            x_rows.append(
                [desc.molecular_weight_da, desc.logp, desc.tpsa_a2, float(desc.rotatable_bonds)]
            )
            y_vals.append(conf.end_to_end_distance_nm.mean_nm)
            groups.append(src.source_id)
            sample_ids.append(f"{src.source_id}_rep{rep_idx}")

    x_mat = np.asarray(x_rows, dtype=float)
    y_vec = np.asarray(y_vals, dtype=float)

    leaky_check = audit_replicate_leakage(
        sample_ids,
        groups,
        train_indices=list(range(0, len(sample_ids), 2)),
        test_indices=list(range(1, len(sample_ids), 2)),
    )
    assert leaky_check.status is CheckStatus.FAIL

    pls = fit_leakage_safe_pls(
        x_mat,
        y_vec,
        groups,
        n_components=2,
        n_splits=3,
        n_permutations=10,
        seed=42,
        feature_names=("mw_da", "logp", "tpsa_a2", "rotatable_bonds"),
        sample_ids=sample_ids,
    )
    ad = evaluate_applicability_domain(x_mat, x_mat[4:5], n_components=2, alpha=0.05)

    assert pls.leakage_check.status is CheckStatus.PASS
    assert math.isfinite(pls.q2)
    assert math.isfinite(pls.cv_rmse)
    assert math.isfinite(pls.permutation_p_value)
    assert all(math.isfinite(score) for score in pls.vip_scores.values())
    assert math.isfinite(ad.t2_limit) and math.isfinite(ad.q_limit)
    assert all(math.isfinite(val) for val in ad.query_t2)
    assert all(math.isfinite(val) for val in ad.query_q)
    assert ad.n_ood == 0

    # Stage 4: Offline corona screening & provenance-badged endpoint scorecard
    corona = screen_corona_interface(
        "hsa",
        tmp_path / "empty_afdb_cache",
        zeta_potential_mv=dls_rec.zeta_mV,
        ionic_strength_mol_l=dls_rec.ionic_strength_mM / 1000.0,
    )
    assert corona.structure_cache.available is False
    assert math.isfinite(corona.electrostatics.physiological_ph_74.debye_length_nm)
    assert math.isfinite(corona.electrostatics.physiological_ph_74.interaction_score)
    assert math.isfinite(corona.electrostatics.lysosomal_ph_50.interaction_score)

    corona_payload = {
        "debye_length_nm": corona.electrostatics.physiological_ph_74.debye_length_nm,
        "electrostatic_attraction_score": (
            corona.electrostatics.physiological_ph_74.interaction_score
        ),
        "checks": list(corona.verification_checks),
        "provenance_badge": corona.provenance_badge,
    }
    scorecard = build_endpoint_scorecard(
        sample_id=spec.name,
        nanoparticle=spec,
        sav_result=sav,
        exposed_core_fraction=exposed,
        ligand_analyses=fixture_ligand_results,
        steric_burial=burial,
        dls_record=dls_rec,
        tem_record=tem_rec,
        xrd_observed_two_theta_deg=co_two_theta,
        xrd_declared_source=RadiationSource.CO_KALPHA,
        bioassay_record=bio_rec,
        has_absorbance_control=True,
        mva_result=pls,
        applicability_domain=ad,
        corona_result=corona_payload,
    )

    assert scorecard.sample_id == spec.name
    assert scorecard.unqualified_verdict_allowed is True
    assert scorecard.verdict in {
        SafetyVerdict.LOW_CONCERN,
        SafetyVerdict.MODERATE_CONCERN,
        SafetyVerdict.HIGH_CONCERN,
    }
    assert scorecard.modality_provenance["hyperthermia"] is ProvenanceBadge.NOT_MODELED
    assert "hyperthermia" in scorecard.missing_modalities
    for metric in scorecard.metrics:
        if isinstance(metric.value, float):
            assert math.isfinite(metric.value)
    assert any(chk.check_name == "scorecard_verdict_guardrail" for chk in scorecard.checks)


def test_tutorial_01_import_run_and_export(tmp_path: Path) -> None:
    """Tutorial 01 imports cleanly without exporting, executes, and exports HTML + ipynb."""
    spec = importlib.util.spec_from_file_location("tutorial_01_core_shell_sterics", TUTORIAL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert isinstance(module.app, marimo.App)
    assert callable(module.export_notebook)
    assert list(tmp_path.iterdir()) == []

    exported = module.export_notebook(tmp_path)
    html_path = exported["html"]
    ipynb_path = exported["ipynb"]

    assert html_path.is_file() and html_path.suffix == ".html"
    assert ipynb_path.is_file() and ipynb_path.suffix == ".ipynb"

    html_text = html_path.read_text(encoding="utf-8")
    assert "<html" in html_text.lower()

    nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
    joined_sources = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "DATA_LICENCES.md" in joined_sources
    assert "CC-BY-4.0" in joined_sources
    assert "COD:9007644" in joined_sources

    _outputs, defs = module.app.run()
    assert math.isfinite(defs["sav_result"].sa_to_volume_per_nm)
    assert math.isfinite(defs["exposed_core_fraction"])
    assert math.isfinite(defs["burial_result"].burial_ratio)
    assert math.isfinite(defs["pls_result"].q2)
    assert defs["scorecard"].sample_id == "Fe3O4@SiO2@PEG-RGD"
