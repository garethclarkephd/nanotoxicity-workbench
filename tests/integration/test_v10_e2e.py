# new-file: v1.0 end-to-end integration tests for dual fixtures, 10 MCP tools, and tutorials 02-03
"""End-to-end v1.0 integration tests for dual core-shell fixtures, 10 MCP tools, and tutorials."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
from pathlib import Path

import marimo
import numpy as np
import pytest

from nanotox_workbench.characterization import (
    MAGNETITE_FE3O4_311_D_ANGSTROM,
    ShellMaterial,
    analyze_vsm_hysteresis,
    bragg_two_theta_deg,
    check_bioassay_interference,
    check_dls_vs_tem_delta,
    check_ftir_ligand_binding,
    check_vsm_core_mass_dilution,
    check_xps_c1s_calibration,
    check_xps_fe_oxidation_ratio,
    check_xps_shell_attenuation,
    check_xrd_wavelength_consistency,
    core_mass_fraction,
)
from nanotox_workbench.corona.interface import V10_CORONA_PROTEINS, screen_corona_interface
from nanotox_workbench.data_loader import load_manifest
from nanotox_workbench.geometry import (
    ParticleDoseBasis,
    compute_exposed_core_fraction,
    compute_sav_polydisperse,
    convert_dose_metrics,
)
from nanotox_workbench.ligands import (
    analyze_ligand_conformers,
    analyze_ligand_spec,
    compute_reactive_sasa,
    compute_steric_burial,
)
from nanotox_workbench.mcp_server import TOOL_NAMES, build_server
from nanotox_workbench.mva import (
    audit_replicate_leakage,
    evaluate_applicability_domain,
    fit_gbdt_with_shap,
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
from nanotox_workbench.schemas.magnetometry import MassNormalizationBasis, VSMRecord
from nanotox_workbench.schemas.nanoparticle import (
    NanoparticleSpec,
    fe3o4_au_thiol_peg_fixture,
    fe3o4_sio2_peg_rgd_fixture,
)
from nanotox_workbench.schemas.surface_spectroscopy import FTIRMode, FTIRRecord, XPSRecord
from nanotox_workbench.schemas.verification import CheckStatus, DataOrigin, ProvenanceBadge
from nanotox_workbench.toxicity import (
    SafetyVerdict,
    build_endpoint_scorecard,
    build_oecd_aop_graph,
    render_aop_markdown,
    render_aop_mermaid,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "data" / "manifests" / "v01_sources.yaml"
TUTORIAL_02_PATH = REPO_ROOT / "tutorials" / "02_multimodal_txrd_mva.py"
TUTORIAL_03_PATH = REPO_ROOT / "tutorials" / "03_corona_aop_report.py"

EXPECTED_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "analyze_np_geometry",
        "analyze_ligand_sterics",
        "qc_characterization_bundle",
        "run_leakage_safe_mva",
        "screen_corona_interface",
        "generate_toxicity_scorecard",
        "qc_xps_ftir",
        "qc_vsm_magnetometry",
        "plan_remote_gpu_worker",
        "generate_oecd_aop_report",
    }
)


def _call_mcp_tool(tool_name: str, arguments: dict) -> dict:
    """Invoke a registered MCP tool synchronously and verify JSON serializability."""
    result = asyncio.run(build_server().call_tool(tool_name, arguments))
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        data = structured
    elif isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        data = result[1]
    elif isinstance(result, list) and result and hasattr(result[0], "text"):
        data = json.loads(result[0].text)
    else:
        raise AssertionError(f"unexpected call_tool return shape: {result!r}")
    assert isinstance(data, dict)
    json.dumps(data)
    return data


@pytest.mark.parametrize(
    ("fixture_fn", "shell_material"),
    [
        (fe3o4_sio2_peg_rgd_fixture, ShellMaterial.SIO2),
        (fe3o4_au_thiol_peg_fixture, ShellMaterial.AU),
    ],
)
def test_dual_fixtures_v10_pipeline_e2e(
    fixture_fn,
    shell_material: ShellMaterial,
    tmp_path: Path,
) -> None:
    """Run the full v1.0 pipeline on both Fe3O4@SiO2 and Fe3O4@Au benchmark fixtures."""
    manifest = load_manifest(MANIFEST_PATH)
    manifest_by_id = {src.source_id: src for src in manifest.sources}
    spec: NanoparticleSpec = fixture_fn()

    assert spec.data_origin is DataOrigin.REAL_PUBLIC
    assert spec.layers[0].material == shell_material.value
    for source_id in spec.source_ids:
        assert source_id in manifest_by_id
        assert manifest_by_id[source_id].data_origin is DataOrigin.REAL_PUBLIC

    # 1. Geometry & dose conversion
    sav = compute_sav_polydisperse(spec.core, density_g_cm3=spec.core_density_g_cm3)
    exposed = compute_exposed_core_fraction(spec, pinhole_threshold_nm=0.5)
    basis = ParticleDoseBasis.from_core(spec.core, density_g_cm3=spec.core_density_g_cm3)
    dose_cm2 = convert_dose_metrics(100.0, "ug", "cm2", basis=basis)

    assert math.isfinite(sav.sa_to_volume_per_nm) and sav.sa_to_volume_per_nm > 0.0
    assert math.isfinite(exposed) and 0.0 < exposed < 1.0
    assert math.isfinite(dose_cm2) and dose_cm2 > 0.0

    # 2. Ligand sterics & burial
    ligand_results = tuple(
        analyze_ligand_spec(lig, n_conformers=4, seed=42) for lig in spec.ligands
    )
    brush = max(ligand_results, key=lambda res: res.flory_regime.estimated_brush_height_nm)
    target = min(
        [res for res in ligand_results if res is not brush],
        key=lambda res: res.ligand.grafting_density_per_nm2,
    )
    burial = compute_steric_burial(
        target_reach_nm=target.conformers.end_to_end_distance_nm.mean_nm,
        brush_height_nm=brush.flory_regime.estimated_brush_height_nm,
        brush_grafting_density_per_nm2=brush.ligand.grafting_density_per_nm2,
        brush_flory_radius_nm=brush.flory_regime.flory_radius_nm,
    )
    rsasa = compute_reactive_sasa(
        target.ligand.smiles,
        n_conformers=3,
        seed=42,
        accessible_fraction=burial.accessible_fraction,
    )
    assert math.isfinite(burial.burial_ratio) and 0.0 <= burial.burial_ratio <= 1.0
    assert math.isfinite(rsasa.accessible_reactive_sasa_nm2)

    # 3. Multimodal QC: Co K-alpha TXRD, DLS/TEM, XPS/FTIR, VSM, bioassay
    core_d_nm = 2.0 * spec.core.radius_nm
    shell_t_nm = spec.layers[0].thickness_nm
    co_2theta = bragg_two_theta_deg(
        MAGNETITE_FE3O4_311_D_ANGSTROM,
        XRD_WAVELENGTH_ANGSTROM[RadiationSource.CO_KALPHA],
    )
    assert check_xrd_wavelength_consistency(co_2theta, RadiationSource.CO_KALPHA).status is (
        CheckStatus.PASS
    )
    assert check_xrd_wavelength_consistency(co_2theta, RadiationSource.CU_KALPHA).status is (
        CheckStatus.FAIL
    )

    dls_rec = DLSZetaRecord(
        solvent="PBS",
        viscosity_mPa_s=0.89,
        refractive_index=1.333,
        temperature_C=25.0,
        pH=7.4,
        ionic_strength_mM=150.0,
        scattering_angle_deg=173.0,
        analysis_method=DLSAnalysisMethod.CUMULANT,
        Dh_nm=core_d_nm + 2.0 * shell_t_nm + 6.0,
        PDI=0.17,
        zeta_mV=-18.5,
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )
    tem_rec = TEMRecord(
        accelerating_voltage_kV=200.0,
        pixel_calibration_nm_per_px=0.25,
        stained=False,
        n_particles_counted=150,
        d_TEM_nm=core_d_nm,
        shell_thickness_nm=shell_t_nm,
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )
    bio_rec = BioassayRecord(
        cell_line="A549",
        serum_percent=10.0,
        assay_type=AssayType.MTT,
        dose_metric=DoseMetric.SURFACE_AREA,
        exposure_time_h=24.0,
        replicate_group_id=f"{spec.name}_batch_1",
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )
    assert check_dls_vs_tem_delta(dls_rec, tem_rec).status is CheckStatus.PASS
    assert check_bioassay_interference(bio_rec, has_absorbance_control=True).status is (
        CheckStatus.PASS
    )

    xps_rec = XPSRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        pass_energy_eV=20.0,
        sampling_depth_nm=6.0,
        imfp_nm=2.0,
        c1s_observed_eV=284.85,
        core_peak_area=100.0 * math.exp(-shell_t_nm / 2.0),
        core_reference_peak_area=100.0,
        fe2_peak_area=50.0,
        fe3_peak_area=100.0,
    )
    ftir_rec = FTIRRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        mode=FTIRMode.ATR,
        wavenumber_min_cm1=400.0,
        wavenumber_max_cm1=4000.0,
        resolution_cm1=4.0,
        n_scans=64,
        atr_crystal="diamond",
        ligand_name=target.ligand.name,
        band_assignment="carbonyl / amide stretch",
        free_ligand_band_cm1=1665.0,
        bound_ligand_band_cm1=1640.0,
        free_ligand_reference_mode=FTIRMode.ATR,
    )
    assert check_xps_shell_attenuation(xps_rec, shell_t_nm).status is CheckStatus.PASS
    assert check_xps_fe_oxidation_ratio(xps_rec).status is CheckStatus.PASS
    assert check_xps_c1s_calibration(xps_rec).status is CheckStatus.PASS
    assert check_ftir_ligand_binding(ftir_rec).status is CheckStatus.PASS

    w_core = core_mass_fraction(core_d_nm, shell_t_nm, shell_material)
    vsm_rec = VSMRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        temperature_K=300.0,
        max_field_T=2.0,
        mass_normalization_basis=MassNormalizationBasis.TOTAL_NP_MASS,
        Ms_emu_per_g=round(0.92 * w_core * 92.0, 2),
        Mr_emu_per_g=round(0.015 * w_core * 92.0, 2),
        Hc_Oe=6.0,
    )
    hyst = analyze_vsm_hysteresis(vsm_rec)
    assert hyst.superparamagnetic is True
    assert hyst.check.status is CheckStatus.PASS
    assert (
        check_vsm_core_mass_dilution(
            vsm_rec,
            core_diameter_nm=core_d_nm,
            shell_thickness_nm=shell_t_nm,
            shell_material=shell_material,
        ).status
        is CheckStatus.PASS
    )

    # 4. Leakage-safe MVA (PLS + GBDT/SHAP + AD)
    ligand_sources = [s for s in manifest.sources if getattr(s, "smiles", None)]
    x_rows: list[list[float]] = []
    y_vals: list[float] = []
    groups: list[str] = []
    sample_ids: list[str] = []
    for src in ligand_sources:
        for rep, seed in enumerate((42, 43), start=1):
            conf = analyze_ligand_conformers(str(src.smiles), n_conformers=3, seed=seed)
            desc = conf.descriptors
            x_rows.append(
                [desc.molecular_weight_da, desc.logp, desc.tpsa_a2, float(desc.rotatable_bonds)]
            )
            y_vals.append(conf.end_to_end_distance_nm.mean_nm)
            groups.append(src.source_id)
            sample_ids.append(f"{src.source_id}_rep{rep}")

    x_mat = np.asarray(x_rows, dtype=float)
    y_vec = np.asarray(y_vals, dtype=float)
    assert (
        audit_replicate_leakage(
            sample_ids,
            groups,
            train_indices=list(range(0, len(sample_ids), 2)),
            test_indices=list(range(1, len(sample_ids), 2)),
        ).status
        is CheckStatus.FAIL
    )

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
    gbdt = fit_gbdt_with_shap(
        x_mat,
        y_vec,
        groups,
        n_splits=3,
        n_estimators=20,
        max_depth=2,
        seed=42,
        feature_names=("mw_da", "logp", "tpsa_a2", "rotatable_bonds"),
        sample_ids=sample_ids,
    )
    ad = evaluate_applicability_domain(x_mat, x_mat[2:3], n_components=2, alpha=0.05)

    assert pls.leakage_check.status is CheckStatus.PASS
    assert gbdt.leakage_check.status is CheckStatus.PASS
    assert len(gbdt.shap_mean_abs) == 4
    assert ad.n_ood == 0

    # 5. Offline 6-protein corona screening + scorecard + OECD AOP graph
    corona_panel = {
        key: screen_corona_interface(
            key,
            tmp_path / "empty_cache",
            zeta_potential_mv=dls_rec.zeta_mV,
            ionic_strength_mol_l=dls_rec.ionic_strength_mM / 1000.0,
        )
        for key in V10_CORONA_PROTEINS
    }
    assert set(corona_panel) == {"hsa", "transferrin", "c3", "apoa1", "igg_fc", "fibrinogen"}
    for res in corona_panel.values():
        assert res.structure_cache.available is False
        assert math.isfinite(res.electrostatics.physiological_ph_74.debye_length_nm)
        assert math.isfinite(res.electrostatics.lysosomal_ph_50.interaction_score)

    corona_payload = {
        "debye_length_nm": corona_panel["hsa"].electrostatics.physiological_ph_74.debye_length_nm,
        "electrostatic_attraction_score": max(
            res.electrostatics.lysosomal_ph_50.interaction_score for res in corona_panel.values()
        ),
        "checks": [chk for res in corona_panel.values() for chk in res.verification_checks],
        "provenance_badge": ProvenanceBadge.MECHANISTIC_MODEL,
    }
    scorecard = build_endpoint_scorecard(
        sample_id=spec.name,
        nanoparticle=spec,
        sav_result=sav,
        exposed_core_fraction=exposed,
        ligand_analyses=ligand_results,
        steric_burial=burial,
        dls_record=dls_rec,
        tem_record=tem_rec,
        xrd_observed_two_theta_deg=co_2theta,
        xrd_declared_source=RadiationSource.CO_KALPHA,
        bioassay_record=bio_rec,
        has_absorbance_control=True,
        mva_result=pls,
        applicability_domain=ad,
        corona_result=corona_payload,
    )
    assert scorecard.unqualified_verdict_allowed is True
    assert scorecard.verdict in {
        SafetyVerdict.LOW_CONCERN,
        SafetyVerdict.MODERATE_CONCERN,
        SafetyVerdict.HIGH_CONCERN,
    }
    assert scorecard.modality_provenance["hyperthermia"] is ProvenanceBadge.NOT_MODELED
    assert "hyperthermia" in scorecard.missing_modalities

    aop_graph = build_oecd_aop_graph(scorecard=scorecard, applicability_domain=ad)
    assert aop_graph.refused is False
    hyper_nodes = {n.node_id: n for n in aop_graph.nodes if n.pathway == "hyperthermia_safety"}
    assert {"hyperthermia_sar", "hyperthermia_cem43", "thermal_tissue_injury_ao"} == set(
        hyper_nodes
    )
    for node in hyper_nodes.values():
        assert node.provenance is ProvenanceBadge.NOT_MODELED
        assert node.value is None

    md_text = render_aop_markdown(aop_graph)
    mermaid_text = render_aop_mermaid(aop_graph)
    assert "not_modeled" in md_text
    assert "flowchart LR" in mermaid_text
    assert "hyperthermia_sar" in mermaid_text


def test_all_ten_mcp_tools_registered_and_callable_on_fixtures(tmp_path: Path) -> None:
    """All 10 MCP tools are registered and return valid JSON payloads on dual fixtures."""
    server = build_server()
    tools = asyncio.run(server.list_tools())
    registered_names = {tool.name for tool in tools}
    assert len(tools) == 10
    assert registered_names == EXPECTED_MCP_TOOLS
    assert set(TOOL_NAMES) == EXPECTED_MCP_TOOLS

    sio2_spec = fe3o4_sio2_peg_rgd_fixture()
    au_spec = fe3o4_au_thiol_peg_fixture()

    # 1. analyze_np_geometry (Au shell fixture)
    geom_data = _call_mcp_tool(
        "analyze_np_geometry",
        {
            "core_radii_nm": [5.2, 5.8, 6.0, 6.3, 6.7],
            "density_g_cm3": au_spec.core_density_g_cm3,
            "layers": [au_spec.layers[0].model_dump(mode="json")],
            "pinhole_threshold_nm": 0.5,
            "core_radius_nm": au_spec.core.radius_nm,
        },
    )
    assert "error" not in geom_data
    assert math.isfinite(geom_data["sav"]["sa_to_volume_per_nm"])
    assert 0.0 < geom_data["exposed_core_fraction"] < 1.0

    # 2. analyze_ligand_sterics (HS-PEG4-OH from Au fixture)
    ligand_data = _call_mcp_tool(
        "analyze_ligand_sterics",
        {
            "ligand": au_spec.ligands[0].model_dump(mode="json"),
            "n_conformers": 4,
            "seed": 42,
        },
    )
    assert "error" not in ligand_data
    assert math.isfinite(ligand_data["flory_regime"]["ratio_d_over_rf"])

    # 3. qc_characterization_bundle (Co K-alpha + DLS/TEM + Bioassay)
    co_2theta = bragg_two_theta_deg(
        MAGNETITE_FE3O4_311_D_ANGSTROM,
        XRD_WAVELENGTH_ANGSTROM[RadiationSource.CO_KALPHA],
    )
    qc_data = _call_mcp_tool(
        "qc_characterization_bundle",
        {
            "xrd_observed_two_theta_deg": co_2theta,
            "xrd_declared_source": "co_kalpha",
            "dls_record": {
                "solvent": "PBS",
                "viscosity_mPa_s": 0.89,
                "refractive_index": 1.333,
                "temperature_C": 25.0,
                "pH": 7.4,
                "ionic_strength_mM": 150.0,
                "scattering_angle_deg": 173.0,
                "analysis_method": "cumulant",
                "Dh_nm": 26.0,
                "PDI": 0.18,
                "zeta_mV": -18.0,
                "data_origin": "unit_test_synthetic",
            },
            "tem_record": {
                "accelerating_voltage_kV": 200.0,
                "pixel_calibration_nm_per_px": 0.25,
                "stained": False,
                "n_particles_counted": 150,
                "d_TEM_nm": 12.0,
                "shell_thickness_nm": 4.0,
                "data_origin": "unit_test_synthetic",
            },
            "bioassay_record": {
                "cell_line": "A549",
                "serum_percent": 10.0,
                "assay_type": "MTT",
                "dose_metric": "surface_area",
                "exposure_time_h": 24.0,
                "replicate_group_id": "sio2_batch_1",
                "data_origin": "unit_test_synthetic",
            },
            "has_absorbance_control": True,
        },
    )
    assert "error" not in qc_data
    assert qc_data["skipped"] == []
    assert all(chk["status"] == "pass" for chk in qc_data["checks"])

    # 4. run_leakage_safe_mva (batch-grouped synthetic offline matrix)
    x_mva = [
        [2.53, 20.0 + 1.5 * b + 0.1 * r, -24.0 + 1.2 * b, 2.0 + 0.4 * b]
        for b in range(6)
        for r in range(2)
    ]
    y_mva = [3.5 - 0.35 * b + 0.05 * r for b in range(6) for r in range(2)]
    groups_mva = [f"batch_{b}" for b in range(6) for _ in range(2)]
    mva_data = _call_mcp_tool(
        "run_leakage_safe_mva",
        {
            "X": x_mva,
            "y": y_mva,
            "groups": groups_mva,
            "n_components": 2,
            "n_splits": 3,
            "n_permutations": 10,
            "seed": 42,
            "feature_names": ["d311", "dh_nm", "zeta_mv", "shell_nm"],
        },
    )
    assert "error" not in mva_data
    assert math.isfinite(mva_data["model"]["q2"])
    assert all(audit["status"] == "pass" for audit in mva_data["fold_leakage_audits"])

    # 5. screen_corona_interface (offline read-only lookup for v1.0 protein ApoA1)
    corona_data = _call_mcp_tool(
        "screen_corona_interface",
        {
            "payload": {
                "identifier": "apoa1",
                "cache_dir": str(tmp_path / "empty_afdb_cache"),
                "zeta_potential_mv": -18.0,
                "ionic_strength_mol_l": 0.15,
            }
        },
    )
    assert "error" not in corona_data
    assert corona_data["structure_cache"]["available"] is False
    assert corona_data["structure_cache"]["pdb_id"] == "3R2P"
    assert math.isfinite(corona_data["electrostatics"]["physiological_ph_74"]["debye_length_nm"])

    # 6. generate_toxicity_scorecard (SiO2 fixture inputs + corona summary)
    scorecard_payload = {
        "sample_id": sio2_spec.name,
        "exposed_core_fraction": geom_data["exposed_core_fraction"],
        "xrd_observed_two_theta_deg": co_2theta,
        "xrd_declared_source": "co_kalpha",
        "corona_result": {
            "debye_length_nm": corona_data["electrostatics"]["physiological_ph_74"][
                "debye_length_nm"
            ],
            "electrostatic_attraction_score": corona_data["electrostatics"]["lysosomal_ph_50"][
                "interaction_score"
            ],
            "provenance_badge": "mechanistic_model",
        },
    }
    scorecard_data = _call_mcp_tool(
        "generate_toxicity_scorecard",
        {"payload": scorecard_payload},
    )
    assert "error" not in scorecard_data
    assert scorecard_data["sample_id"] == sio2_spec.name
    assert scorecard_data["modality_provenance"]["hyperthermia"] == "not_modeled"

    # 7. qc_xps_ftir (Au shell thickness = 3.0 nm)
    xps_ftir_data = _call_mcp_tool(
        "qc_xps_ftir",
        {
            "xps_record": {
                "data_origin": "unit_test_synthetic",
                "pass_energy_eV": 20.0,
                "sampling_depth_nm": 6.0,
                "imfp_nm": 2.0,
                "c1s_observed_eV": 284.8,
                "core_peak_area": 100.0 * math.exp(-3.0 / 2.0),
                "core_reference_peak_area": 100.0,
                "fe2_peak_area": 50.0,
                "fe3_peak_area": 100.0,
            },
            "reference_shell_thickness_nm": au_spec.layers[0].thickness_nm,
            "ftir_record": {
                "data_origin": "unit_test_synthetic",
                "mode": "ATR",
                "wavenumber_min_cm1": 400.0,
                "wavenumber_max_cm1": 4000.0,
                "resolution_cm1": 4.0,
                "n_scans": 64,
                "atr_crystal": "diamond",
                "ligand_name": "HS-PEG4-OH",
                "band_assignment": "C-O-C stretch",
                "free_ligand_band_cm1": 1110.0,
                "bound_ligand_band_cm1": 1085.0,
                "free_ligand_reference_mode": "ATR",
            },
        },
    )
    assert "error" not in xps_ftir_data
    assert xps_ftir_data["skipped"] == []
    assert all(chk["status"] == "pass" for chk in xps_ftir_data["checks"])

    # 8. qc_vsm_magnetometry (Au shell dilution vs Fe3O4 core)
    w_core_au = core_mass_fraction(
        2.0 * au_spec.core.radius_nm,
        au_spec.layers[0].thickness_nm,
        ShellMaterial.AU,
    )
    vsm_data = _call_mcp_tool(
        "qc_vsm_magnetometry",
        {
            "vsm_record": {
                "data_origin": "unit_test_synthetic",
                "temperature_K": 300.0,
                "max_field_T": 2.0,
                "mass_normalization_basis": "total_np_mass",
                "Ms_emu_per_g": round(0.92 * w_core_au * 92.0, 2),
                "Mr_emu_per_g": round(0.015 * w_core_au * 92.0, 2),
                "Hc_Oe": 5.0,
            },
            "core_diameter_nm": 2.0 * au_spec.core.radius_nm,
            "shell_thickness_nm": au_spec.layers[0].thickness_nm,
            "shell_material": "Au",
        },
    )
    assert "error" not in vsm_data
    assert vsm_data["superparamagnetic"] is True
    assert all(chk["status"] == "pass" for chk in vsm_data["checks"])

    # 9. plan_remote_gpu_worker (strict dry-run; no network)
    worker_data = _call_mcp_tool(
        "plan_remote_gpu_worker",
        {
            "backend": "slurm",
            "config": {"partition": "gpu", "account": "nanotox", "gres": "gpu:1"},
            "folding_tool": "boltz",
            "input_sha256": {"corona_panel.fasta": "b" * 64},
            "available_vram_gb": 80.0,
        },
    )
    assert "error" not in worker_data
    assert worker_data["dry_run"] is True
    assert worker_data["provenance_badge"] == "unavailable"

    # 10. generate_oecd_aop_report (built from scorecard payload)
    aop_data = _call_mcp_tool(
        "generate_oecd_aop_report",
        {"payload": scorecard_payload, "sample_id": sio2_spec.name},
    )
    assert "error" not in aop_data
    assert aop_data["refused"] is False
    assert aop_data["node_provenance"]["hyperthermia_sar"] == "not_modeled"
    assert aop_data["node_provenance"]["hyperthermia_cem43"] == "not_modeled"
    assert "flowchart LR" in aop_data["mermaid"]
    assert "not_modeled" in aop_data["markdown"]


def test_tutorial_02_import_run_and_export(tmp_path: Path) -> None:
    """Tutorial 02 imports cleanly, exports HTML + ipynb, and executes headlessly."""
    spec = importlib.util.spec_from_file_location(
        "tutorial_02_multimodal_txrd_mva", TUTORIAL_02_PATH
    )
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
    assert "synthetic" in joined_sources.lower()

    _outputs, defs = module.app.run()
    assert defs["txrd_co_check"].status is CheckStatus.PASS
    assert defs["txrd_cu_mismatch_check"].status is CheckStatus.FAIL
    assert defs["pls_result"].leakage_check.status is CheckStatus.PASS
    assert math.isfinite(defs["pls_result"].q2)
    assert math.isfinite(defs["shap_result"].cv_r2)
    assert len(defs["shap_result"].shap_mean_abs) == 8
    assert defs["ad_in_domain"].n_ood == 0
    assert defs["ad_ood_warning"].n_ood >= 1
    assert defs["ad_ood_warning"].provenance is ProvenanceBadge.OUT_OF_DOMAIN
    check_names = {chk.check_name for chk in defs["verification_checks"]}
    assert {
        "xrd_wavelength_consistency",
        "dls_vs_tem_delta",
        "xps_shell_attenuation",
        "vsm_core_mass_dilution",
        "mva_group_split_audit",
        "applicability_domain_hotelling_t2",
    } <= check_names


def test_tutorial_03_import_run_and_export(tmp_path: Path) -> None:
    """Tutorial 03 imports cleanly, exports HTML + ipynb, and executes headlessly."""
    spec = importlib.util.spec_from_file_location("tutorial_03_corona_aop_report", TUTORIAL_03_PATH)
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
    assert "not_modeled" in joined_sources
    assert "3GHG" in joined_sources

    _outputs, defs = module.app.run()
    assert set(defs["corona_results"]) == {
        "hsa",
        "transferrin",
        "c3",
        "apoa1",
        "igg_fc",
        "fibrinogen",
    }
    scorecard = defs["scorecard"]
    assert scorecard.modality_provenance["hyperthermia"] is ProvenanceBadge.NOT_MODELED
    assert "hyperthermia" in scorecard.missing_modalities
    assert defs["aop_graph"].refused is False
    assert defs["aop_graph_ood"].refused is True
    hyper_nodes = [n for n in defs["aop_graph"].nodes if n.pathway == "hyperthermia_safety"]
    assert len(hyper_nodes) == 3
    assert all(n.provenance is ProvenanceBadge.NOT_MODELED and n.value is None for n in hyper_nodes)
    assert "not_modeled" in defs["aop_markdown"]
    assert "flowchart LR" in defs["aop_mermaid"]


def test_ood_query_refuses_scorecard_and_aop_graph_e2e() -> None:
    """Out-of-domain AD query refuses both the scorecard verdict and the AOP graph end to end."""
    rng = np.random.default_rng(7)
    x_train = rng.normal(loc=0.0, scale=1.0, size=(20, 4))
    x_ood = np.array([[25.0, -25.0, 20.0, -30.0]])
    ad_ood = evaluate_applicability_domain(x_train, x_ood, n_components=2, alpha=0.05)

    assert ad_ood.check.status is CheckStatus.FAIL
    assert ad_ood.provenance is ProvenanceBadge.OUT_OF_DOMAIN
    assert ad_ood.n_ood == 1

    spec = fe3o4_sio2_peg_rgd_fixture()
    scorecard = build_endpoint_scorecard(
        sample_id=spec.name,
        nanoparticle=spec,
        applicability_domain=ad_ood,
        cytotoxicity_prediction=180.0,
    )
    assert scorecard.verdict is SafetyVerdict.REFUSED
    assert scorecard.unqualified_verdict_allowed is False
    assert scorecard.modality_provenance["mva_ad"] is ProvenanceBadge.OUT_OF_DOMAIN
    assert scorecard.refusal_reasons

    aop_graph = build_oecd_aop_graph(scorecard=scorecard, applicability_domain=ad_ood)
    assert aop_graph.out_of_domain is True
    assert aop_graph.refused is True
    assert "OUT_OF_DOMAIN REFUSAL" in render_aop_mermaid(aop_graph)
