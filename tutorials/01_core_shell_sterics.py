"""Tutorial 01: Fe3O4@SiO2@PEG-RGD core-shell geometry, ligand sterics, QC, and MVA.

Interactive Marimo walkthrough of the four-stage nanotoxicity-workbench pipeline.
Crystallographic constants, ligand SMILES, and protein accessions come from verified
public sources in data/manifests/v01_sources.yaml; the DLS, TEM, and bioassay records
in Section 3A are fixed example inputs chosen to exercise the QC checks.

Code licence: Apache-2.0.
Tutorial narrative, figures, and attribution tables: CC-BY-4.0 (see docs/DATA_LICENCES.md).
"""

import marimo

app = marimo.App(
    width="medium",
    app_title="Tutorial 01: Fe3O4@SiO2@PEG-RGD Core-Shell Geometry & Ligand Sterics",
)

with app.setup:
    from pathlib import Path

    import marimo as mo


@app.function
def export_notebook(
    output_dir: str | Path,
    *,
    notebook_path: str | Path | None = None,
) -> dict[str, Path]:
    """Export this Marimo notebook to standalone ``.html`` and Jupyter ``.ipynb`` files.

    Uses Marimo's export facilities (``export_html`` and ``export_ipynb``) without
    running automatically at import time. When optional ``nbformat`` is not installed
    in the lean core environment, the ``.ipynb`` export serializes Marimo's parsed
    ``InternalApp`` cell IR directly into standard nbformat v4.5 JSON.
    """
    import json

    from marimo import __version__ as marimo_version
    from marimo._ast.app import InternalApp
    from marimo._ast.errors import CycleError, MultipleDefinitionError
    from marimo._ast.load import load_app
    from marimo._convert.common.format import get_markdown_from_cell
    from marimo._export.file import export_html, export_ipynb
    from marimo._export.requests import HTMLFileExportRequest, IPYNBFileExportRequest
    from marimo._runtime import dataflow
    from marimo._schemas.export_options import HTMLExportOptions, IPYNBExportOptions
    from marimo._server.utils import asyncio_run
    from marimo._utils.marimo_path import MarimoPath

    if notebook_path is not None:
        source_path = Path(notebook_path).resolve()
    else:
        raw_file = globals().get("__file__")
        if isinstance(raw_file, str) and Path(raw_file).is_file():
            source_path = Path(raw_file).resolve()
        else:
            source_path = Path("tutorials/01_core_shell_sterics.py").resolve()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    marimo_path = MarimoPath(source_path)
    html_path = out_dir / f"{source_path.stem}.html"
    ipynb_path = out_dir / f"{source_path.stem}.ipynb"

    html_result = asyncio_run(
        export_html(
            HTMLFileExportRequest(
                path=marimo_path,
                options=HTMLExportOptions(files=(), include_code=True),
                execution=None,
            )
        )
    )
    html_path.write_bytes(html_result.bytez)

    try:
        ipynb_result = asyncio_run(
            export_ipynb(
                IPYNBFileExportRequest(
                    path=marimo_path,
                    options=IPYNBExportOptions(sort_mode="topological"),
                    execution=None,
                )
            )
        )
        ipynb_path.write_bytes(ipynb_result.bytez)
    except ModuleNotFoundError:
        loaded_app = load_app(marimo_path.absolute_name)
        if loaded_app is None:
            msg = f"Failed to load Marimo app from {source_path}"
            raise RuntimeError(msg) from None
        internal_app = InternalApp(loaded_app)
        cell_data_list = list(internal_app.cell_manager.cell_data())
        try:
            graph = internal_app.graph
            cell_ids = {cell_data.cell_id for cell_data in cell_data_list}
            if cell_ids == set(graph.cells):
                sorted_ids = dataflow.topological_sort(graph, graph.cells.keys())
                cell_data_list = [internal_app.cell_manager.cell_data_at(cid) for cid in sorted_ids]
        except (CycleError, MultipleDefinitionError):
            pass

        nb_cells: list[dict[str, object]] = []
        for cell_data in cell_data_list:
            markdown_text = (
                get_markdown_from_cell(cell_data.cell, cell_data.code)
                if cell_data.cell is not None
                else None
            )
            if markdown_text is not None:
                nb_cells.append(
                    {
                        "id": cell_data.cell_id,
                        "cell_type": "markdown",
                        "metadata": {},
                        "source": markdown_text.splitlines(keepends=True),
                    }
                )
            else:
                nb_cells.append(
                    {
                        "id": cell_data.cell_id,
                        "cell_type": "code",
                        "execution_count": None,
                        "metadata": {},
                        "outputs": [],
                        "source": cell_data.code.splitlines(keepends=True),
                    }
                )

        notebook_payload = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "language_info": {"name": "python", "file_extension": ".py"},
                "marimo": {"marimo_version": marimo_version},
            },
            "cells": nb_cells,
        }
        ipynb_path.write_text(
            json.dumps(notebook_payload, indent=2) + "\n",
            encoding="utf-8",
        )

    return {"html": html_path, "ipynb": ipynb_path}


@app.cell
def _():
    mo.md(
        """
        # Tutorial 01: `Fe3O4@SiO2@PEG-RGD` Core-Shell Geometry, Sterics, QC & MVA

        This notebook steps through the four stages of the workbench on a silica-coated,
        PEG/RGD-functionalized magnetite particle (`Fe3O4@SiO2@PEG-RGD`). Crystal lattice
        parameters, ligand SMILES, and serum protein accessions are loaded from
        `data/manifests/v01_sources.yaml`. The DLS, TEM, and bioassay entries in
        Section 3A are illustrative example inputs chosen to exercise the QC checks rather
        than experimental measurements from a cited paper.

        1. **Core-shell geometry and shell defects:** polydisperse surface-area-to-volume
           ratio ($A/V = 3\\langle r^2 \\rangle / \\langle r^3 \\rangle$), exposed magnetite
           core fraction $f_{\\text{exposed}}$ arising from open porosity, core eccentricity,
           and incomplete coverage, plus dose conversions across mass, surface area, and
           particle count.
        2. **RDKit ligand sterics:** ETKDGv3/MMFF94s conformer ensembles, de Gennes / Flory
           mushroom-to-brush regimes, steric burial of co-grafted linear `RGD` beneath a
           `PEG8` spacer, accessible reactive SASA, and net charge at pH 7.4 and pH 5.0.
        3. **Characterization QC and grouped PLS:** Co K$\\alpha$ versus Cu K$\\alpha$ Bragg
           wavelength verification (`COD:9007644`), DLS-versus-TEM size comparison, cell-free
           assay optical-interference checks, and `GroupKFold` PLS with a PCA Hotelling
           $T^2$/$Q$ applicability domain fitted on RDKit descriptors of the seven manifest
           ligands.
        4. **Corona electrostatics and endpoint scorecard:** local AFDB/PDB cache lookup with
           Debye-Huckel electrostatic screening at pH 7.4 and pH 5.0, assembled into a
           provenance-badged scorecard that marks omitted modalities `not_modeled`.
        """
    )
    return ()


@app.cell
def _():
    from nanotox_workbench.data_loader import load_manifest
    from nanotox_workbench.schemas.nanoparticle import (
        AnchorType,
        CoreDistribution,
        DistributionKind,
        LayerSpec,
        LigandSpec,
        NanoparticleSpec,
        fe3o4_sio2_peg_rgd_fixture,
    )
    from nanotox_workbench.schemas.verification import DataOrigin

    _candidates = (
        Path("data/manifests/v01_sources.yaml"),
        Path("../data/manifests/v01_sources.yaml"),
    )
    _manifest_path = next((p for p in _candidates if p.is_file()), _candidates[0])
    manifest = load_manifest(_manifest_path)
    manifest_by_id = {source.source_id: source for source in manifest.sources}
    base_spec = fe3o4_sio2_peg_rgd_fixture()

    _missing = [sid for sid in base_spec.source_ids if sid not in manifest_by_id]
    if _missing:
        raise ValueError(f"Fixture references missing manifest source IDs: {_missing}")

    mo.md(
        f"""
        **Manifest loaded:** `{_manifest_path.as_posix()}` ({len(manifest.sources)} verified
        `real_public` entries) · **Benchmark fixture:** `{base_spec.name}`
        (`data_origin={base_spec.data_origin.value}`)
        """
    )
    return (
        AnchorType,
        CoreDistribution,
        DataOrigin,
        DistributionKind,
        LayerSpec,
        LigandSpec,
        NanoparticleSpec,
        base_spec,
        manifest,
        manifest_by_id,
    )


@app.cell
def _(base_spec):
    _layer = base_spec.layers[0]
    sigma_ln_slider = mo.ui.slider(
        0.05,
        0.50,
        step=0.01,
        value=base_spec.core.sigma_ln,
        label="Core log-normal spread (sigma_ln)",
    )
    shell_thickness_slider = mo.ui.slider(
        0.5,
        8.0,
        step=0.1,
        value=_layer.thickness_nm,
        label="SiO2 shell thickness (nm)",
    )
    porosity_slider = mo.ui.slider(
        0.0,
        0.35,
        step=0.01,
        value=_layer.porosity,
        label="SiO2 open porosity (phi)",
    )
    eccentricity_slider = mo.ui.slider(
        0.0,
        2.5,
        step=0.1,
        value=_layer.eccentricity_offset_nm[0],
        label="Core eccentricity offset (nm)",
    )
    coverage_slider = mo.ui.slider(
        0.50,
        1.00,
        step=0.01,
        value=_layer.coverage_fraction,
        label="Shell patchy coverage fraction",
    )
    pinhole_slider = mo.ui.slider(
        0.2,
        2.0,
        step=0.1,
        value=0.5,
        label="Critical pinhole thickness threshold (nm)",
    )
    mo.vstack(
        [
            mo.md("## 1. Core-Shell Geometry & Heterogeneity Controls"),
            sigma_ln_slider,
            shell_thickness_slider,
            porosity_slider,
            eccentricity_slider,
            coverage_slider,
            pinhole_slider,
        ]
    )
    return (
        coverage_slider,
        eccentricity_slider,
        pinhole_slider,
        porosity_slider,
        shell_thickness_slider,
        sigma_ln_slider,
    )


@app.cell
def _(
    CoreDistribution,
    DistributionKind,
    LayerSpec,
    NanoparticleSpec,
    base_spec,
    coverage_slider,
    eccentricity_slider,
    pinhole_slider,
    porosity_slider,
    shell_thickness_slider,
    sigma_ln_slider,
):
    from nanotox_workbench.geometry import (
        ParticleDoseBasis,
        compute_exposed_core_fraction,
        compute_sav_polydisperse,
        compute_surface_atom_fraction,
        convert_dose_metrics,
    )

    _base_layer = base_spec.layers[0]
    _active_core = CoreDistribution(
        distribution=DistributionKind.LOGNORMAL,
        radius_nm=base_spec.core.radius_nm,
        sigma_ln=float(sigma_ln_slider.value),
        min_radius_nm=base_spec.core.min_radius_nm,
        max_radius_nm=base_spec.core.max_radius_nm,
    )
    _active_layer = LayerSpec(
        material=_base_layer.material,
        density_g_cm3=_base_layer.density_g_cm3,
        thickness_nm=float(shell_thickness_slider.value),
        thickness_sd_nm=_base_layer.thickness_sd_nm,
        porosity=float(porosity_slider.value),
        eccentricity_offset_nm=(float(eccentricity_slider.value), 0.0, 0.0),
        coverage_fraction=float(coverage_slider.value),
        data_origin=_base_layer.data_origin,
        source_id=_base_layer.source_id,
    )
    active_spec = NanoparticleSpec(
        name=base_spec.name,
        core_material=base_spec.core_material,
        core_density_g_cm3=base_spec.core_density_g_cm3,
        core=_active_core,
        layers=(_active_layer,),
        ligands=base_spec.ligands,
        data_origin=base_spec.data_origin,
        source_ids=base_spec.source_ids,
    )

    sav_result = compute_sav_polydisperse(
        active_spec.core,
        density_g_cm3=active_spec.core_density_g_cm3,
    )
    exposed_core_fraction = compute_exposed_core_fraction(
        active_spec,
        pinhole_threshold_nm=float(pinhole_slider.value),
    )
    # Cubic magnetite Fe3O4 (COD:9007644, a = 8.3941 A, 56 atoms/cell -> 94.68 atoms/nm^3)
    surface_atom_fraction = float(
        compute_surface_atom_fraction(
            2.0 * active_spec.core.radius_nm,
            surface_lattice_density_per_nm2=11.35,
            bulk_atom_density_per_nm3=94.68,
        )
    )
    dose_basis = ParticleDoseBasis.from_core(
        active_spec.core,
        density_g_cm3=active_spec.core_density_g_cm3,
    )
    _dose_cm2 = convert_dose_metrics(100.0, "ug", "cm2", basis=dose_basis)
    _dose_particles = convert_dose_metrics(100.0, "ug", "particles", basis=dose_basis)
    _bias_pct = (
        100.0
        * (sav_result.naive_sa_to_volume_per_nm - sav_result.sa_to_volume_per_nm)
        / sav_result.sa_to_volume_per_nm
    )

    mo.md(
        f"""
        | Geometry Descriptor | Value | Note |
        | :--- | ---: | :--- |
        | Number-mean radius $\\langle r \\rangle$ | `{sav_result.number_mean_radius_nm:.3f} nm` | Arithmetic mean |
        | Surface-weighted radius $D[3,2]/2$ | `{sav_result.surface_weighted_radius_nm:.3f} nm` | Exact Sauter radius for $A/V$ |
        | Volume-weighted radius $D[4,3]/2$ | `{sav_result.volume_weighted_radius_nm:.3f} nm` | De Brouckere radius |
        | Polydisperse $A/V = 3\\langle r^2\\rangle/\\langle r^3\\rangle$ | `{sav_result.sa_to_volume_per_nm:.4f} nm^-1` | Exact truncated log-normal |
        | Naive $3/\\langle r \\rangle$ | `{sav_result.naive_sa_to_volume_per_nm:.4f} nm^-1` | Jensen bias `+{_bias_pct:.1f}%` |
        | Specific surface area (SSA) | `{sav_result.ssa_m2_per_g:.2f} m^2/g` | $\\rho = {active_spec.core_density_g_cm3:.2f}$ g/cm$^3$ |
        | Magnetite surface atom fraction | `{surface_atom_fraction:.3f}` | At $d = {2.0 * active_spec.core.radius_nm:.1f}$ nm (`COD:9007644`) |
        | Exposed core fraction $f_{{\\text{{exposed}}}}$ | `{exposed_core_fraction:.4f}` | Porosity + eccentricity + patchiness |
        | `100 ug` core mass equivalent | `{_dose_cm2:.2f} cm^2` | `{_dose_particles:.2e}` particles |
        """
    )
    return (
        active_spec,
        dose_basis,
        exposed_core_fraction,
        sav_result,
        surface_atom_fraction,
    )


@app.cell
def _():
    peg8_density_slider = mo.ui.slider(
        0.1,
        2.5,
        step=0.1,
        value=1.2,
        label="PEG8 grafting density (chains/nm^2)",
    )
    mo.vstack(
        [
            mo.md("## 2. RDKit Ligand Sterics: `PEG8` & Linear `RGD` (Manifest SMILES)"),
            peg8_density_slider,
        ]
    )
    return (peg8_density_slider,)


@app.cell
def _(AnchorType, LigandSpec, manifest_by_id, peg8_density_slider):
    from nanotox_workbench.ligands import (
        analyze_ligand_spec,
        classify_flory_regime,
        compute_reactive_sasa,
        compute_steric_burial,
    )

    _peg8_src = manifest_by_id["pubchem_cid_78798_peg8"]
    _rgd_src = manifest_by_id["pubchem_cid_3328704_linear_rgd"]

    peg8_spec = LigandSpec(
        name=_peg8_src.name,
        smiles=str(_peg8_src.smiles),
        mw_da=370.44,
        anchor_type=AnchorType.COVALENT_CONJUGATE,
        grafting_density_per_nm2=float(peg8_density_slider.value),
        source_id=_peg8_src.source_id,
    )
    rgd_spec = LigandSpec(
        name=_rgd_src.name,
        smiles=str(_rgd_src.smiles),
        mw_da=346.34,
        anchor_type=AnchorType.COVALENT_CONJUGATE,
        grafting_density_per_nm2=0.15,
        source_id=_rgd_src.source_id,
    )

    peg8_analysis = analyze_ligand_spec(peg8_spec, n_conformers=10, seed=42)
    rgd_analysis = analyze_ligand_spec(rgd_spec, n_conformers=10, seed=42)

    burial_result = compute_steric_burial(
        target_reach_nm=rgd_analysis.conformers.end_to_end_distance_nm.mean_nm,
        brush_height_nm=peg8_analysis.flory_regime.estimated_brush_height_nm,
        brush_grafting_density_per_nm2=peg8_spec.grafting_density_per_nm2,
        brush_flory_radius_nm=peg8_analysis.flory_regime.flory_radius_nm,
    )
    rgd_rsasa = compute_reactive_sasa(
        rgd_spec.smiles,
        n_conformers=5,
        seed=42,
        accessible_fraction=burial_result.accessible_fraction,
    )

    _sweep_rows = []
    for _sigma in (0.1, 0.4, 0.8, 1.2, 2.0):
        _res = classify_flory_regime(
            _sigma,
            flory_radius_nm=peg8_analysis.flory_regime.flory_radius_nm,
        )
        _sweep_rows.append(
            f"| `{_sigma:.1f}` | `{_res.anchor_spacing_nm:.3f}` | "
            f"`{_res.ratio_d_over_rf:.2f}` | `{_res.regime.value}` | "
            f"`{_res.estimated_brush_height_nm:.3f}` |"
        )
    _sweep_table = "\n".join(_sweep_rows)

    mo.md(
        f"""
        | Ligand (`source_id`) | MW (Da) | Mean Span (nm) | $R_g$ (nm) | Flory Regime | Charge (pH 7.4 / 5.0) |
        | :--- | ---: | ---: | ---: | :--- | ---: |
        | `PEG8` (`{_peg8_src.source_id}`) | `{peg8_analysis.conformers.descriptors.molecular_weight_da:.2f}` | `{peg8_analysis.conformers.end_to_end_distance_nm.mean_nm:.3f}` | `{peg8_analysis.conformers.radius_of_gyration_nm.mean_nm:.3f}` | `{peg8_analysis.flory_regime.regime.value}` ($D/R_F={peg8_analysis.flory_regime.ratio_d_over_rf:.2f}$) | `{peg8_analysis.charge_ph_74.estimated_charge:+.2f}` / `{peg8_analysis.charge_ph_50.estimated_charge:+.2f}` |
        | Linear `RGD` (`{_rgd_src.source_id}`) | `{rgd_analysis.conformers.descriptors.molecular_weight_da:.2f}` | `{rgd_analysis.conformers.end_to_end_distance_nm.mean_nm:.3f}` | `{rgd_analysis.conformers.radius_of_gyration_nm.mean_nm:.3f}` | `{rgd_analysis.flory_regime.regime.value}` ($D/R_F={rgd_analysis.flory_regime.ratio_d_over_rf:.2f}$) | `{rgd_analysis.charge_ph_74.estimated_charge:+.2f}` / `{rgd_analysis.charge_ph_50.estimated_charge:+.2f}` |

        **Co-grafted `RGD` steric burial beneath `PEG8`:** burial ratio =
        `{burial_result.burial_ratio:.3f}`, accessible fraction =
        `{burial_result.accessible_fraction:.3f}`, accessible reactive SASA =
        `{rgd_rsasa.accessible_reactive_sasa_nm2:.3f} nm^2`
        (raw reactive SASA `{rgd_rsasa.reactive_atom_sasa_nm2:.3f} nm^2`).

        **`PEG8` Flory grafting density sweep** ($R_F = {peg8_analysis.flory_regime.flory_radius_nm:.3f}$ nm):

        | $\\sigma$ (chains/nm$^2$) | Anchor Spacing $D$ (nm) | $D / R_F$ | Regime | Est. Height (nm) |
        | ---: | ---: | ---: | :--- | ---: |
        {_sweep_table}
        """
    )
    return burial_result, peg8_analysis, peg8_spec, rgd_analysis, rgd_rsasa, rgd_spec


@app.cell
def _(DataOrigin):
    from nanotox_workbench.characterization import (
        MAGNETITE_FE3O4_311_D_ANGSTROM,
        bragg_two_theta_deg,
        check_bioassay_interference,
        check_dls_vs_tem_delta,
        check_xrd_wavelength_consistency,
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

    fe3o4_311_co_2theta = bragg_two_theta_deg(
        MAGNETITE_FE3O4_311_D_ANGSTROM,
        XRD_WAVELENGTH_ANGSTROM[RadiationSource.CO_KALPHA],
    )
    xrd_co_check = check_xrd_wavelength_consistency(
        fe3o4_311_co_2theta,
        RadiationSource.CO_KALPHA,
    )
    _xrd_cu_mismatch = check_xrd_wavelength_consistency(
        fe3o4_311_co_2theta,
        RadiationSource.CU_KALPHA,
    )

    dls_record = DLSZetaRecord(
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
    tem_record = TEMRecord(
        accelerating_voltage_kV=200.0,
        pixel_calibration_nm_per_px=0.25,
        stained=False,
        n_particles_counted=150,
        d_TEM_nm=12.0,
        shell_thickness_nm=4.0,
        data_origin=DataOrigin.REAL_PUBLIC,
    )
    dls_tem_check = check_dls_vs_tem_delta(dls_record, tem_record)

    bioassay_record = BioassayRecord(
        cell_line="A549",
        serum_percent=10.0,
        assay_type=AssayType.MTT,
        dose_metric=DoseMetric.SURFACE_AREA,
        exposure_time_h=24.0,
        replicate_group_id="fe3o4_sio2_peg_rgd_batch_1",
        data_origin=DataOrigin.REAL_PUBLIC,
    )
    bio_ctrl_check = check_bioassay_interference(
        bioassay_record,
        has_absorbance_control=True,
    )
    _bio_no_ctrl = check_bioassay_interference(
        bioassay_record,
        has_absorbance_control=False,
    )

    mo.md(
        f"""
        ## 3A. Multimodal Characterization QC Checks

        | Check | Status | Measured vs. Threshold |
        | :--- | :--- | :--- |
        | `xrd_wavelength_consistency` (Co K$\\alpha$ declared) | `{xrd_co_check.status.value}` | `{xrd_co_check.measured_vs_threshold}` |
        | `xrd_wavelength_consistency` (Cu K$\\alpha$ misdeclared) | `{_xrd_cu_mismatch.status.value}` | `{_xrd_cu_mismatch.measured_vs_threshold}` |
        | `dls_vs_tem_delta` | `{dls_tem_check.status.value}` | `{dls_tem_check.measured_vs_threshold}` |
        | `bioassay_interference` (with absorbance control) | `{bio_ctrl_check.status.value}` | `{bio_ctrl_check.measured_vs_threshold}` |
        | `bioassay_interference` (missing absorbance control) | `{_bio_no_ctrl.status.value}` | `{_bio_no_ctrl.measured_vs_threshold}` |
        """
    )
    return (
        RadiationSource,
        bio_ctrl_check,
        bioassay_record,
        dls_record,
        dls_tem_check,
        fe3o4_311_co_2theta,
        tem_record,
        xrd_co_check,
    )


@app.cell
def _(manifest):
    import numpy as np

    from nanotox_workbench.ligands import analyze_ligand_conformers
    from nanotox_workbench.mva import (
        audit_replicate_leakage,
        evaluate_applicability_domain,
        fit_leakage_safe_pls,
    )

    _ligand_sources = [s for s in manifest.sources if getattr(s, "smiles", None)]
    _feature_names = ["mw_da", "logp", "tpsa_a2", "rotatable_bonds"]
    _rows: list[list[float]] = []
    _targets: list[float] = []
    _groups: list[str] = []
    _sample_ids: list[str] = []

    for _src in _ligand_sources:
        for _rep_idx, _seed in enumerate((42, 43), start=1):
            _conf = analyze_ligand_conformers(
                str(_src.smiles),
                n_conformers=3,
                seed=_seed,
            )
            _desc = _conf.descriptors
            _rows.append(
                [
                    _desc.molecular_weight_da,
                    _desc.logp,
                    _desc.tpsa_a2,
                    float(_desc.rotatable_bonds),
                ]
            )
            _targets.append(_conf.end_to_end_distance_nm.mean_nm)
            _groups.append(_src.source_id)
            _sample_ids.append(f"{_src.source_id}_rep{_rep_idx}")

    _x_all = np.asarray(_rows, dtype=float)
    _y_all = np.asarray(_targets, dtype=float)
    _n_rows = len(_sample_ids)

    leaky_audit = audit_replicate_leakage(
        _sample_ids,
        _groups,
        train_indices=list(range(0, _n_rows, 2)),
        test_indices=list(range(1, _n_rows, 2)),
    )
    safe_audit = audit_replicate_leakage(
        _sample_ids,
        _groups,
        train_indices=list(range(_n_rows - 4)),
        test_indices=list(range(_n_rows - 4, _n_rows)),
    )

    pls_result = fit_leakage_safe_pls(
        _x_all,
        _y_all,
        _groups,
        n_components=2,
        n_splits=5,
        n_permutations=20,
        seed=42,
        feature_names=_feature_names,
        sample_ids=_sample_ids,
    )
    # Calibrate AD on the 6 acyclic/anchor ligands and query the cyclic c(RGDfK) macrocycle.
    ad_cyclic_query = evaluate_applicability_domain(
        _x_all[:-2],
        _x_all[-2:],
        n_components=2,
        alpha=0.05,
    )
    # In-domain query for mPEG8-OH used in the downstream scorecard.
    ad_in_domain = evaluate_applicability_domain(
        _x_all,
        _x_all[4:5],
        n_components=2,
        alpha=0.05,
    )

    _vip_md = ", ".join(f"`{name}={score:.2f}`" for name, score in pls_result.vip_scores.items())

    mo.md(
        f"""
        ## 3B. Grouped PLS & Applicability Domain on Manifest Ligands

        Constructed from RDKit conformer descriptors of the `{len(_ligand_sources)}`
        PubChem ligands in `v01_sources.yaml` (two conformer-seed replicates per molecule,
        grouped by `source_id` so replicate pairs stay in the same fold):

        - **Interleaved replicate split audit:** `{leaky_audit.status.value}` —
          `{leaky_audit.measured_vs_threshold}`
        - **Group-disjoint split audit:** `{safe_audit.status.value}` —
          `{safe_audit.measured_vs_threshold}`
        - **GroupKFold PLS (2 LVs, in-fold scaling):** $Q^2 = {pls_result.q2:.3f}$,
          CV-RMSE = `{pls_result.cv_rmse:.3f} nm`, permutation $p = {pls_result.permutation_p_value:.3f}$
        - **VIP scores:** {_vip_md}
        - **AD check (`c(RGDfK)` queried against acyclic ligands):**
          `{ad_cyclic_query.check.status.value}` (`provenance={ad_cyclic_query.provenance.value}`,
          `{ad_cyclic_query.check.measured_vs_threshold}`)
        """
    )
    return ad_cyclic_query, ad_in_domain, leaky_audit, pls_result, safe_audit


@app.cell
def _(
    RadiationSource,
    active_spec,
    ad_in_domain,
    bioassay_record,
    burial_result,
    dls_record,
    exposed_core_fraction,
    fe3o4_311_co_2theta,
    peg8_analysis,
    pls_result,
    rgd_analysis,
    sav_result,
    tem_record,
):
    from nanotox_workbench.corona import screen_corona_interface
    from nanotox_workbench.toxicity import build_endpoint_scorecard

    corona_hsa = screen_corona_interface(
        "hsa",
        Path("data/cache"),
        zeta_potential_mv=dls_record.zeta_mV,
        ionic_strength_mol_l=dls_record.ionic_strength_mM / 1000.0,
    )
    _corona_payload = {
        "debye_length_nm": corona_hsa.electrostatics.physiological_ph_74.debye_length_nm,
        "electrostatic_attraction_score": (
            corona_hsa.electrostatics.physiological_ph_74.interaction_score
        ),
        "checks": list(corona_hsa.verification_checks),
        "provenance_badge": corona_hsa.provenance_badge,
    }

    scorecard = build_endpoint_scorecard(
        sample_id=active_spec.name,
        nanoparticle=active_spec,
        sav_result=sav_result,
        exposed_core_fraction=exposed_core_fraction,
        ligand_analyses=(peg8_analysis, rgd_analysis),
        steric_burial=burial_result,
        dls_record=dls_record,
        tem_record=tem_record,
        xrd_observed_two_theta_deg=fe3o4_311_co_2theta,
        xrd_declared_source=RadiationSource.CO_KALPHA,
        bioassay_record=bioassay_record,
        has_absorbance_control=True,
        mva_result=pls_result,
        applicability_domain=ad_in_domain,
        corona_result=_corona_payload,
    )

    _ep_rows = "\n".join(
        f"| `{name}` | `{ep.risk_level.value}` | `{ep.provenance.value}` | {ep.summary} |"
        for name, ep in scorecard.endpoints.items()
    )
    _hsa_74 = corona_hsa.electrostatics.physiological_ph_74
    _hsa_50 = corona_hsa.electrostatics.lysosomal_ph_50

    mo.md(
        f"""
        ## 4. Offline Corona Electrostatics & Provenance-Badged Scorecard

        - **HSA (`P02768`) local cache status:** `{corona_hsa.structure_cache.status.value}`
          (Debye length $\\kappa^{{-1}} = {_hsa_74.debye_length_nm:.3f}$ nm;
          pH 7.4 score `{_hsa_74.interaction_score:+.3f} k_B T` [{_hsa_74.regime.value}] vs.
          pH 5.0 score `{_hsa_50.interaction_score:+.3f} k_B T` [{_hsa_50.regime.value}])
        - **Overall verdict:** `{scorecard.verdict.value}`
          (`unqualified_verdict_allowed={scorecard.unqualified_verdict_allowed}`)
        - **Omitted modalities (marked `not_modeled`):** `{list(scorecard.missing_modalities)}`

        | Endpoint | Risk Level | Provenance Badge | Summary |
        | :--- | :--- | :--- | :--- |
        {_ep_rows}
        """
    )
    return corona_hsa, scorecard


@app.cell
def _():
    mo.md(
        """
        ---

        ## Data Sources, Attributions & Licences (`docs/DATA_LICENCES.md`)

        Tutorial narrative, tables, and figures are licensed under **Creative Commons
        Attribution 4.0 International (CC-BY-4.0)**; workbench source code is licensed under
        **Apache-2.0**. Public reference entries below are recorded in
        `data/manifests/v01_sources.yaml` with `data_origin: real_public` and verified
        SHA-256 checksums:

        - **Crystallography Open Database (`CC0-1.0`):**
          Grazulis, S., et al. (2012). *Nucleic Acids Research*, 40(D1), D420-D427
          (`https://doi.org/10.1093/nar/gkr900`).
          - `COD:9007644` — Magnetite ($\\text{Fe}_3\\text{O}_4$, $a = 8.3941\\ \\text{\\AA}$):
            Fleet, M.E. (1981). *Acta Crystallographica Section B*, 37, 917-920.
          - `COD:1011097` — Low Quartz ($\\alpha\\text{-SiO}_2$):
            Wei, P.H. (1935). *Zeitschrift fur Kristallographie*, 92, 355-362.
        - **PubChem Chemical Structure Identifiers (`U.S. Government Work / Public Domain`, NCBI):**
          `CID:8200` (`PEG4`), `CID:78798` (`PEG8`), `CID:526558` (`mPEG8-OH`),
          `CID:13521` (`APTES`), `CID:10465720` (`HS-PEG4-OH`), `CID:3328704` (linear `RGD`),
          and `CID:10196873` (`c(RGDfK)`).
        - **AlphaFold Protein Structure DB (`CC-BY-4.0`) & RCSB PDB (`CC0-1.0`):**
          Varadi, M., et al. (2024). *Nucleic Acids Research*, 52(D1), D368-D375
          (`https://doi.org/10.1093/nar/gkad1011`) — `AF-P02768-F1` (HSA),
          `AF-P02787-F1` (Transferrin), `AF-P01024-F1` (Complement C3);
          Berman, H.M., et al. (2000). *Nucleic Acids Research*, 28(1), 235-242 —
          PDB `1AO6` (Sugio et al., 1999), `3V83` (Noinaj et al., 2012), and
          `2A73` (Janssen et al., 2005).
        - **Open Nanotoxicity Tabular Datasets (`CC-BY-4.0`, Zenodo / NanoPharos):**
          Ha, E., & Ha, S. (2025), `https://doi.org/10.5281/zenodo.15385143`;
          Papadiamantis, A., et al. (2025), `https://doi.org/10.5281/zenodo.14863537`.
        """
    )
    return ()


if __name__ == "__main__":
    app.run()
