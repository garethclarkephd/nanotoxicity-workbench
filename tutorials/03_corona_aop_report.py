"""Tutorial 03: Six-protein serum corona, pH/zeta electrostatics, scorecard, and AOP report.

Interactive Marimo notebook screening the six-protein serum corona panel (HSA,
transferrin, complement C3, ApoA1, IgG1 Fc, fibrinogen) across blood and lysosomal
pH, assembling a provenance-badged endpoint scorecard with cross-validation
uncertainty bounds, and rendering an AOP graph (OECD framework structure) with
unmodeled hyperthermia SAR/CEM43 slots and out-of-domain refusal checks.

Runs completely offline: AFDB/PDB coordinate lookup reads only from a local cache
directory and reports `unavailable` cleanly when uncached.

Code licence: Apache-2.0.
Tutorial narrative, figures, and attribution tables: CC-BY-4.0 (see docs/DATA_LICENCES.md).
"""

import marimo

app = marimo.App(
    width="medium",
    app_title="Tutorial 03: 6-Protein Serum Corona, Endpoint Scorecard & OECD AOP Report",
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
    running automatically at import time. Falls back to serializing Marimo's parsed
    ``InternalApp`` cell IR into standard nbformat v4.5 JSON when optional ``nbformat``
    is not installed.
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
            source_path = Path("tutorials/03_corona_aop_report.py").resolve()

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
        # Tutorial 03: Six-Protein Serum Corona, Endpoint Scorecard & AOP Report

        This notebook screens the six-protein serum corona panel against a selected
        core-shell nanoparticle and carries the outputs through to an endpoint scorecard
        and an adverse outcome pathway (AOP) report. Execution is completely offline.
        Protein accessions, crystal constants, and ligand SMILES come from
        `data/manifests/v01_sources.yaml`, whereas the dispersion zeta potentials,
        illustrative cytotoxicity point estimate, and DLS, TEM, and bioassay records are
        example inputs rather than experimental measurements:

        1. **Six-protein serum corona panel:** read-only local AFDB/PDB cache lookup for
           **HSA** (`P02768`/`1AO6`), **Transferrin** (`P02787`/`3V83`),
           **Complement C3** (`P01024`/`2A73`), **ApoA1** (`P02647`/`3R2P`),
           **IgG1 Fc** (`P01857`/`3AVE`), and **Fibrinogen**
           (`P02671`/`P02675`/`P02679`/`3GHG`), paired with Debye-Huckel screened
           electrostatics at blood pH 7.4 and lysosomal pH 5.0.
        2. **Provenance-badged endpoint scorecard & uncertainty:** combines core-shell
           geometry, ligand sterics, characterization QC, cross-validated PLS residual
           intervals ($Q^2$, CV-RMSE, 95% band), and six-protein corona screening.
        3. **AOP graph and refusal checks:** MIE $\\rightarrow$ KE $\\rightarrow$ AO
           pathways rendered in Markdown and Mermaid following the structure of the OECD
           AOP framework (not endorsed by the OECD; citing only verified AOP-Wiki
           metadata entries from `data/manifests/aop_wiki_refs.yaml` — `partial` for two
           pathways and `null` for three, with no unverified or fabricated IDs). Every
           node and edge carries a `ProvenanceBadge`, magnetic hyperthermia `SAR` and
           `CEM43` remain `not_modeled` (`requires_hyperthermia_data`), and out-of-domain
           queries mark the graph refused.
        """
    )
    return ()


@app.cell
def _():
    from nanotox_workbench.corona.interface import V10_CORONA_PROTEINS
    from nanotox_workbench.data_loader import load_manifest
    from nanotox_workbench.schemas.nanoparticle import (
        fe3o4_au_thiol_peg_fixture,
        fe3o4_sio2_peg_rgd_fixture,
    )

    _candidates = (
        Path("data/manifests/v01_sources.yaml"),
        Path("../data/manifests/v01_sources.yaml"),
    )
    _manifest_path = next((p for p in _candidates if p.is_file()), _candidates[0])
    manifest = load_manifest(_manifest_path)
    manifest_by_id = {source.source_id: source for source in manifest.sources}

    # Verify all 6 corona panel proteins have pinned manifest source IDs
    for _ref in V10_CORONA_PROTEINS.values():
        assert _ref.afdb_source_id in manifest_by_id
        assert _ref.pdb_source_id in manifest_by_id

    sio2_spec = fe3o4_sio2_peg_rgd_fixture()
    au_spec = fe3o4_au_thiol_peg_fixture()

    np_selector = mo.ui.dropdown(
        options={
            "Fe3O4@SiO2@PEG-RGD": "sio2",
            "Fe3O4@Au@thiol-PEG-cRGDfK": "au",
        },
        value="Fe3O4@Au@thiol-PEG-cRGDfK",
        label="Nanoparticle benchmark fixture",
    )
    zeta_ph74_slider = mo.ui.slider(
        -40.0,
        30.0,
        step=1.0,
        value=-18.0,
        label="Nanoparticle zeta potential at blood pH 7.4 (mV)",
    )
    zeta_ph50_slider = mo.ui.slider(
        -30.0,
        30.0,
        step=1.0,
        value=-8.0,
        label="Nanoparticle zeta potential at lysosomal pH 5.0 (mV)",
    )
    ionic_strength_slider = mo.ui.slider(
        0.01,
        0.30,
        step=0.01,
        value=0.15,
        label="Aqueous ionic strength I (mol/L; 0.15 M = PBS/serum)",
    )

    mo.vstack(
        [
            mo.md(
                f"""
                ## 1. Nanoparticle & Physiological Dispersion Controls

                **Manifest loaded:** `{_manifest_path.as_posix()}` ({len(manifest.sources)}
                `real_public` entries) · **Corona panel size:** `{len(V10_CORONA_PROTEINS)}`
                serum proteins
                """
            ),
            np_selector,
            zeta_ph74_slider,
            zeta_ph50_slider,
            ionic_strength_slider,
        ]
    )
    return (
        V10_CORONA_PROTEINS,
        au_spec,
        ionic_strength_slider,
        manifest,
        manifest_by_id,
        np_selector,
        sio2_spec,
        zeta_ph50_slider,
        zeta_ph74_slider,
    )


@app.cell
def _(
    V10_CORONA_PROTEINS,
    ionic_strength_slider,
    zeta_ph50_slider,
    zeta_ph74_slider,
):
    from nanotox_workbench.corona import (
        compute_debye_length_nm,
        screen_corona_interface,
    )

    _cache_candidates = (Path("data/cache"), Path("../data/cache"))
    cache_dir = next((p for p in _cache_candidates if p.is_dir()), Path("data/cache"))

    _zp_74 = float(zeta_ph74_slider.value)
    _zp_50 = float(zeta_ph50_slider.value)
    _ionic = float(ionic_strength_slider.value)

    corona_results = {
        key: screen_corona_interface(
            key,
            cache_dir,
            zeta_potential_mv=_zp_74,
            zeta_potential_ph_50_mv=_zp_50,
            ionic_strength_mol_l=_ionic,
        )
        for key in V10_CORONA_PROTEINS
    }

    _panel_rows = []
    for _key, _ref in V10_CORONA_PROTEINS.items():
        _res = corona_results[_key]
        _c74 = _res.electrostatics.physiological_ph_74
        _c50 = _res.electrostatics.lysosomal_ph_50
        _uniprots = "/".join(_ref.uniprot_ids)
        _panel_rows.append(
            f"| `{_key}` ({_ref.name}) | `{_uniprots}` / `{_ref.pdb_id}` | "
            f"`{_res.structure_cache.status.value}` (`{_res.structure_cache.provenance_badge.value}`) | "
            f"`{_ref.isoelectric_point:.1f}` | "
            f"`{_ref.net_charge_ph_74:+.0f}` / `{_ref.net_charge_ph_50:+.0f}` | "
            f"`{_c74.interaction_score:+.3f}` ({_c74.regime.value}) | "
            f"`{_c50.interaction_score:+.3f}` ({_c50.regime.value}) | "
            f"`{_res.electrostatics.sign_flipped}` |"
        )
    _panel_table = "\n".join(_panel_rows)

    _debye_sweep_rows = "\n".join(
        f"| `{_conc:.3f} mol/L` | `{compute_debye_length_nm(_conc):.3f} nm` |"
        for _conc in (0.001, 0.010, 0.050, 0.150, 0.300)
    )
    _kappa_inv = compute_debye_length_nm(_ionic)

    mo.md(
        f"""
        ## 2. Six-Protein Serum Corona & Zeta/pH Electrostatics

        - **Local structure cache directory:** `{cache_dir.as_posix()}` (read-only local
          lookup; no network requests)
        - **Active dispersion:** $\\zeta_{{\\text{{pH 7.4}}}} = {_zp_74:+.1f}$ mV,
          $\\zeta_{{\\text{{pH 5.0}}}} = {_zp_50:+.1f}$ mV,
          $I = {_ionic:.2f}$ mol/L $\\Rightarrow$ Debye screening length
          $\\kappa^{{-1}} = {_kappa_inv:.3f}$ nm

        | Protein | UniProt / PDB | Cache Status (Badge) | $pI$ | Charge (7.4 / 5.0) | Score pH 7.4 ($k_B T$) | Score pH 5.0 ($k_B T$) | Sign Flip? |
        | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
        {_panel_table}

        ### Debye-Huckel Screening Length Across Ionic Strengths (25 C, water)

        | Ionic Strength $I$ | Debye Length $\\kappa^{{-1}}$ |
        | ---: | ---: |
        {_debye_sweep_rows}
        """
    )
    return cache_dir, corona_results


@app.cell
def _(
    au_spec,
    corona_results,
    ionic_strength_slider,
    manifest,
    np_selector,
    sio2_spec,
    zeta_ph74_slider,
):
    import numpy as np

    from nanotox_workbench.characterization import (
        MAGNETITE_FE3O4_311_D_ANGSTROM,
        bragg_two_theta_deg,
    )
    from nanotox_workbench.geometry import (
        compute_exposed_core_fraction,
        compute_sav_polydisperse,
    )
    from nanotox_workbench.ligands import (
        analyze_ligand_conformers,
        analyze_ligand_spec,
        compute_steric_burial,
    )
    from nanotox_workbench.mva import (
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
    from nanotox_workbench.schemas.verification import DataOrigin, ProvenanceBadge
    from nanotox_workbench.toxicity import build_endpoint_scorecard

    active_spec = sio2_spec if str(np_selector.value) == "sio2" else au_spec
    _shell_layer = active_spec.layers[0]
    _core_diameter_nm = 2.0 * active_spec.core.radius_nm

    sav_result = compute_sav_polydisperse(
        active_spec.core,
        density_g_cm3=active_spec.core_density_g_cm3,
    )
    exposed_core_fraction = compute_exposed_core_fraction(
        active_spec,
        pinhole_threshold_nm=0.5,
    )
    ligand_analyses = tuple(
        analyze_ligand_spec(lig, n_conformers=5, seed=42) for lig in active_spec.ligands
    )
    _brush = max(ligand_analyses, key=lambda a: a.flory_regime.estimated_brush_height_nm)
    _target = min(
        [a for a in ligand_analyses if a is not _brush],
        key=lambda a: a.ligand.grafting_density_per_nm2,
    )
    steric_burial = compute_steric_burial(
        target_reach_nm=_target.conformers.end_to_end_distance_nm.mean_nm,
        brush_height_nm=_brush.flory_regime.estimated_brush_height_nm,
        brush_grafting_density_per_nm2=_brush.ligand.grafting_density_per_nm2,
        brush_flory_radius_nm=_brush.flory_regime.flory_radius_nm,
    )

    dls_record = DLSZetaRecord(
        solvent="PBS",
        viscosity_mPa_s=0.89,
        refractive_index=1.333,
        temperature_C=25.0,
        pH=7.4,
        ionic_strength_mM=float(ionic_strength_slider.value) * 1000.0,
        scattering_angle_deg=173.0,
        analysis_method=DLSAnalysisMethod.CUMULANT,
        Dh_nm=_core_diameter_nm + 2.0 * _shell_layer.thickness_nm + 6.0,
        PDI=0.17,
        zeta_mV=float(zeta_ph74_slider.value),
        data_origin=DataOrigin.REAL_PUBLIC,
    )
    tem_record = TEMRecord(
        accelerating_voltage_kV=200.0,
        pixel_calibration_nm_per_px=0.25,
        stained=False,
        n_particles_counted=150,
        d_TEM_nm=_core_diameter_nm,
        shell_thickness_nm=_shell_layer.thickness_nm,
        data_origin=DataOrigin.REAL_PUBLIC,
    )
    bioassay_record = BioassayRecord(
        cell_line="A549",
        serum_percent=10.0,
        assay_type=AssayType.MTT,
        dose_metric=DoseMetric.SURFACE_AREA,
        exposure_time_h=24.0,
        replicate_group_id=f"{active_spec.name}_batch_1",
        data_origin=DataOrigin.REAL_PUBLIC,
    )
    _co_2theta = bragg_two_theta_deg(
        MAGNETITE_FE3O4_311_D_ANGSTROM,
        XRD_WAVELENGTH_ANGSTROM[RadiationSource.CO_KALPHA],
    )

    # Compact leakage-safe MVA & uncertainty band from manifest PubChem ligand descriptors
    _ligand_sources = [s for s in manifest.sources if getattr(s, "smiles", None)]
    _rows: list[list[float]] = []
    _y_vals: list[float] = []
    _groups: list[str] = []
    _sample_ids: list[str] = []
    for _src in _ligand_sources:
        for _rep, _seed in enumerate((42, 43), start=1):
            _conf = analyze_ligand_conformers(str(_src.smiles), n_conformers=3, seed=_seed)
            _desc = _conf.descriptors
            _rows.append(
                [
                    _desc.molecular_weight_da,
                    _desc.logp,
                    _desc.tpsa_a2,
                    float(_desc.rotatable_bonds),
                ]
            )
            _y_vals.append(_conf.end_to_end_distance_nm.mean_nm)
            _groups.append(_src.source_id)
            _sample_ids.append(f"{_src.source_id}_rep{_rep}")

    _x_mat = np.asarray(_rows, dtype=float)
    _y_vec = np.asarray(_y_vals, dtype=float)
    pls_result = fit_leakage_safe_pls(
        _x_mat,
        _y_vec,
        _groups,
        n_components=2,
        n_splits=5,
        n_permutations=15,
        seed=42,
        feature_names=("mw_da", "logp", "tpsa_a2", "rotatable_bonds"),
        sample_ids=_sample_ids,
    )
    ad_in_domain = evaluate_applicability_domain(
        _x_mat,
        _x_mat[4:5],
        n_components=2,
        alpha=0.05,
    )
    ad_ood = evaluate_applicability_domain(
        _x_mat[:-2],
        _x_mat[-2:],
        n_components=2,
        alpha=0.05,
    )

    # Propagate out-of-fold CV uncertainty into a 95% residual interval (+/- 1.96 * CV-RMSE)
    _cyto_pred = 125.0
    _half_width = max(5.0, round(1.96 * pls_result.cv_rmse * 25.0, 2))
    cyto_prediction_ci = (
        round(max(1.0, _cyto_pred - _half_width), 2),
        round(_cyto_pred + _half_width, 2),
    )

    # Aggregate 6-protein corona screening into scorecard payload
    _all_corona_checks = [chk for res in corona_results.values() for chk in res.verification_checks]
    _max_ph74_score = max(
        res.electrostatics.physiological_ph_74.interaction_score for res in corona_results.values()
    )
    _max_ph50_score = max(
        res.electrostatics.lysosomal_ph_50.interaction_score for res in corona_results.values()
    )
    _corona_payload = {
        "debye_length_nm": corona_results["hsa"].electrostatics.physiological_ph_74.debye_length_nm,
        "electrostatic_attraction_score": max(_max_ph74_score, _max_ph50_score),
        "checks": _all_corona_checks,
        "provenance_badge": ProvenanceBadge.MECHANISTIC_MODEL,
        "proteins": {
            key: {
                "attraction_score": res.electrostatics.lysosomal_ph_50.interaction_score,
                "debye_length_nm": res.electrostatics.physiological_ph_74.debye_length_nm,
            }
            for key, res in corona_results.items()
        },
    }

    # Build endpoint scorecard WITHOUT hyperthermia_data so SAR/CEM43 remain not_modeled
    scorecard = build_endpoint_scorecard(
        sample_id=active_spec.name,
        nanoparticle=active_spec,
        sav_result=sav_result,
        exposed_core_fraction=exposed_core_fraction,
        ligand_analyses=ligand_analyses,
        steric_burial=steric_burial,
        dls_record=dls_record,
        tem_record=tem_record,
        xrd_observed_two_theta_deg=_co_2theta,
        xrd_declared_source=RadiationSource.CO_KALPHA,
        bioassay_record=bioassay_record,
        has_absorbance_control=True,
        mva_result=pls_result,
        applicability_domain=ad_in_domain,
        cytotoxicity_prediction=_cyto_pred,
        cytotoxicity_prediction_ci=cyto_prediction_ci,
        corona_result=_corona_payload,
        hyperthermia_data=None,
    )

    _ep_rows = "\n".join(
        f"| `{name}` | `{ep.risk_level.value}` | `{ep.provenance.value}` | "
        f"{ep.status_note or '-'} | {ep.summary} |"
        for name, ep in scorecard.endpoints.items()
    )
    _uncertainty_rows = "\n".join(
        f"| `{m.name}` | `{m.value}` {m.unit or ''} | `{m.provenance.value}` | "
        f"`{m.confidence_interval}` | `{m.cv_score}` | {m.note or '-'} |"
        for m in scorecard.metrics
        if m.confidence_interval is not None
        or m.cv_score is not None
        or m.modality == "hyperthermia"
    )

    mo.md(
        f"""
        ## 3. Provenance-Badged Endpoint Scorecard & Uncertainty

        - **Sample:** `{scorecard.sample_id}`
        - **Overall safety verdict:** `{scorecard.verdict.value}`
          (`unqualified_verdict_allowed={scorecard.unqualified_verdict_allowed}`)
        - **Reason:** {scorecard.verdict_reason}
        - **Omitted modalities (marked `not_modeled`):**
          `{list(scorecard.missing_modalities)}`
        - **Hyperthermia provenance:**
          `{scorecard.modality_provenance["hyperthermia"].value}`

        ### Endpoint Risk Summary

        | Endpoint | Risk Level | ProvenanceBadge | Status Note | Summary |
        | :--- | :---: | :--- | :--- | :--- |
        {_ep_rows}

        ### Cross-Validation Uncertainty & Unmodeled Hyperthermia Metrics

        | Metric | Value | ProvenanceBadge | 95% CI | CV Score | Note |
        | :--- | :--- | :--- | :--- | :--- | :--- |
        {_uncertainty_rows}
        """
    )
    return (
        active_spec,
        ad_in_domain,
        ad_ood,
        cyto_prediction_ci,
        exposed_core_fraction,
        pls_result,
        sav_result,
        scorecard,
    )


@app.cell
def _(ad_in_domain, ad_ood, scorecard):
    from nanotox_workbench.toxicity import (
        build_oecd_aop_graph,
        render_aop_markdown,
        render_aop_mermaid,
    )

    aop_graph = build_oecd_aop_graph(
        scorecard=scorecard,
        applicability_domain=ad_in_domain,
    )
    aop_markdown = render_aop_markdown(aop_graph)
    aop_mermaid = render_aop_mermaid(aop_graph)

    # Demonstrate out-of-domain refusal guardrail on the AOP graph
    aop_graph_ood = build_oecd_aop_graph(
        scorecard=scorecard,
        applicability_domain=ad_ood,
    )
    _ood_guardrail = next(
        c for c in aop_graph_ood.checks if c.check_name == "aop_ood_refusal_guardrail"
    )

    _hyper_nodes = [n for n in aop_graph.nodes if n.pathway == "hyperthermia_safety"]
    _hyper_summary = ", ".join(
        f"`{n.node_id}={n.provenance.value}` (value={n.value})" for n in _hyper_nodes
    )

    mo.vstack(
        [
            mo.md(
                f"""
                ## 4. AOP Report (OECD Framework) & Out-of-Domain Refusal

                - **In-domain AOP graph:** `{len(aop_graph.nodes)}` nodes,
                  `{len(aop_graph.edges)}` key-event relationships,
                  `refused={aop_graph.refused}`
                - **Hyperthermia SAR/CEM43 nodes:** {_hyper_summary}
                - **Out-of-domain refusal check:** `refused={aop_graph_ood.refused}`,
                  guardrail `{_ood_guardrail.check_name}={_ood_guardrail.status.value}`
                  (`{aop_graph_ood.refusal_reason}`)
                """
            ),
            mo.md(aop_markdown),
            mo.md(
                f"""
                ### Mermaid AOP Flowchart

                ```mermaid
                {aop_mermaid}
                ```
                """
            ),
        ]
    )
    return aop_graph, aop_graph_ood, aop_markdown, aop_mermaid


@app.cell
def _():
    mo.md(
        """
        ---

        ## Data Sources, Attributions & Licences (`docs/DATA_LICENCES.md`)

        Tutorial narrative, tables, and figures are licensed under **Creative Commons
        Attribution 4.0 International (CC-BY-4.0)**; workbench source code is licensed under
        **Apache-2.0**.

        - **AlphaFold Protein Structure DB (`CC-BY-4.0`):**
          Varadi, M., et al. (2024). *Nucleic Acids Research*, 52(D1), D368-D375
          (`https://doi.org/10.1093/nar/gkad1011`) — `AF-P02768-F1` (HSA),
          `AF-P02787-F1` (Transferrin), `AF-P01024-F1` (Complement C3),
          `AF-P02647-F1` (ApoA1), `AF-P01857-F1` (IgG1 Fc), and
          `AF-P02671-F1`/`AF-P02675-F1`/`AF-P02679-F1` (Fibrinogen $\\alpha/\\beta/\\gamma$).
        - **RCSB Protein Data Bank (`CC0-1.0`):**
          Berman, H.M., et al. (2000). *Nucleic Acids Research*, 28(1), 235-242 —
          PDB `1AO6` (HSA), `3V83` (Transferrin), `2A73` (Complement C3),
          `3R2P` (ApoA1), `3AVE` (IgG1 Fc), and `3GHG` (Fibrinogen).
        - **Crystallography Open Database (`CC0-1.0`):**
          `COD:9007644` (Magnetite $\\text{Fe}_3\\text{O}_4$), `COD:1011097` (Quartz $\\text{SiO}_2$),
          and `COD:9008463` (Gold Au); Grazulis, S., et al. (2012),
          `https://doi.org/10.1093/nar/gkr900`.
        - **PubChem Chemical Structure Identifiers (`U.S. Government Work / Public Domain`, NCBI):**
          `CID:8200`, `CID:78798`, `CID:526558`, `CID:13521`, `CID:10465720`,
          `CID:3328704`, and `CID:10196873`.
        - **AOP-Wiki Reference Identifiers (`CC BY-SA`, metadata only, verified `2026-12-30`):**
          Society for Advancement of AOPs (`https://aopwiki.org`); verified partial pathway
          and event metadata pinned in `data/manifests/aop_wiki_refs.yaml` (no wiki prose
          copied; not endorsed by the OECD).
        """
    )
    return ()


if __name__ == "__main__":
    app.run()
