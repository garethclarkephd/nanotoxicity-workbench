"""Tutorial 02: Co K-alpha TXRD + DLS/TEM/XPS/FTIR/VSM fusion and leakage-safe MVA.

Interactive Marimo notebook demonstrating multimodal characterization QC fusion,
batch-grouped leakage-safe PLS, out-of-fold GBDT + SHAP attributions, Hotelling T2/Q
applicability-domain warnings, and a consolidated VerificationCheck audit table.

NOTE: The multimodal measurement table and MVA response matrix used in this notebook
are a deterministic, clearly labeled **synthetic offline teaching fixture**
(`data_origin=unit_test_synthetic`) anchored to verified `real_public` crystal and
benchmark nanoparticle references in `data/manifests/v01_sources.yaml`.

Code licence: Apache-2.0.
Tutorial narrative, figures, and attribution tables: CC-BY-4.0 (see docs/DATA_LICENCES.md).
"""

import marimo

app = marimo.App(
    width="medium",
    app_title="Tutorial 02: Co Ka TXRD + DLS/TEM/XPS/VSM Fusion & Leakage-Safe MVA",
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
            source_path = Path("tutorials/02_multimodal_txrd_mva.py").resolve()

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
                cell_data_list = [
                    internal_app.cell_manager.cell_data_at(cid) for cid in sorted_ids
                ]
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
        # Tutorial 02: Co K$\\alpha$ TXRD + DLS/TEM/XPS/VSM Fusion & Leakage-Safe MVA

        > **Synthetic Offline Fixture Notice:** All characterization measurement records
        > (`DLSZetaRecord`, `TEMRecord`, `XRDRecord`, `XPSRecord`, `FTIRRecord`,
        > `VSMRecord`, `BioassayRecord`) and the 36-row multimodal MVA matrix below are a
        > **synthetic offline teaching fixture** tagged `data_origin=unit_test_synthetic`
        > for reproducible offline demonstration. Crystallographic lattice references
        > (`COD:9007644`, `COD:1011097`, `COD:9008463`) and nanoparticle architectures
        > (`Fe3O4@SiO2@PEG-RGD`, `Fe3O4@Au@thiol-PEG-cRGDfK`) come from verified
        > `real_public` entries in `data/manifests/v01_sources.yaml`.

        This interactive Marimo walkthrough covers four stages:

        1. **Multimodal Characterization QC Fusion:** Co K$\\alpha$ TXRD Bragg guardrail
           (contrasted against misdeclared Cu K$\\alpha$), DLS vs. dry TEM delta,
           XPS Beer-Lambert shell attenuation, Fe 2p oxidation ratio, C 1s charge
           calibration, FTIR ligand binding shift, and VSM superparamagnetism +
           core-mass dilution (`SiO2` vs. dense `Au` shell).
        2. **Leakage-Safe GroupKFold PLS:** Replicate-group leakage audit contrasting
           a naive interleaved split (`FAIL`) against batch-grouped cross-validation
           with in-fold scaling, VIP scores, and group-preserving permutation testing.
        3. **Non-Linear GBDT + Out-of-Fold SHAP & Applicability-Domain Warnings:**
           TreeExplainer SHAP feature attributions across modalities and PCA Hotelling
           $T^2$ / Jackson-Mudholkar $Q$-residual out-of-domain warnings.
        4. **Consolidated `VerificationCheck` Audit Table:** Machine-readable pass/warn/fail
           ledger across every fused modality and statistical guardrail.
        """
    )
    return ()


@app.cell
def _():
    from nanotox_workbench.data_loader import load_manifest
    from nanotox_workbench.schemas.nanoparticle import (
        fe3o4_au_thiol_peg_fixture,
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

    sio2_spec = fe3o4_sio2_peg_rgd_fixture()
    au_spec = fe3o4_au_thiol_peg_fixture()

    for _spec in (sio2_spec, au_spec):
        _missing = [sid for sid in _spec.source_ids if sid not in manifest_by_id]
        if _missing:
            raise ValueError(f"Fixture {_spec.name} missing manifest IDs: {_missing}")

    fixture_selector = mo.ui.dropdown(
        options={
            "Fe3O4@SiO2@PEG-RGD (silica shell)": "SiO2",
            "Fe3O4@Au@thiol-PEG-cRGDfK (gold shell)": "Au",
        },
        value="Fe3O4@SiO2@PEG-RGD (silica shell)",
        label="Benchmark core-shell architecture",
    )
    c1s_drift_slider = mo.ui.slider(
        -0.8,
        0.8,
        step=0.05,
        value=0.05,
        label="Synthetic XPS C 1s charging drift (eV from 284.8 eV)",
    )
    n_components_slider = mo.ui.slider(
        1,
        4,
        step=1,
        value=2,
        label="PLS latent variables (n_components)",
    )

    mo.vstack(
        [
            mo.md(
                f"""
                ## 1. Fixture & Synthetic QC Controls

                **Manifest loaded:** `{_manifest_path.as_posix()}` ({len(manifest.sources)}
                `real_public` entries) · **Dual benchmarks:** `{sio2_spec.name}` and
                `{au_spec.name}`
                """
            ),
            fixture_selector,
            c1s_drift_slider,
            n_components_slider,
        ]
    )
    return (
        DataOrigin,
        au_spec,
        c1s_drift_slider,
        fixture_selector,
        manifest,
        manifest_by_id,
        n_components_slider,
        sio2_spec,
    )


@app.cell
def _(DataOrigin, au_spec, c1s_drift_slider, fixture_selector, sio2_spec):
    import math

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
    from nanotox_workbench.schemas.characterization import (
        XRD_WAVELENGTH_ANGSTROM,
        AssayType,
        BioassayRecord,
        DLSAnalysisMethod,
        DLSZetaRecord,
        DoseMetric,
        RadiationSource,
        TEMRecord,
        XRDRecord,
    )
    from nanotox_workbench.schemas.magnetometry import MassNormalizationBasis, VSMRecord
    from nanotox_workbench.schemas.surface_spectroscopy import (
        C1S_ADVENTITIOUS_REFERENCE_EV,
        FTIRMode,
        FTIRRecord,
        XPSRecord,
    )

    shell_choice = str(fixture_selector.value)
    active_spec = sio2_spec if shell_choice == "SiO2" else au_spec
    _shell_layer = active_spec.layers[0]
    _core_diameter_nm = 2.0 * active_spec.core.radius_nm
    _shell_thickness_nm = _shell_layer.thickness_nm

    # Co K-alpha TXRD (1.78897 A) for Fe3O4 (311) from COD:9007644
    txrd_record = XRDRecord(
        radiation_source=RadiationSource.CO_KALPHA,
        two_theta_min_deg=20.0,
        two_theta_max_deg=80.0,
        step_size_deg=0.02,
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )
    fe3o4_311_co_2theta = bragg_two_theta_deg(
        MAGNETITE_FE3O4_311_D_ANGSTROM,
        XRD_WAVELENGTH_ANGSTROM[RadiationSource.CO_KALPHA],
    )
    txrd_co_check = check_xrd_wavelength_consistency(
        fe3o4_311_co_2theta,
        RadiationSource.CO_KALPHA,
    )
    txrd_cu_mismatch_check = check_xrd_wavelength_consistency(
        fe3o4_311_co_2theta,
        RadiationSource.CU_KALPHA,
    )

    # Synthetic DLS + TEM pair anchored to active core-shell geometry
    _dry_total_nm = _core_diameter_nm + 2.0 * _shell_thickness_nm
    dls_record = DLSZetaRecord(
        solvent="PBS",
        viscosity_mPa_s=0.89,
        refractive_index=1.333,
        temperature_C=25.0,
        pH=7.4,
        ionic_strength_mM=150.0,
        scattering_angle_deg=173.0,
        analysis_method=DLSAnalysisMethod.CUMULANT,
        Dh_nm=_dry_total_nm + 6.0,
        PDI=0.16,
        zeta_mV=-18.5 if shell_choice == "SiO2" else -22.0,
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )
    tem_record = TEMRecord(
        accelerating_voltage_kV=200.0,
        pixel_calibration_nm_per_px=0.25,
        stained=False,
        n_particles_counted=180,
        d_TEM_nm=_core_diameter_nm,
        shell_thickness_nm=_shell_thickness_nm,
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )
    dls_tem_check = check_dls_vs_tem_delta(dls_record, tem_record)

    # Synthetic XPS + FTIR records (Beer-Lambert attenuation + Fe 2p + C 1s + ATR-FTIR)
    _imfp_nm = 2.0
    _expected_ratio = math.exp(-_shell_thickness_nm / _imfp_nm)
    xps_record = XPSRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        pass_energy_eV=20.0,
        sampling_depth_nm=3.0 * _imfp_nm,
        imfp_nm=_imfp_nm,
        c1s_observed_eV=C1S_ADVENTITIOUS_REFERENCE_EV + float(c1s_drift_slider.value),
        core_peak_area=100.0 * _expected_ratio * 1.03,
        core_reference_peak_area=100.0,
        fe2_peak_area=48.0,
        fe3_peak_area=100.0,
    )
    xps_atten_check = check_xps_shell_attenuation(xps_record, _shell_thickness_nm)
    xps_fe_check = check_xps_fe_oxidation_ratio(xps_record)
    xps_c1s_check = check_xps_c1s_calibration(xps_record)

    ftir_record = FTIRRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        mode=FTIRMode.ATR,
        wavenumber_min_cm1=400.0,
        wavenumber_max_cm1=4000.0,
        resolution_cm1=4.0,
        n_scans=64,
        atr_crystal="diamond",
        ligand_name="mPEG8-OH / APTES" if shell_choice == "SiO2" else "HS-PEG4-OH / c(RGDfK)",
        band_assignment="C-O-C / Si-O-Si stretch" if shell_choice == "SiO2" else "C-S / amide I",
        free_ligand_band_cm1=1110.0 if shell_choice == "SiO2" else 1665.0,
        bound_ligand_band_cm1=1088.0 if shell_choice == "SiO2" else 1642.0,
        free_ligand_reference_mode=FTIRMode.ATR,
    )
    ftir_check = check_ftir_ligand_binding(ftir_record)

    # Synthetic VSM record illustrating shell mass dilution (SiO2 vs dense Au)
    w_core = core_mass_fraction(
        _core_diameter_nm,
        _shell_thickness_nm,
        ShellMaterial(shell_choice),
    )
    _ms_total_expected = w_core * 92.0
    vsm_record = VSMRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        temperature_K=300.0,
        max_field_T=2.0,
        mass_normalization_basis=MassNormalizationBasis.TOTAL_NP_MASS,
        Ms_emu_per_g=round(0.92 * _ms_total_expected, 2),
        Mr_emu_per_g=round(0.015 * _ms_total_expected, 2),
        Hc_Oe=6.5,
    )
    vsm_hysteresis = analyze_vsm_hysteresis(vsm_record)
    vsm_dilution_check = check_vsm_core_mass_dilution(
        vsm_record,
        core_diameter_nm=_core_diameter_nm,
        shell_thickness_nm=_shell_thickness_nm,
        shell_material=ShellMaterial(shell_choice),
    )
    # Contrast: mislabeling undiluted core Ms (88 emu/g) as total_np_mass
    _vsm_mislabelled = VSMRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        temperature_K=300.0,
        max_field_T=2.0,
        mass_normalization_basis=MassNormalizationBasis.TOTAL_NP_MASS,
        Ms_emu_per_g=88.0,
        Mr_emu_per_g=1.2,
        Hc_Oe=6.5,
    )
    vsm_mislabel_check = check_vsm_core_mass_dilution(
        _vsm_mislabelled,
        core_diameter_nm=_core_diameter_nm,
        shell_thickness_nm=_shell_thickness_nm,
        shell_material=ShellMaterial(shell_choice),
    )

    bioassay_record = BioassayRecord(
        cell_line="A549",
        serum_percent=10.0,
        assay_type=AssayType.MTT,
        dose_metric=DoseMetric.SURFACE_AREA,
        exposure_time_h=24.0,
        replicate_group_id=f"synthetic_{shell_choice.lower()}_batch_01",
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )
    bioassay_check = check_bioassay_interference(
        bioassay_record,
        has_absorbance_control=True,
    )

    qc_checks = (
        txrd_co_check,
        txrd_cu_mismatch_check,
        dls_tem_check,
        xps_atten_check,
        xps_fe_check,
        xps_c1s_check,
        ftir_check,
        vsm_hysteresis.check,
        vsm_dilution_check,
        vsm_mislabel_check,
        bioassay_check,
    )

    mo.md(
        f"""
        ## 2. Multimodal Characterization QC (`{active_spec.name}`, Synthetic Offline Fixture)

        - **Co K$\\alpha$ TXRD (`{txrd_record.wavelength_angstrom:.5f}` $\\text{{\\AA}}$):**
          Fe$_3$O$_4$ (311) Bragg peak at `{fe3o4_311_co_2theta:.2f} deg` 2$\\theta$
          passes Co K$\\alpha$ (`{txrd_co_check.status.value}`) and immediately catches
          a misdeclared Cu K$\\alpha$ source (`{txrd_cu_mismatch_check.status.value}`).
        - **DLS vs. TEM:** $D_h = {dls_record.Dh_nm:.1f}$ nm vs. dry core+shell
          `{_dry_total_nm:.1f}` nm (`{dls_tem_check.status.value}`).
        - **XPS & FTIR:** Shell attenuation (`{xps_atten_check.status.value}`),
          Fe$^{{2+}}$/Fe$^{{3+}}$ ratio (`{xps_fe_check.status.value}`),
          C 1s calibration (`{xps_c1s_check.status.value}`),
          ATR-FTIR ligand binding (`{ftir_check.status.value}`).
        - **VSM Magnetometry (`w_core = {w_core:.4f}` for `{shell_choice}` shell):**
          $M_s = {vsm_record.Ms_emu_per_g:.2f}$ emu/g total NP mass,
          $M_r/M_s = {vsm_hysteresis.remanence_ratio:.4f}$
          (`superparamagnetic={vsm_hysteresis.superparamagnetic}`), dilution check
          `{vsm_dilution_check.status.value}`; mislabelled undiluted core $M_s$ triggers
          `{vsm_mislabel_check.status.value}`.
        """
    )
    return (
        active_spec,
        bioassay_check,
        dls_record,
        dls_tem_check,
        fe3o4_311_co_2theta,
        ftir_check,
        qc_checks,
        shell_choice,
        tem_record,
        txrd_co_check,
        txrd_cu_mismatch_check,
        vsm_dilution_check,
        vsm_hysteresis,
        vsm_mislabel_check,
        vsm_record,
        w_core,
        xps_atten_check,
        xps_c1s_check,
        xps_fe_check,
    )


@app.cell
def _(n_components_slider):
    import numpy as np

    from nanotox_workbench.mva import (
        audit_replicate_leakage,
        evaluate_applicability_domain,
        fit_gbdt_with_shap,
        fit_leakage_safe_pls,
    )

    # Deterministic synthetic offline multimodal fusion dataset (12 batches x 3 replicates = 36).
    # Clearly labeled synthetic; never mixed with real experimental cohorts.
    _rng = np.random.default_rng(2026)
    mva_feature_names = (
        "txrd_d311_angstrom",
        "dls_dh_nm",
        "dls_zeta_mv",
        "tem_shell_nm",
        "xps_fe2_fe3_ratio",
        "xps_t_atten_nm",
        "vsm_ms_total_emu_g",
        "vsm_mr_ms_ratio",
    )

    _n_batches = 12
    _n_reps = 3
    _rows: list[list[float]] = []
    _targets: list[float] = []
    _groups: list[str] = []
    _sample_ids: list[str] = []

    for _b in range(_n_batches):
        _batch_id = f"synthetic_batch_{_b + 1:02d}"
        _shell_nm = 2.0 + 0.35 * _b
        _d311 = 2.531 + 0.002 * (_b % 3 - 1)
        _dh = 12.0 + 2.0 * _shell_nm + 4.5 + 0.4 * (_b % 4)
        _zeta = -28.0 + 1.8 * _b
        _fe_ratio = 0.50 - 0.015 * (_b % 5)
        _t_xps = _shell_nm * (0.94 + 0.02 * (_b % 3))
        _ms_total = 48.0 - 2.3 * _shell_nm
        _mr_ms = 0.012 + 0.003 * (_b % 4)

        # Synthetic oxidative-stress index driven primarily by thin shell, low |zeta|, and Fe2+/Fe3+
        _batch_signal = (
            1.25
            + 0.42 * max(0.0, 5.5 - _shell_nm)
            + 0.06 * (_zeta + 25.0)
            + 1.8 * abs(0.50 - _fe_ratio)
            + 0.015 * (_dh - 22.0)
            + 0.01 * _ms_total
        )

        for _r in range(_n_reps):
            _noise = _rng.normal(0.0, 1.0, size=len(mva_feature_names))
            _row = [
                _d311 + 0.0005 * float(_noise[0]),
                _dh + 0.35 * float(_noise[1]),
                _zeta + 0.6 * float(_noise[2]),
                _shell_nm + 0.08 * float(_noise[3]),
                _fe_ratio + 0.006 * float(_noise[4]),
                _t_xps + 0.08 * float(_noise[5]),
                _ms_total + 0.45 * float(_noise[6]),
                max(0.002, _mr_ms + 0.001 * float(_noise[7])),
            ]
            _y_val = _batch_signal + float(_rng.normal(0.0, 0.08))
            _rows.append(_row)
            _targets.append(_y_val)
            _groups.append(_batch_id)
            _sample_ids.append(f"{_batch_id}_rep{_r + 1}")

    x_fused = np.asarray(_rows, dtype=float)
    y_synthetic_ros = np.asarray(_targets, dtype=float)

    # Audit 1: Deliberate leaky split (replicates from the same batch cross train/test)
    leaky_split_check = audit_replicate_leakage(
        _sample_ids,
        _groups,
        train_indices=[i for i in range(len(_sample_ids)) if i % 3 != 2],
        test_indices=[i for i in range(len(_sample_ids)) if i % 3 == 2],
    )
    # Audit 2: Batch-disjoint split (last 3 batches held out)
    safe_split_check = audit_replicate_leakage(
        _sample_ids,
        _groups,
        train_indices=list(range(27)),
        test_indices=list(range(27, 36)),
    )

    pls_result = fit_leakage_safe_pls(
        x_fused,
        y_synthetic_ros,
        _groups,
        n_components=int(n_components_slider.value),
        n_splits=4,
        n_permutations=20,
        seed=42,
        feature_names=mva_feature_names,
        sample_ids=_sample_ids,
    )

    shap_result = fit_gbdt_with_shap(
        x_fused,
        y_synthetic_ros,
        _groups,
        n_splits=4,
        n_estimators=30,
        max_depth=3,
        seed=42,
        feature_names=mva_feature_names,
        sample_ids=_sample_ids,
    )

    # Applicability Domain: held-out interior batch query vs. extreme OOD query
    _x_cal = np.vstack([x_fused[:15], x_fused[18:]])
    _x_query_in = x_fused[15:18]
    _x_query_ood = np.array(
        [[2.95, 145.0, +38.0, 0.2, 0.05, 0.1, 95.0, 0.65]],
        dtype=float,
    )
    ad_in_domain = evaluate_applicability_domain(
        _x_cal,
        _x_query_in,
        n_components=4,
        alpha=0.05,
    )
    ad_ood_warning = evaluate_applicability_domain(
        _x_cal,
        _x_query_ood,
        n_components=4,
        alpha=0.05,
    )

    _vip_rows = "\n".join(
        f"| `{name}` | `{pls_result.vip_scores[name]:.3f}` | "
        f"`{shap_result.shap_mean_abs[name]:.4f}` |"
        for name in sorted(
            mva_feature_names,
            key=lambda feat: shap_result.shap_mean_abs[feat],
            reverse=True,
        )
    )

    mo.md(
        f"""
        ## 3. Leakage-Safe PLS, Out-of-Fold SHAP & Applicability-Domain Warnings

        **Synthetic offline cohort:** `{len(_sample_ids)}` observations across `{_n_batches}`
        synthetic synthesis batches (`{_n_reps}` technical replicates per batch;
        `data_origin=unit_test_synthetic`). All splits and scaling are grouped by batch ID.

        - **Deliberate leaky replicate split:** `{leaky_split_check.status.value}` —
          `{leaky_split_check.measured_vs_threshold}`
        - **Batch-disjoint split:** `{safe_split_check.status.value}` —
          `{safe_split_check.measured_vs_threshold}`
        - **GroupKFold PLS ({pls_result.n_components} LVs, 4 folds, in-fold scaling):**
          $Q^2 = {pls_result.q2:.3f}$, CV-RMSE = `{pls_result.cv_rmse:.3f}`,
          permutation $p = {pls_result.permutation_p_value:.3f}`
        - **GroupKFold GBDT + TreeExplainer SHAP:**
          CV $R^2 = {shap_result.cv_r2:.3f}$, CV-RMSE = `{shap_result.cv_rmse:.3f}`
        - **Applicability Domain (in-domain batch):** `{ad_in_domain.check.status.value}`
          (`provenance={ad_in_domain.provenance.value}`,
          `{ad_in_domain.check.measured_vs_threshold}`)
        - **Applicability Domain (OOD query warning):** `{ad_ood_warning.check.status.value}`
          (`provenance={ad_ood_warning.provenance.value}`,
          `{ad_ood_warning.check.measured_vs_threshold}`)

        ### Multimodal Feature Importance (PLS VIP vs. Out-of-Fold Mean `|SHAP|`)

        | Modality Feature | PLS VIP Score | Mean `|SHAP|` (OOF) |
        | :--- | ---: | ---: |
        {_vip_rows}
        """
    )
    return (
        ad_in_domain,
        ad_ood_warning,
        leaky_split_check,
        mva_feature_names,
        pls_result,
        safe_split_check,
        shap_result,
        x_fused,
        y_synthetic_ros,
    )


@app.cell
def _(
    ad_in_domain,
    ad_ood_warning,
    leaky_split_check,
    pls_result,
    qc_checks,
    safe_split_check,
    shap_result,
):
    verification_checks = (
        *qc_checks,
        leaky_split_check,
        safe_split_check,
        *pls_result.checks,
        *shap_result.checks,
        ad_in_domain.check,
        ad_ood_warning.check,
    )

    _rows = "\n".join(
        f"| `{chk.check_name}` | `{chk.status.value}` | {chk.trigger_condition} | "
        f"`{chk.measured_vs_threshold}` |"
        for chk in verification_checks
    )

    mo.md(
        f"""
        ## 4. Consolidated `VerificationCheck` Audit Table

        Total deterministic checks recorded: `{len(verification_checks)}`
        (`pass={sum(c.status.value == "pass" for c in verification_checks)}`,
        `warn={sum(c.status.value == "warn" for c in verification_checks)}`,
        `fail={sum(c.status.value == "fail" for c in verification_checks)}`).
        Notice that deliberate negative-control checks (misdeclared Cu K$\\alpha$ source,
        mislabelled undiluted VSM $M_s$, leaky replicate split, and out-of-domain query)
        explicitly report `fail` to demonstrate guardrail enforcement.

        | Check Name | Status | Trigger Condition | Measured vs. Threshold |
        | :--- | :---: | :--- | :--- |
        {_rows}
        """
    )
    return (verification_checks,)


@app.cell
def _():
    mo.md(
        """
        ---

        ## Data Sources, Synthetic-Fixture Disclosure & Licences (`docs/DATA_LICENCES.md`)

        This tutorial's narrative, tables, and documentation are licensed under
        **Creative Commons Attribution 4.0 International (CC-BY-4.0)**; workbench source
        code is licensed under **Apache-2.0**.

        - **Synthetic Offline Teaching Data (`data_origin: unit_test_synthetic`):**
          The multimodal measurement records and 36-row batch-grouped MVA matrix in this
          notebook are deterministically generated synthetic offline fixtures designed to
          exercise multimodal fusion and guardrails without network access.
        - **Crystallography Open Database (`CC0-1.0`):**
          Grazulis, S., et al. (2012). *Nucleic Acids Research*, 40(D1), D420-D427
          (`https://doi.org/10.1093/nar/gkr900`).
          - `COD:9007644` — Magnetite ($\\text{Fe}_3\\text{O}_4$, $a = 8.3941\\ \\text{\\AA}$):
            Fleet, M.E. (1981). *Acta Crystallographica Section B*, 37, 917-920.
          - `COD:1011097` — Low Quartz ($\\alpha\\text{-SiO}_2$):
            Wei, P.H. (1935). *Zeitschrift fur Kristallographie*, 92, 355-362.
          - `COD:9008463` — Gold (Au, fcc, $a = 4.0783\\ \\text{\\AA}$):
            Wyckoff, R.W.G. (1963). *Crystal Structures*, 2nd ed., Vol. 1.
        - **PubChem Chemical Structure Identifiers (`U.S. Government Work / Public Domain`, NCBI):**
          `CID:13521` (`APTES`), `CID:526558` (`mPEG8-OH`), `CID:3328704` (linear `RGD`),
          `CID:10465720` (`HS-PEG4-OH`), and `CID:10196873` (`c(RGDfK)`).
        """
    )
    return ()


if __name__ == "__main__":
    app.run()
