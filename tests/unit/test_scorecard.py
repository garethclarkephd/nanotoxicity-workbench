# new-file: toxicity module has no existing tests
"""Unit tests for the provenance-badged nanotoxicity endpoint scorecard."""

import numpy as np
import pytest
from pydantic import ValidationError

from nanotox_workbench.mva import evaluate_applicability_domain, fit_leakage_safe_pls
from nanotox_workbench.schemas.characterization import (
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
    CoreDistribution,
    DistributionKind,
    LayerSpec,
    LigandSpec,
    NanoparticleSpec,
)
from nanotox_workbench.schemas.verification import (
    CheckStatus,
    DataOrigin,
    ProvenanceBadge,
    VerificationCheck,
)
from nanotox_workbench.toxicity import (
    EndpointScorecard,
    RiskLevel,
    SafetyVerdict,
    ScorecardMetric,
    build_endpoint_scorecard,
)


def _synthetic_np() -> NanoparticleSpec:
    return NanoparticleSpec(
        name="synthetic-core-shell-np",
        core_material="SyntheticOxide",
        core_density_g_cm3=5.0,
        core=CoreDistribution(
            distribution=DistributionKind.LOGNORMAL,
            radius_nm=5.0,
            sigma_ln=0.2,
            min_radius_nm=2.0,
            max_radius_nm=12.0,
        ),
        layers=(
            LayerSpec(
                material="SyntheticSilica",
                density_g_cm3=2.1,
                thickness_nm=3.0,
                thickness_sd_nm=0.3,
                porosity=0.05,
                eccentricity_offset_nm=(0.2, 0.0, 0.0),
                coverage_fraction=0.95,
                data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
            ),
        ),
        ligands=(
            LigandSpec(
                name="synthetic-spacer",
                smiles="COCCOCCOCCO",
                mw_da=164.2,
                anchor_type=AnchorType.COVALENT_CONJUGATE,
                grafting_density_per_nm2=1.5,
            ),
            LigandSpec(
                name="synthetic-headgroup",
                smiles="NCC(=O)O",
                mw_da=75.07,
                anchor_type=AnchorType.AMINE,
                grafting_density_per_nm2=0.2,
            ),
        ),
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )


def _synthetic_dls() -> DLSZetaRecord:
    return DLSZetaRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        solvent="PBS",
        viscosity_mPa_s=0.89,
        refractive_index=1.333,
        temperature_C=25.0,
        pH=7.4,
        ionic_strength_mM=150.0,
        scattering_angle_deg=173.0,
        analysis_method=DLSAnalysisMethod.CUMULANT,
        Dh_nm=20.0,
        PDI=0.14,
        zeta_mV=-32.0,
    )


def _synthetic_tem() -> TEMRecord:
    return TEMRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        accelerating_voltage_kV=200.0,
        pixel_calibration_nm_per_px=0.25,
        stained=False,
        n_particles_counted=150,
        d_TEM_nm=10.0,
        shell_thickness_nm=3.0,
    )


def _synthetic_bioassay() -> BioassayRecord:
    return BioassayRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        cell_line="SyntheticCell-A",
        serum_percent=10.0,
        assay_type=AssayType.MTT,
        dose_metric=DoseMetric.SURFACE_AREA,
        exposure_time_h=24.0,
        replicate_group_id="batch-01",
    )


def _synthetic_calibration_matrix(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(loc=0.0, scale=1.0, size=(30, 4))
    base[:, 3] = 0.7 * base[:, 0] - 0.5 * base[:, 1] + rng.normal(0.0, 0.1, size=30)
    return base


def test_ood_ad_result_refuses_unqualified_verdict() -> None:
    """An OOD applicability-domain flag must block an unqualified safety verdict."""
    x_train = _synthetic_calibration_matrix(seed=1)
    x_ood = np.array([[25.0, -20.0, 18.0, -30.0]])
    ad_result = evaluate_applicability_domain(x_train, x_ood, n_components=2, alpha=0.05)
    assert ad_result.check.status is CheckStatus.FAIL
    assert ad_result.n_ood == 1

    scorecard = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        dls_record=_synthetic_dls(),
        tem_record=_synthetic_tem(),
        applicability_domain=ad_result,
        cytotoxicity_prediction=180.0,
        corona_result={"debye_length_nm": 0.78, "binding_risk": 0.2, "unfolding_risk": 0.15},
    )

    assert isinstance(scorecard, EndpointScorecard)
    assert scorecard.verdict is SafetyVerdict.REFUSED
    assert scorecard.unqualified_verdict_allowed is False
    assert len(scorecard.refusal_reasons) >= 1
    assert "domain" in scorecard.verdict_reason.lower()
    assert scorecard.modality_provenance["mva_ad"] is ProvenanceBadge.OUT_OF_DOMAIN

    cyto = scorecard.endpoints["cytotoxicity"]
    assert cyto.provenance is ProvenanceBadge.OUT_OF_DOMAIN
    assert cyto.risk_level is RiskLevel.OUT_OF_DOMAIN
    pred_metrics = [m for m in cyto.metrics if m.name == "cytotoxicity_predicted"]
    assert len(pred_metrics) == 1
    assert pred_metrics[0].provenance is ProvenanceBadge.OUT_OF_DOMAIN
    assert any(c.status is CheckStatus.FAIL for c in scorecard.checks)


def test_ood_ad_check_or_raw_arrays_refuse_verdict() -> None:
    """Both a raw FAIL AD check and raw OOD arrays passed directly must refuse verdict."""
    ood_check = VerificationCheck(
        check_name="applicability_domain_hotelling_t2",
        status=CheckStatus.FAIL,
        mechanism="PCA Hotelling T2 and Q-residual test",
        trigger_condition="FAIL if any query sample exceeds T2_limit or Q_limit",
        scientific_rationale="Out-of-domain extrapolation invalidates ML toxicity estimates.",
        measured_vs_threshold="n_ood=1/1, max_T2=42.0 (limit 9.5)",
    )
    sc_from_check = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        qc_checks=[ood_check],
        cytotoxicity_prediction=250.0,
    )
    assert sc_from_check.verdict is SafetyVerdict.REFUSED
    assert sc_from_check.unqualified_verdict_allowed is False

    x_train = _synthetic_calibration_matrix(seed=2)
    x_ood = np.array([[30.0, 30.0, -25.0, 40.0]])
    sc_from_arrays = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        ad_calibration_x=x_train,
        ad_query_x=x_ood,
    )
    assert sc_from_arrays.verdict is SafetyVerdict.REFUSED
    assert sc_from_arrays.unqualified_verdict_allowed is False
    assert sc_from_arrays.modality_provenance["mva_ad"] is ProvenanceBadge.OUT_OF_DOMAIN


def test_missing_corona_modality_reported_as_not_modeled_not_zero() -> None:
    """Absent corona results must be reported as NOT_MODELED with value=None, never zero."""
    x_train = _synthetic_calibration_matrix(seed=3)
    x_in = np.mean(x_train, axis=0, keepdims=True)
    ad_ok = evaluate_applicability_domain(x_train, x_in, n_components=2, alpha=0.05)
    assert ad_ok.check.status is CheckStatus.PASS

    for missing_corona in (None, {}):
        scorecard = build_endpoint_scorecard(
            nanoparticle=_synthetic_np(),
            dls_record=_synthetic_dls(),
            tem_record=_synthetic_tem(),
            applicability_domain=ad_ok,
            corona_result=missing_corona,
        )

        assert scorecard.verdict is not SafetyVerdict.REFUSED
        assert scorecard.modality_provenance["corona"] is ProvenanceBadge.NOT_MODELED
        assert "corona" in scorecard.missing_modalities

        corona_ep = scorecard.endpoints["corona_immune_activation"]
        assert corona_ep.provenance is ProvenanceBadge.NOT_MODELED
        assert corona_ep.risk_level is RiskLevel.NOT_MODELED
        assert len(corona_ep.metrics) >= 1
        for metric in corona_ep.metrics:
            assert metric.provenance is ProvenanceBadge.NOT_MODELED
            assert metric.value is None
            assert metric.value != 0
            assert metric.value != 0.0


def test_missing_hyperthermia_modality_reported_as_not_modeled_not_zero() -> None:
    """Absent hyperthermia data must report NOT_MODELED and requires_hyperthermia_data."""
    scorecard = build_endpoint_scorecard(nanoparticle=_synthetic_np())
    hyp = scorecard.endpoints["hyperthermia_safety"]
    assert hyp.provenance is ProvenanceBadge.NOT_MODELED
    assert hyp.risk_level is RiskLevel.NOT_MODELED
    assert hyp.status_note == "requires_hyperthermia_data"
    assert len(hyp.metrics) >= 2
    for metric in hyp.metrics:
        assert metric.provenance is ProvenanceBadge.NOT_MODELED
        assert metric.value is None


def test_every_metric_carries_valid_provenance_badge() -> None:
    """Full multimodal synthetic aggregation assigns an explicit ProvenanceBadge to every metric."""
    rng = np.random.default_rng(11)
    n_groups = 6
    n_rep = 3
    x_mat = rng.normal(size=(n_groups * n_rep, 4))
    groups = [f"grp-{g}" for g in range(n_groups) for _ in range(n_rep)]
    y_vec = 2.0 * x_mat[:, 0] - 1.5 * x_mat[:, 1] + rng.normal(0.0, 0.1, size=n_groups * n_rep)

    pls = fit_leakage_safe_pls(x_mat, y_vec, groups, n_components=2, n_splits=3, n_permutations=10)
    ad_ok = evaluate_applicability_domain(x_mat, np.zeros((1, 4)), n_components=2, alpha=0.05)

    scorecard = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        dls_record=_synthetic_dls(),
        tem_record=_synthetic_tem(),
        xrd_observed_two_theta_deg=41.36,
        xrd_declared_source=RadiationSource.CO_KALPHA,
        bioassay_record=_synthetic_bioassay(),
        has_absorbance_control=True,
        mva_result=pls,
        applicability_domain=ad_ok,
        cytotoxicity_prediction=140.0,
        cytotoxicity_prediction_ci=(110.0, 170.0),
        corona_result={
            "debye_length_nm": 0.78,
            "binding_risk": 0.25,
            "unfolding_risk": 0.18,
            "complement_activation_risk": 0.12,
        },
    )

    assert scorecard.verdict is not SafetyVerdict.REFUSED
    assert scorecard.unqualified_verdict_allowed is True
    assert len(scorecard.metrics) > 0

    for metric in scorecard.metrics:
        assert isinstance(metric.provenance, ProvenanceBadge)

    by_name = {m.name: m for m in scorecard.metrics}
    assert by_name["sa_to_volume_per_nm"].provenance is ProvenanceBadge.MECHANISTIC_MODEL
    assert by_name["exposed_core_fraction"].provenance is ProvenanceBadge.MECHANISTIC_MODEL
    assert by_name["flory_regime"].provenance is ProvenanceBadge.MECHANISTIC_MODEL
    assert by_name["steric_burial_ratio"].provenance is ProvenanceBadge.MECHANISTIC_MODEL
    assert by_name["hydrodynamic_diameter_nm"].provenance is ProvenanceBadge.MEASURED
    assert by_name["zeta_potential_mv"].provenance is ProvenanceBadge.MEASURED
    assert by_name["mva_cv_q2"].provenance is ProvenanceBadge.CALIBRATED_ML
    assert by_name["cytotoxicity_predicted"].provenance is ProvenanceBadge.CALIBRATED_ML
    assert by_name["debye_length_nm"].provenance is ProvenanceBadge.MECHANISTIC_MODEL
    assert by_name["corona_binding_risk"].provenance is ProvenanceBadge.MECHANISTIC_MODEL
    assert by_name["hyperthermia_sar_w_per_g"].provenance is ProvenanceBadge.NOT_MODELED

    serialized = scorecard.model_dump(mode="json")
    assert serialized["verdict"] == scorecard.verdict.value
    assert len(serialized["metrics"]) == len(scorecard.metrics)


def test_not_modeled_metric_rejects_numeric_zero_value() -> None:
    """Schema validation must prevent NOT_MODELED metrics from holding silent zeros."""
    with pytest.raises(ValidationError, match="value must be None"):
        ScorecardMetric(
            name="corona_binding_risk",
            value=0.0,
            unit="score",
            provenance=ProvenanceBadge.NOT_MODELED,
            modality="corona",
            endpoint="corona_immune_activation",
        )


def test_replicate_leakage_and_xrd_mismatch_refuse_verdict() -> None:
    """Replicate leakage FAIL or Co/Cu XRD wavelength mismatch FAIL must refuse verdict."""
    sc_leak = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        leakage_audit_inputs={
            "sample_ids": ["s0", "s1", "s2", "s3"],
            "replicate_group_ids": ["g1", "g1", "g2", "g2"],
            "train_indices": [0, 2],
            "test_indices": [1, 3],
        },
    )
    assert sc_leak.verdict is SafetyVerdict.REFUSED
    assert sc_leak.unqualified_verdict_allowed is False
    assert any(
        c.check_name == "mva_group_split_audit" and c.status is CheckStatus.FAIL
        for c in sc_leak.checks
    )

    sc_xrd = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        xrd_observed_two_theta_deg=35.44,
        xrd_declared_source=RadiationSource.CO_KALPHA,
    )
    assert sc_xrd.verdict is SafetyVerdict.REFUSED
    assert sc_xrd.unqualified_verdict_allowed is False
    assert any(
        c.check_name == "xrd_wavelength_consistency" and c.status is CheckStatus.FAIL
        for c in sc_xrd.checks
    )


def test_empty_scorecard_returns_insufficient_data_without_silent_zeros() -> None:
    """Providing no modalities must return INSUFFICIENT_DATA and zero silent numeric values."""
    scorecard = build_endpoint_scorecard()
    assert scorecard.verdict is SafetyVerdict.INSUFFICIENT_DATA
    assert scorecard.unqualified_verdict_allowed is False
    assert len(scorecard.metrics) > 0
    for metric in scorecard.metrics:
        assert metric.provenance is ProvenanceBadge.NOT_MODELED
        assert metric.value is None


def test_partial_corona_dict_keeps_absent_metrics_not_modeled() -> None:
    """A partial corona dict models provided fields and leaves absent ones NOT_MODELED."""
    scorecard = build_endpoint_scorecard(
        corona_result={"debye_length_nm": 0.78, "binding_risk": 0.65},
    )
    by_name = {m.name: m for m in scorecard.endpoints["corona_immune_activation"].metrics}
    assert by_name["debye_length_nm"].value == pytest.approx(0.78)
    assert by_name["debye_length_nm"].provenance is ProvenanceBadge.MECHANISTIC_MODEL
    assert by_name["corona_binding_risk"].value == pytest.approx(0.65)
    assert by_name["corona_binding_risk"].provenance is ProvenanceBadge.MECHANISTIC_MODEL
    assert by_name["corona_unfolding_risk"].value is None
    assert by_name["corona_unfolding_risk"].provenance is ProvenanceBadge.NOT_MODELED


@pytest.mark.parametrize(
    ("score_kt", "expected_risk"),
    [
        (-3.13, RiskLevel.LOW),
        (0.75, RiskLevel.LOW),
        (1.0, RiskLevel.MODERATE),
        (1.5, RiskLevel.MODERATE),
        (2.0, RiskLevel.HIGH),
    ],
)
def test_corona_electrostatic_kt_uses_kt_unit_and_thresholds(
    score_kt: float,
    expected_risk: RiskLevel,
) -> None:
    """Signed k_B T electrostatic scores keep unit='k_B T' and align with 1.0 k_B T warning."""
    scorecard = build_endpoint_scorecard(
        corona_result={
            "debye_length_nm": 0.78,
            "electrostatic_attraction_score": score_kt,
        },
    )
    ep = scorecard.endpoints["corona_immune_activation"]
    by_name = {m.name: m for m in ep.metrics}
    assert by_name["corona_binding_risk"].value == pytest.approx(score_kt)
    assert by_name["corona_binding_risk"].unit == "k_B T"
    assert by_name["corona_binding_risk"].provenance is ProvenanceBadge.MECHANISTIC_MODEL
    assert ep.risk_level is expected_risk
    assert by_name["corona_unfolding_risk"].value is None
    assert by_name["corona_unfolding_risk"].provenance is ProvenanceBadge.NOT_MODELED


def test_corona_combined_binding_score_and_electrostatic_kt() -> None:
    """When both unitless binding_risk and k_B T score are supplied, both keep distinct units."""
    scorecard = build_endpoint_scorecard(
        corona_result={"binding_risk": 0.2, "electrostatic_attraction_score": 2.5},
    )
    ep = scorecard.endpoints["corona_immune_activation"]
    by_name = {m.name: m for m in ep.metrics}
    assert by_name["corona_binding_risk"].unit == "score"
    assert by_name["corona_binding_risk"].value == pytest.approx(0.2)
    assert by_name["corona_electrostatic_score_kt"].unit == "k_B T"
    assert by_name["corona_electrostatic_score_kt"].value == pytest.approx(2.5)
    assert ep.risk_level is RiskLevel.HIGH


def test_scorecard_ad_check_matching_is_token_based() -> None:
    """Substrings like 'ood' inside 'blood_compat' must not trigger AD/OOD refusal."""
    from nanotox_workbench.toxicity.scorecard import _is_ad_check

    blood_chk = VerificationCheck(
        check_name="blood_compat",
        status=CheckStatus.FAIL,
        mechanism="synthetic",
        trigger_condition="synthetic",
        scientific_rationale="synthetic",
        measured_vs_threshold="x",
    )
    ood_chk = VerificationCheck(
        check_name="query_ood_flag",
        status=CheckStatus.FAIL,
        mechanism="synthetic",
        trigger_condition="synthetic",
        scientific_rationale="synthetic",
        measured_vs_threshold="x",
    )
    assert _is_ad_check(blood_chk) is False
    assert _is_ad_check(ood_chk) is True


def test_scorecard_accepts_gbdt_shap_result() -> None:
    """build_endpoint_scorecard handles GBDTSHAPResult with mva_cv_r2 and cv_score."""
    from nanotox_workbench.mva import fit_gbdt_with_shap

    rng = np.random.default_rng(17)
    x_mat = rng.normal(size=(18, 4))
    groups = [f"g{i // 3}" for i in range(18)]
    y_vec = 1.5 * x_mat[:, 0] - 0.8 * x_mat[:, 1] + rng.normal(0.0, 0.05, size=18)
    gbdt = fit_gbdt_with_shap(x_mat, y_vec, groups, n_splits=3, n_estimators=20, max_depth=2)
    ad = evaluate_applicability_domain(x_mat, np.zeros((1, 4)), groups=groups, n_components=2)

    scorecard = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        mva_result=gbdt,
        applicability_domain=ad,
    )
    by_name = {m.name: m for m in scorecard.metrics}
    assert by_name["mva_cv_r2"].value == pytest.approx(gbdt.cv_r2)
    assert by_name["mva_cv_r2"].cv_score == pytest.approx(gbdt.cv_r2)
    assert by_name["mva_cv_r2"].provenance is ProvenanceBadge.CALIBRATED_ML
    assert by_name["mva_cv_rmse"].value == pytest.approx(gbdt.cv_rmse)


def test_scorecard_corona_nested_containers_string_risks_and_all_null() -> None:
    """Exercise nested dict/list protein aggregation, string risk tiers, and all-null corona."""
    from nanotox_workbench.toxicity.scorecard import _risk_from_score

    assert _risk_from_score("HIGH risk") is RiskLevel.HIGH
    assert _risk_from_score("elevated") is RiskLevel.MODERATE
    assert _risk_from_score("medium") is RiskLevel.MODERATE
    assert _risk_from_score("low") is RiskLevel.LOW
    assert _risk_from_score("unknown_label") is None

    sc_dict = build_endpoint_scorecard(
        corona_result={
            "proteins": {
                "hsa": {"attraction_score": -1.2, "debye_length_nm": 0.78},
                "tf": {"attraction_score": 1.6, "debye_length_nm": 0.78},
                "bad": "not-a-mapping",
            }
        }
    )
    ep_dict = sc_dict.endpoints["corona_immune_activation"]
    assert ep_dict.risk_level is RiskLevel.MODERATE
    by_name = {m.name: m for m in ep_dict.metrics}
    assert by_name["corona_binding_risk"].unit == "k_B T"
    assert by_name["corona_binding_risk"].value == pytest.approx(1.6)

    sc_list = build_endpoint_scorecard(
        corona_result={
            "proteins": [
                {"attraction_score": 2.4},
                "skip-me",
                {"attraction_score": 0.2},
            ]
        }
    )
    assert sc_list.endpoints["corona_immune_activation"].risk_level is RiskLevel.HIGH

    sc_null = build_endpoint_scorecard(corona_result={"debye_length_nm": None})
    ep_null = sc_null.endpoints["corona_immune_activation"]
    assert ep_null.provenance is ProvenanceBadge.NOT_MODELED
    assert ep_null.risk_level is RiskLevel.NOT_MODELED


def test_scorecard_metric_rejects_bad_ci_and_nonfinite_cv_score() -> None:
    """ScorecardMetric rejects inverted/non-finite CIs and non-finite cv_score."""
    with pytest.raises(ValidationError, match="confidence_interval"):
        ScorecardMetric(
            name="m",
            value=1.0,
            provenance=ProvenanceBadge.CALIBRATED_ML,
            modality="mva_ad",
            endpoint="cytotoxicity",
            confidence_interval=(2.0, 1.0),
        )
    with pytest.raises(ValidationError, match="confidence_interval"):
        ScorecardMetric(
            name="m",
            value=1.0,
            provenance=ProvenanceBadge.CALIBRATED_ML,
            modality="mva_ad",
            endpoint="cytotoxicity",
            confidence_interval=(float("nan"), 1.0),
        )
    with pytest.raises(ValidationError, match="cv_score"):
        ScorecardMetric(
            name="m",
            value=1.0,
            provenance=ProvenanceBadge.CALIBRATED_ML,
            modality="mva_ad",
            endpoint="cytotoxicity",
            cv_score=float("inf"),
        )
