"""Unit tests for leakage-safe MVA modeling and applicability domain checks.

All fixtures in this module are synthetic arrays kept small for fast offline execution.
"""

import numpy as np
import pytest

from nanotox_workbench.mva import (
    ApplicabilityDomainResult,
    GBDTSHAPResult,
    PLSModelResult,
    audit_replicate_leakage,
    evaluate_applicability_domain,
    fit_gbdt_with_shap,
    fit_leakage_safe_pls,
)
from nanotox_workbench.schemas.verification import (
    CheckStatus,
    ProvenanceBadge,
    VerificationCheck,
)


def _make_grouped_linear_data(
    *,
    n_groups: int = 8,
    reps_per_group: int = 3,
    n_features: int = 5,
    seed: int = 123,
    noise: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    n_samples = n_groups * reps_per_group
    group_centers = rng.normal(loc=0.0, scale=2.0, size=(n_groups, n_features))
    group_centers[:, 0] += 10.0  # non-zero offset to catch improper scaling
    group_centers[:, 1] *= 5.0  # larger variance to test standardization
    weights = np.array([1.8, -1.2, 0.6, 0.0, 0.0])[:n_features]

    groups = np.repeat([f"B{i}" for i in range(n_groups)], reps_per_group)
    X = np.repeat(group_centers, reps_per_group, axis=0) + rng.normal(
        scale=0.1, size=(n_samples, n_features)
    )
    y = X @ weights + rng.normal(scale=noise, size=n_samples)
    feature_names = [f"feat_{j}" for j in range(n_features)]
    return X, y, groups, feature_names


class TestAuditReplicateLeakage:
    def test_clean_grouped_split_passes(self) -> None:
        sample_ids = [f"S{i}" for i in range(6)]
        group_ids = ["G0", "G0", "G1", "G1", "G2", "G2"]
        check = audit_replicate_leakage(
            sample_ids=sample_ids,
            replicate_group_ids=group_ids,
            train_indices=[0, 1, 2, 3],
            test_indices=[4, 5],
        )
        assert isinstance(check, VerificationCheck)
        assert check.check_name == "mva_group_split_audit"
        assert check.status is CheckStatus.PASS
        assert "0" in check.measured_vs_threshold

    def test_deliberate_replicate_leakage_caught(self) -> None:
        sample_ids = [f"S{i}" for i in range(6)]
        group_ids = ["G0", "G0", "G1", "G1", "G2", "G2"]
        # Split G1 across train (index 2) and test (index 3)
        check = audit_replicate_leakage(
            sample_ids=sample_ids,
            replicate_group_ids=group_ids,
            train_indices=[0, 1, 2],
            test_indices=[3, 4, 5],
        )
        assert isinstance(check, VerificationCheck)
        assert check.status is CheckStatus.FAIL
        assert "G1" in check.measured_vs_threshold

    def test_missing_replicate_ids_flagged(self) -> None:
        sample_ids = [f"S{i}" for i in range(6)]
        group_ids: list[str | None] = ["G0", "G0", "", None, "G2", "G2"]
        check = audit_replicate_leakage(
            sample_ids=sample_ids,
            replicate_group_ids=group_ids,
            train_indices=[0, 1, 2],
            test_indices=[3, 4, 5],
        )
        assert isinstance(check, VerificationCheck)
        assert check.status in {CheckStatus.WARN, CheckStatus.FAIL}
        assert "2" in check.measured_vs_threshold

    def test_direct_sample_index_overlap_caught(self) -> None:
        sample_ids = [f"S{i}" for i in range(4)]
        group_ids = ["G0", "G0", "G1", "G1"]
        check = audit_replicate_leakage(
            sample_ids=sample_ids,
            replicate_group_ids=group_ids,
            train_indices=[0, 1, 2],
            test_indices=[2, 3],
        )
        assert check.status is CheckStatus.FAIL


class TestFitLeakageSafePLS:
    def test_scaling_fitted_on_train_fold_only(self) -> None:
        X, y, groups, feature_names = _make_grouped_linear_data(
            n_groups=6, reps_per_group=3, n_features=5, seed=7
        )
        result_base = fit_leakage_safe_pls(
            X,
            y,
            groups,
            n_components=2,
            n_splits=3,
            n_permutations=15,
            seed=42,
            feature_names=feature_names,
        )
        assert isinstance(result_base, PLSModelResult)
        assert result_base.provenance is ProvenanceBadge.CALIBRATED_ML
        assert result_base.leakage_check.status is CheckStatus.PASS

        # Every fold's scaler mean/std must equal the training fold ONLY, not full X.
        full_mean = X.mean(axis=0)
        for fold_idx, train_idx in enumerate(result_base.fold_train_indices):
            expected_mean = X[train_idx].mean(axis=0)
            expected_std = X[train_idx].std(axis=0)
            assert np.allclose(result_base.fold_scaler_means[fold_idx], expected_mean)
            assert np.allclose(result_base.fold_scaler_stds[fold_idx], expected_std)
            assert not np.allclose(result_base.fold_scaler_means[fold_idx], full_mean)

        # Extreme shift in one held-out fold must NOT perturb its training fold scaler.
        val_idx_fold0 = result_base.fold_val_indices[0]
        X_perturbed = X.copy()
        X_perturbed[val_idx_fold0] += 1000.0
        result_perturbed = fit_leakage_safe_pls(
            X_perturbed,
            y,
            groups,
            n_components=2,
            n_splits=3,
            n_permutations=15,
            seed=42,
            feature_names=feature_names,
        )
        assert np.allclose(
            result_base.fold_scaler_means[0],
            result_perturbed.fold_scaler_means[0],
        )
        assert np.allclose(
            result_base.fold_scaler_stds[0],
            result_perturbed.fold_scaler_stds[0],
        )

    def test_presplit_scaling_flag_rejected(self) -> None:
        X, y, groups, _ = _make_grouped_linear_data(n_groups=6, reps_per_group=2, n_features=4)
        with pytest.raises(ValueError, match="(?i)pre.?split"):
            fit_leakage_safe_pls(
                X,
                y,
                groups,
                n_components=2,
                n_splits=3,
                n_permutations=10,
                seed=1,
                pre_scaled=True,
            )

    def test_vip_invariant_and_permutation_reproducibility(self) -> None:
        X, y, groups, feature_names = _make_grouped_linear_data(
            n_groups=12, reps_per_group=2, n_features=5, seed=99
        )
        res_a = fit_leakage_safe_pls(
            X,
            y,
            groups,
            n_components=2,
            n_splits=4,
            n_permutations=25,
            seed=2025,
            feature_names=feature_names,
        )
        res_b = fit_leakage_safe_pls(
            X,
            y,
            groups,
            n_components=2,
            n_splits=4,
            n_permutations=25,
            seed=2025,
            feature_names=feature_names,
        )
        # Permutation p-value bounds & exact seed reproducibility
        assert 0.0 <= res_a.permutation_p_value <= 1.0
        assert res_a.permutation_p_value == res_b.permutation_p_value
        assert res_a.q2 == pytest.approx(res_b.q2)
        assert res_a.q2 > 0.7

        # Wold's VIP invariant: mean(VIP^2) == 1.0
        vip_vals = np.array([res_a.vip_scores[name] for name in feature_names])
        assert np.isclose(np.mean(vip_vals**2), 1.0, atol=1e-6)
        # Informative features (feat_0, feat_1) should outrank noise features (feat_3, feat_4)
        assert res_a.vip_scores["feat_0"] > res_a.vip_scores["feat_3"]
        assert res_a.vip_scores["feat_1"] > res_a.vip_scores["feat_4"]

        # Permutation VerificationCheck present
        names = {c.check_name for c in res_a.checks}
        assert "mva_group_split_audit" in names
        assert "mva_pls_permutation_test" in names


class TestFitGBDTWithSHAP:
    def test_grouped_cv_shap_shapes_and_reproducibility(self) -> None:
        X, y, groups, feature_names = _make_grouped_linear_data(
            n_groups=6, reps_per_group=3, n_features=4, seed=21
        )
        res_a = fit_gbdt_with_shap(
            X,
            y,
            groups,
            n_splits=3,
            n_estimators=25,
            max_depth=2,
            seed=42,
            feature_names=feature_names,
        )
        res_b = fit_gbdt_with_shap(
            X,
            y,
            groups,
            n_splits=3,
            n_estimators=25,
            max_depth=2,
            seed=42,
            feature_names=feature_names,
        )
        assert isinstance(res_a, GBDTSHAPResult)
        assert res_a.provenance is ProvenanceBadge.CALIBRATED_ML
        assert res_a.leakage_check.status is CheckStatus.PASS
        assert len(res_a.shap_values) == X.shape[0]
        assert len(res_a.shap_values[0]) == X.shape[1]
        assert set(res_a.shap_mean_abs.keys()) == set(feature_names)
        assert np.allclose(res_a.shap_values, res_b.shap_values)
        assert res_a.cv_r2 == pytest.approx(res_b.cv_r2)
        # Top feature by |SHAP| should be informative feat_0 or feat_1, not noise feat_3
        assert res_a.shap_mean_abs["feat_0"] > res_a.shap_mean_abs["feat_3"]


class TestEvaluateApplicabilityDomain:
    def test_in_domain_passes_and_ood_flagged(self) -> None:
        rng = np.random.default_rng(11)
        # Correlated 4D calibration cloud lying mostly in a 2D subspace
        z = rng.normal(size=(40, 2))
        mixing = np.array(
            [
                [1.0, 0.2, 0.8, -0.3],
                [0.1, 1.0, -0.5, 0.7],
            ]
        )
        X_train = z @ mixing + rng.normal(scale=0.05, size=(40, 4))

        # Query 0: well inside calibration distribution
        x_in = X_train[0:1]
        # Query 1: extreme along PC subspace -> high Hotelling T2
        x_ood_t2 = np.array([[10.0, 10.0, 3.0, 4.0]])
        # Query 2: orthogonal to PC subspace -> high Q-residual
        x_ood_q = np.array([[0.0, 0.0, 5.0, 5.0]])
        X_query = np.vstack([x_in, x_ood_t2, x_ood_q])

        ad = evaluate_applicability_domain(X_train, X_query, n_components=2, alpha=0.05)
        assert isinstance(ad, ApplicabilityDomainResult)
        assert ad.check.check_name == "applicability_domain_hotelling_t2"
        assert ad.check.status is CheckStatus.FAIL
        assert ad.provenance is ProvenanceBadge.OUT_OF_DOMAIN
        assert ad.ood_flags[0] is False
        assert ad.ood_flags[1] is True
        assert ad.ood_t2_flags[1] is True
        assert ad.ood_flags[2] is True
        assert ad.ood_q_flags[2] is True
        assert ad.n_ood == 2

    def test_all_in_domain_passes(self) -> None:
        rng = np.random.default_rng(5)
        X_train = rng.normal(size=(30, 4))
        X_query = np.zeros((2, 4))  # right at calibration centroid
        ad = evaluate_applicability_domain(X_train, X_query, n_components=2, alpha=0.05)
        assert ad.check.status is CheckStatus.PASS
        assert ad.provenance is ProvenanceBadge.CALIBRATED_ML
        assert ad.n_ood == 0
        assert all(not flag for flag in ad.ood_flags)


def test_pls_step_does_not_double_scale_when_scaler_disabled() -> None:
    from nanotox_workbench.mva.modeling import _build_pls_pipeline

    pipe = _build_pls_pipeline(2, scale=False)
    assert pipe.named_steps["pls"].scale is False


def test_empty_test_split_is_not_a_pass() -> None:
    from nanotox_workbench.mva.modeling import audit_replicate_leakage
    from nanotox_workbench.schemas.verification import CheckStatus

    ids = ["s0", "s1", "s2"]
    groups = ["g0", "g1", "g2"]
    check = audit_replicate_leakage(ids, groups, [0, 1, 2], [])
    assert check.status is CheckStatus.WARN
    assert "empty_split=test" in check.measured_vs_threshold
