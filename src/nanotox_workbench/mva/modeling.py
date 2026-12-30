"""Leakage-safe multivariate analysis, SHAP attribution, and applicability domain."""

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nanotox_workbench.schemas.verification import (
    CheckStatus,
    ProvenanceBadge,
    VerificationCheck,
)


class PLSModelResult(BaseModel):
    """Cross-validated PLS regression result with VIP scores and permutation check."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    n_components: int
    n_splits: int
    n_permutations: int
    seed: int
    feature_names: list[str]
    q2: float
    cv_rmse: float
    fold_r2_scores: list[float]
    oof_predictions: list[float]
    vip_scores: dict[str, float]
    permutation_p_value: float
    permutation_q2_null: list[float]
    fold_scaler_means: list[list[float]]
    fold_scaler_stds: list[list[float]]
    fold_train_indices: list[list[int]]
    fold_val_indices: list[list[int]]
    leakage_check: VerificationCheck
    checks: list[VerificationCheck]
    provenance: ProvenanceBadge = ProvenanceBadge.CALIBRATED_ML
    pipeline: Any = Field(default=None, exclude=True)


class GBDTSHAPResult(BaseModel):
    """Grouped-CV gradient-boosted regression result with out-of-fold SHAP values."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name: str
    n_splits: int
    seed: int
    feature_names: list[str]
    cv_r2: float
    cv_rmse: float
    fold_r2_scores: list[float]
    oof_predictions: list[float]
    shap_values: list[list[float]]
    shap_mean_abs: dict[str, float]
    base_value: float
    leakage_check: VerificationCheck
    checks: list[VerificationCheck]
    provenance: ProvenanceBadge = ProvenanceBadge.CALIBRATED_ML


class ApplicabilityDomainResult(BaseModel):
    """PCA Hotelling T2 and Q-residual applicability domain evaluation result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_components: int
    alpha: float
    t2_limit: float
    q_limit: float
    calibration_t2: list[float]
    calibration_q: list[float]
    query_t2: list[float]
    query_q: list[float]
    ood_t2_flags: list[bool]
    ood_q_flags: list[bool]
    ood_flags: list[bool]
    n_ood: int
    check: VerificationCheck
    provenance: ProvenanceBadge


def _is_missing_group_id(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, np.floating) and np.isnan(value):
        return True
    return bool(isinstance(value, str) and not value.strip())


def _normalize_indices(
    indices: Sequence[int] | np.ndarray,
    *,
    n_samples: int,
    label: str,
) -> list[int]:
    idx_list = [int(i) for i in indices]
    for idx in idx_list:
        if idx < 0 or idx >= n_samples:
            msg = f"{label} index {idx} out of bounds for {n_samples} samples"
            raise ValueError(msg)
    return idx_list


def audit_replicate_leakage(
    sample_ids: Sequence[str],
    replicate_group_ids: Sequence[object],
    train_indices: Sequence[int] | np.ndarray,
    test_indices: Sequence[int] | np.ndarray,
) -> VerificationCheck:
    """Audit a train/test split for replicate-group leakage and missing group IDs."""
    n_samples = len(sample_ids)
    if len(replicate_group_ids) != n_samples:
        msg = "sample_ids and replicate_group_ids must have identical length"
        raise ValueError(msg)
    if n_samples == 0:
        msg = "sample_ids must not be empty"
        raise ValueError(msg)

    train_idx = _normalize_indices(train_indices, n_samples=n_samples, label="train")
    test_idx = _normalize_indices(test_indices, n_samples=n_samples, label="test")

    train_idx_set = set(train_idx)
    test_idx_set = set(test_idx)
    overlapping_samples = sorted(train_idx_set & test_idx_set)

    missing_indices = [
        i
        for i in sorted(train_idx_set | test_idx_set)
        if _is_missing_group_id(replicate_group_ids[i])
    ]
    train_groups = {
        str(replicate_group_ids[i]).strip()
        for i in train_idx_set
        if not _is_missing_group_id(replicate_group_ids[i])
    }
    test_groups = {
        str(replicate_group_ids[i]).strip()
        for i in test_idx_set
        if not _is_missing_group_id(replicate_group_ids[i])
    }
    overlapping_groups = sorted(train_groups & test_groups)

    if overlapping_groups or overlapping_samples:
        status = CheckStatus.FAIL
        detail_parts: list[str] = [
            f"overlapping_groups={len(overlapping_groups)} ({overlapping_groups})",
            f"overlapping_samples={len(overlapping_samples)}",
            f"missing_replicate_ids={len(missing_indices)}",
        ]
    elif not train_idx_set or not test_idx_set:
        status = CheckStatus.WARN
        detail_parts = [
            "overlapping_groups=0",
            "overlapping_samples=0",
            f"empty_split={'train' if not train_idx_set else 'test'}",
        ]
    elif missing_indices:
        status = CheckStatus.WARN
        detail_parts = [
            "overlapping_groups=0",
            "overlapping_samples=0",
            f"missing_replicate_ids={len(missing_indices)}",
        ]
    else:
        status = CheckStatus.PASS
        detail_parts = [
            "overlapping_groups=0",
            "overlapping_samples=0",
            "missing_replicate_ids=0",
        ]

    return VerificationCheck(
        check_name="mva_group_split_audit",
        status=status,
        mechanism=(
            "Set intersection of sample indices and normalized replicate-group IDs "
            "between train and test splits, plus missing replicate-ID scan."
        ),
        trigger_condition=(
            "FAIL if any replicate group or sample index appears in both train and test; "
            "WARN if any split sample lacks a replicate_group_id."
        ),
        scientific_rationale=(
            "Technical or biological replicates from the same nanomaterial batch spanning "
            "train and test leak batch-specific signal and inflate apparent R2/Q2."
        ),
        measured_vs_threshold=(
            f"{', '.join(detail_parts)} vs threshold "
            "(overlapping_groups=0, overlapping_samples=0, missing_replicate_ids=0)"
        ),
    )


def _validate_xy_groups(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[object],
    *,
    n_splits: int,
    feature_names: Sequence[str] | None,
    sample_ids: Sequence[str] | None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    x_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 2:
        msg = f"X must be a 2D array, got shape {x_arr.shape}"
        raise ValueError(msg)
    if y_arr.ndim != 1:
        msg = f"y must be a 1D array, got shape {y_arr.shape}"
        raise ValueError(msg)
    n_samples, n_features = x_arr.shape
    if n_samples == 0 or n_features == 0:
        msg = "X must be non-empty along both axes"
        raise ValueError(msg)
    if y_arr.shape[0] != n_samples:
        msg = "X and y must have the same number of samples"
        raise ValueError(msg)
    if len(groups) != n_samples:
        msg = "groups must have the same length as X"
        raise ValueError(msg)
    if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
        msg = "X and y must contain only finite values"
        raise ValueError(msg)

    missing_pos = [i for i, g in enumerate(groups) if _is_missing_group_id(g)]
    if missing_pos:
        msg = f"Missing replicate group IDs at sample indices {missing_pos}"
        raise ValueError(msg)

    group_strs = [str(g).strip() for g in groups]
    n_unique_groups = len(set(group_strs))
    if n_splits < 2:
        msg = f"n_splits must be >= 2, got {n_splits}"
        raise ValueError(msg)
    if n_unique_groups < n_splits:
        msg = (
            f"n_splits ({n_splits}) cannot exceed number of unique replicate groups "
            f"({n_unique_groups})"
        )
        raise ValueError(msg)

    if feature_names is None:
        feat_names = [f"x{j}" for j in range(n_features)]
    else:
        feat_names = [str(name) for name in feature_names]
        if len(feat_names) != n_features:
            msg = "feature_names length must match X.shape[1]"
            raise ValueError(msg)

    if sample_ids is None:
        samp_ids = [f"S{i}" for i in range(n_samples)]
    else:
        samp_ids = [str(s) for s in sample_ids]
        if len(samp_ids) != n_samples:
            msg = "sample_ids length must match X.shape[0]"
            raise ValueError(msg)

    return x_arr, y_arr, group_strs, feat_names, samp_ids


def _aggregate_fold_leakage_checks(
    fold_checks: list[VerificationCheck],
    n_splits: int,
) -> VerificationCheck:
    statuses = {c.status for c in fold_checks}
    if CheckStatus.FAIL in statuses:
        return next(c for c in fold_checks if c.status is CheckStatus.FAIL)
    if CheckStatus.WARN in statuses:
        return next(c for c in fold_checks if c.status is CheckStatus.WARN)
    return VerificationCheck(
        check_name="mva_group_split_audit",
        status=CheckStatus.PASS,
        mechanism=(
            f"GroupKFold ({n_splits} folds) verified with per-fold replicate-group "
            "intersection and missing-ID audits."
        ),
        trigger_condition=(
            "FAIL if any replicate group or sample index appears in both train and test; "
            "WARN if any sample lacks a replicate_group_id."
        ),
        scientific_rationale=(
            "Technical or biological replicates from the same nanomaterial batch spanning "
            "train and test leak batch-specific signal and inflate apparent R2/Q2."
        ),
        measured_vs_threshold=(
            f"overlapping_groups=0, overlapping_samples=0, missing_replicate_ids=0 "
            f"across {n_splits} folds"
        ),
    )


def _compute_vip_scores(pls: PLSRegression, n_features: int) -> np.ndarray:
    t = np.asarray(pls.x_scores_, dtype=float)
    w = np.asarray(pls.x_weights_, dtype=float)
    q = np.asarray(pls.y_loadings_, dtype=float).reshape(-1)
    ssy = np.sum(t**2, axis=0) * (q**2)
    total_ssy = float(np.sum(ssy))
    if total_ssy <= 0.0:
        return np.zeros(n_features, dtype=float)
    w_norms = np.linalg.norm(w, axis=0)
    safe_norms = np.where(w_norms == 0.0, 1.0, w_norms)
    w_unit = w / safe_norms
    return np.sqrt(n_features * ((w_unit**2) @ ssy) / total_ssy)


def _permute_grouped_y(
    y: np.ndarray,
    group_ids: list[str],
    rng: np.random.Generator,
) -> np.ndarray:
    group_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, grp in enumerate(group_ids):
        group_to_indices[grp].append(idx)
    unique_groups = list(group_to_indices.keys())
    sizes = {len(group_to_indices[g]) for g in unique_groups}

    y_perm = np.empty_like(y)
    if len(sizes) == 1:
        # Equal group sizes: exact whole-block permutation preserves replicate structure.
        perm_order = rng.permutation(len(unique_groups))
        for dst_pos, src_pos in enumerate(perm_order):
            dst_idx = group_to_indices[unique_groups[dst_pos]]
            src_idx = group_to_indices[unique_groups[int(src_pos)]]
            y_perm[dst_idx] = y[src_idx]
        return y_perm

    # Variable group sizes: permute group means while preserving within-group residuals.
    group_means = np.array(
        [float(np.mean(y[group_to_indices[g]])) for g in unique_groups],
        dtype=float,
    )
    perm_means = rng.permutation(group_means)
    for pos, grp in enumerate(unique_groups):
        idx = group_to_indices[grp]
        residuals = y[idx] - group_means[pos]
        y_perm[idx] = perm_means[pos] + residuals
    return y_perm


def _build_pls_pipeline(n_components: int, *, scale: bool) -> Pipeline:
    scaler_step: Any = StandardScaler() if scale else "passthrough"
    return Pipeline(
        steps=[
            ("scaler", scaler_step),
            ("pls", PLSRegression(n_components=n_components, scale=False)),
        ]
    )


def fit_leakage_safe_pls(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[object],
    *,
    n_components: int = 2,
    n_splits: int = 5,
    n_permutations: int = 100,
    seed: int = 42,
    feature_names: Sequence[str] | None = None,
    sample_ids: Sequence[str] | None = None,
    scale: bool = True,
    pre_scaled: bool = False,
) -> PLSModelResult:
    """Fit PLS regression with GroupKFold CV, in-fold scaling, VIP, and permutation test."""
    if pre_scaled:
        msg = (
            "Pre-split scaling is disallowed; pass raw unscaled features so scaling "
            "is fitted inside each training fold only."
        )
        raise ValueError(msg)
    if n_permutations < 0:
        msg = f"n_permutations must be >= 0, got {n_permutations}"
        raise ValueError(msg)

    x_arr, y_arr, group_strs, feat_names, samp_ids = _validate_xy_groups(
        X,
        y,
        groups,
        n_splits=n_splits,
        feature_names=feature_names,
        sample_ids=sample_ids,
    )
    n_samples, n_features = x_arr.shape

    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(x_arr, y_arr, groups=group_strs))
    min_train = min(len(train_idx) for train_idx, _ in splits)
    max_components = min(n_features, min_train - 1)
    if n_components < 1 or n_components > max_components:
        msg = f"n_components must be in [1, {max_components}], got {n_components}"
        raise ValueError(msg)

    oof_preds = np.empty(n_samples, dtype=float)
    fold_r2_scores: list[float] = []
    fold_checks: list[VerificationCheck] = []
    fold_scaler_means: list[list[float]] = []
    fold_scaler_stds: list[list[float]] = []
    fold_train_indices: list[list[int]] = []
    fold_val_indices: list[list[int]] = []

    for train_idx, val_idx in splits:
        fold_check = audit_replicate_leakage(samp_ids, group_strs, train_idx, val_idx)
        fold_checks.append(fold_check)
        if fold_check.status is CheckStatus.FAIL:
            msg = f"Replicate leakage detected in GroupKFold split: {fold_check.measured_vs_threshold}"
            raise ValueError(msg)

        pipe = _build_pls_pipeline(n_components, scale=scale)
        pipe.fit(x_arr[train_idx], y_arr[train_idx])
        if scale:
            scaler: StandardScaler = pipe.named_steps["scaler"]
            fold_scaler_means.append([float(v) for v in scaler.mean_])
            fold_scaler_stds.append([float(v) for v in scaler.scale_])
        else:
            fold_scaler_means.append([0.0] * n_features)
            fold_scaler_stds.append([1.0] * n_features)

        preds = np.asarray(pipe.predict(x_arr[val_idx]), dtype=float).reshape(-1)
        oof_preds[val_idx] = preds
        if len(val_idx) >= 2 and np.var(y_arr[val_idx]) > 0.0:
            fold_r2 = float(r2_score(y_arr[val_idx], preds))
        else:
            fold_r2 = float("nan")
        fold_r2_scores.append(fold_r2)
        fold_train_indices.append([int(i) for i in train_idx])
        fold_val_indices.append([int(i) for i in val_idx])

    q2 = float(r2_score(y_arr, oof_preds))
    cv_rmse = float(root_mean_squared_error(y_arr, oof_preds))

    full_pipe = _build_pls_pipeline(n_components, scale=scale)
    full_pipe.fit(x_arr, y_arr)
    vip_arr = _compute_vip_scores(full_pipe.named_steps["pls"], n_features)
    vip_scores = {name: float(val) for name, val in zip(feat_names, vip_arr, strict=True)}

    rng = np.random.default_rng(seed)
    perm_q2_null: list[float] = []
    if n_permutations > 0:
        n_exceed = 0
        for _ in range(n_permutations):
            y_perm = _permute_grouped_y(y_arr, group_strs, rng)
            oof_perm = np.empty(n_samples, dtype=float)
            for train_idx, val_idx in splits:
                perm_pipe = _build_pls_pipeline(n_components, scale=scale)
                perm_pipe.fit(x_arr[train_idx], y_perm[train_idx])
                oof_perm[val_idx] = np.asarray(
                    perm_pipe.predict(x_arr[val_idx]), dtype=float
                ).reshape(-1)
            perm_score = float(r2_score(y_perm, oof_perm))
            perm_q2_null.append(perm_score)
            if perm_score >= q2:
                n_exceed += 1
        p_value = float((1 + n_exceed) / (1 + n_permutations))
        perm_status = CheckStatus.PASS if (p_value < 0.05 and q2 > 0.0) else CheckStatus.WARN
        perm_measured = (
            f"p_value={p_value:.4f}, Q2={q2:.4f}, n_permutations={n_permutations} "
            "vs threshold (p_value < 0.05 and Q2 > 0)"
        )
    else:
        p_value = 1.0
        perm_status = CheckStatus.WARN
        perm_measured = (
            f"p_value=1.0000 (not executed), Q2={q2:.4f}, n_permutations=0 "
            "vs threshold (n_permutations > 0 and p_value < 0.05)"
        )

    leakage_check = _aggregate_fold_leakage_checks(fold_checks, n_splits)
    perm_check = VerificationCheck(
        check_name="mva_pls_permutation_test",
        status=perm_status,
        mechanism=(
            "Group-preserving Monte Carlo permutation test recomputing GroupKFold Q2 "
            "with in-fold scaling for each permuted response vector."
        ),
        trigger_condition="WARN if permutation p_value >= 0.05, Q2 <= 0, or test skipped.",
        scientific_rationale=(
            "High apparent Q2 in small, wide nanotoxicity datasets can arise from chance "
            "correlation; permutation testing assesses whether CV skill exceeds the null."
        ),
        measured_vs_threshold=perm_measured,
    )

    return PLSModelResult(
        n_components=n_components,
        n_splits=n_splits,
        n_permutations=n_permutations,
        seed=seed,
        feature_names=feat_names,
        q2=q2,
        cv_rmse=cv_rmse,
        fold_r2_scores=fold_r2_scores,
        oof_predictions=[float(v) for v in oof_preds],
        vip_scores=vip_scores,
        permutation_p_value=p_value,
        permutation_q2_null=perm_q2_null,
        fold_scaler_means=fold_scaler_means,
        fold_scaler_stds=fold_scaler_stds,
        fold_train_indices=fold_train_indices,
        fold_val_indices=fold_val_indices,
        leakage_check=leakage_check,
        checks=[leakage_check, perm_check],
        provenance=ProvenanceBadge.CALIBRATED_ML,
        pipeline=full_pipe,
    )


def fit_gbdt_with_shap(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[object],
    *,
    n_splits: int = 5,
    n_estimators: int = 50,
    max_depth: int = 3,
    learning_rate: float = 0.1,
    seed: int = 42,
    feature_names: Sequence[str] | None = None,
    sample_ids: Sequence[str] | None = None,
) -> GBDTSHAPResult:
    """Fit gradient-boosted trees with GroupKFold CV and out-of-fold SHAP attributions."""
    import shap

    x_arr, y_arr, group_strs, feat_names, samp_ids = _validate_xy_groups(
        X,
        y,
        groups,
        n_splits=n_splits,
        feature_names=feature_names,
        sample_ids=sample_ids,
    )
    n_samples, n_features = x_arr.shape

    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(x_arr, y_arr, groups=group_strs))

    oof_preds = np.empty(n_samples, dtype=float)
    oof_shap = np.empty((n_samples, n_features), dtype=float)
    fold_r2_scores: list[float] = []
    fold_base_values: list[float] = []
    fold_checks: list[VerificationCheck] = []

    for train_idx, val_idx in splits:
        fold_check = audit_replicate_leakage(samp_ids, group_strs, train_idx, val_idx)
        fold_checks.append(fold_check)
        if fold_check.status is CheckStatus.FAIL:
            msg = f"Replicate leakage detected in GroupKFold split: {fold_check.measured_vs_threshold}"
            raise ValueError(msg)

        model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=seed,
        )
        model.fit(x_arr[train_idx], y_arr[train_idx])
        preds = np.asarray(model.predict(x_arr[val_idx]), dtype=float).reshape(-1)
        oof_preds[val_idx] = preds

        if len(val_idx) >= 2 and np.var(y_arr[val_idx]) > 0.0:
            fold_r2 = float(r2_score(y_arr[val_idx], preds))
        else:
            fold_r2 = float("nan")
        fold_r2_scores.append(fold_r2)

        explainer = shap.TreeExplainer(model)
        shap_vals = np.asarray(explainer.shap_values(x_arr[val_idx]), dtype=float)
        oof_shap[val_idx] = shap_vals
        expected_val = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
        fold_base_values.append(float(expected_val[0]))

    cv_r2 = float(r2_score(y_arr, oof_preds))
    cv_rmse = float(root_mean_squared_error(y_arr, oof_preds))
    mean_abs = np.mean(np.abs(oof_shap), axis=0)
    shap_mean_abs = {name: float(val) for name, val in zip(feat_names, mean_abs, strict=True)}
    base_value = float(np.mean(fold_base_values))

    leakage_check = _aggregate_fold_leakage_checks(fold_checks, n_splits)
    perf_status = CheckStatus.PASS if cv_r2 > 0.0 else CheckStatus.WARN
    perf_check = VerificationCheck(
        check_name="mva_gbdt_cv_performance",
        status=perf_status,
        mechanism=(
            f"GroupKFold ({n_splits} folds) GradientBoostingRegressor evaluated with "
            "pooled out-of-fold R2, RMSE, and TreeExplainer SHAP attributions."
        ),
        trigger_condition="WARN if pooled out-of-fold R2 <= 0.",
        scientific_rationale=(
            "Tree-based models overfit small grouped datasets unless validated out-of-fold "
            "across distinct replicate groups."
        ),
        measured_vs_threshold=f"cv_r2={cv_r2:.4f}, cv_rmse={cv_rmse:.4f} vs threshold (cv_r2 > 0)",
    )

    return GBDTSHAPResult(
        model_name="GradientBoostingRegressor",
        n_splits=n_splits,
        seed=seed,
        feature_names=feat_names,
        cv_r2=cv_r2,
        cv_rmse=cv_rmse,
        fold_r2_scores=fold_r2_scores,
        oof_predictions=[float(v) for v in oof_preds],
        shap_values=[[float(v) for v in row] for row in oof_shap],
        shap_mean_abs=shap_mean_abs,
        base_value=base_value,
        leakage_check=leakage_check,
        checks=[leakage_check, perf_check],
        provenance=ProvenanceBadge.CALIBRATED_ML,
    )


def _compute_q_limit(
    all_eigenvalues: np.ndarray,
    n_components: int,
    alpha: float,
    calibration_q: np.ndarray,
) -> float:
    # Jackson-Mudholkar (1979) Q-residual limit (Technometrics 21(3):341-349).
    residual_eigs = all_eigenvalues[n_components:]
    theta1 = float(np.sum(residual_eigs))
    theta2 = float(np.sum(residual_eigs**2))
    theta3 = float(np.sum(residual_eigs**3))

    if theta1 <= 1e-12 or theta2 <= 1e-24:
        return max(float(np.max(calibration_q)) * 1.01, 1e-9)

    h0 = 1.0 - (2.0 * theta1 * theta3) / (3.0 * (theta2**2))
    if h0 > 1e-6:
        z_alpha = float(stats.norm.ppf(1.0 - alpha))
        inner = (
            (z_alpha * math.sqrt(2.0 * theta2 * (h0**2))) / theta1
            + 1.0
            + (theta2 * h0 * (h0 - 1.0)) / (theta1**2)
        )
        if inner > 0.0:
            return float(theta1 * (inner ** (1.0 / h0)))

    # Box (1954) scaled chi-squared fallback (Ann. Math. Stat. 25(2):290-302)
    # when Jackson-Mudholkar h0 is degenerate.
    g = theta2 / theta1
    df = (theta1**2) / theta2
    return float(g * stats.chi2.ppf(1.0 - alpha, df=df))


def evaluate_applicability_domain(
    X_train: np.ndarray,
    X_query: np.ndarray | None = None,
    *,
    groups: Sequence[Any] | None = None,
    n_components: int | None = None,
    alpha: float = 0.05,
) -> ApplicabilityDomainResult:
    """Evaluate PCA Hotelling T2 and Q-residual applicability domain limits.

    When ``groups`` is provided, calibration rows are collapsed to batch/replicate
    group centroids before fitting PCA and computing F-distribution degrees of
    freedom so technical replicates never artificially shrink ``t2_limit``.
    """
    if not (0.0 < alpha < 1.0):
        msg = f"alpha must be in (0, 1), got {alpha}"
        raise ValueError(msg)

    x_tr = np.asarray(X_train, dtype=float)
    if x_tr.ndim != 2 or x_tr.shape[0] < 3 or x_tr.shape[1] < 1:
        msg = f"X_train must be 2D with at least 3 samples and 1 feature, got {x_tr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(x_tr)):
        msg = "X_train must contain only finite values"
        raise ValueError(msg)

    if groups is not None:
        if len(groups) != x_tr.shape[0]:
            msg = "groups must have the same length as X_train"
            raise ValueError(msg)
        missing_pos = [i for i, g in enumerate(groups) if _is_missing_group_id(g)]
        if missing_pos:
            msg = f"Missing replicate group IDs at sample indices {missing_pos}"
            raise ValueError(msg)
        grouped_idx: dict[str, list[int]] = defaultdict(list)
        for idx, g in enumerate(groups):
            grouped_idx[str(g).strip()].append(idx)
        unique_groups = sorted(grouped_idx.keys())
        if len(unique_groups) < 3:
            msg = (
                f"X_train must contain at least 3 unique replicate groups, got {len(unique_groups)}"
            )
            raise ValueError(msg)
        x_tr = np.vstack([np.mean(x_tr[grouped_idx[g]], axis=0) for g in unique_groups])
        fit_note = f"{len(unique_groups)} group centroids"
    else:
        fit_note = "calibration set only"

    if X_query is None:
        x_q = x_tr
    else:
        x_q = np.asarray(X_query, dtype=float)
        if x_q.ndim != 2 or x_q.shape[0] < 1 or x_q.shape[1] != x_tr.shape[1]:
            msg = f"X_query must be 2D with shape (m, {x_tr.shape[1]}), got {x_q.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(x_q)):
            msg = "X_query must contain only finite values"
            raise ValueError(msg)

    scaler = StandardScaler()
    z_tr = scaler.fit_transform(x_tr)
    z_q = scaler.transform(x_q)

    n_train, n_features = z_tr.shape
    max_rank = min(n_train - 1, n_features)
    pca_full = PCA(n_components=max_rank)
    pca_full.fit(z_tr)
    all_eigs = np.asarray(pca_full.explained_variance_, dtype=float)

    if n_components is None:
        cum_var = np.cumsum(pca_full.explained_variance_ratio_)
        selected = int(np.searchsorted(cum_var, 0.90) + 1)
        n_comp = min(max(1, selected), max(1, min(n_train - 2, n_features)))
    else:
        n_comp = int(n_components)
        if n_comp < 1 or n_comp > max_rank:
            msg = f"n_components must be in [1, {max_rank}], got {n_comp}"
            raise ValueError(msg)

    pca = PCA(n_components=n_comp)
    t_tr = pca.fit_transform(z_tr)
    t_q = pca.transform(z_q)

    eigvals = np.maximum(np.asarray(pca.explained_variance_, dtype=float), 1e-12)
    cal_t2 = np.sum((t_tr**2) / eigvals, axis=1)
    qry_t2 = np.sum((t_q**2) / eigvals, axis=1)

    z_tr_hat = pca.inverse_transform(t_tr)
    z_q_hat = pca.inverse_transform(t_q)
    cal_q = np.sum((z_tr - z_tr_hat) ** 2, axis=1)
    qry_q = np.sum((z_q - z_q_hat) ** 2, axis=1)

    # Hotelling T2 prediction limit for new observations at significance alpha:
    # k*(n^2 - 1) / (n*(n - k)) * F_{1-alpha}(k, n - k)
    # (Tracy, Young & Mason, 1992, J. Qual. Technol. 24(2):88-95).
    f_crit = float(stats.f.ppf(1.0 - alpha, n_comp, n_train - n_comp))
    t2_limit = float((n_comp * (n_train**2 - 1) / (n_train * (n_train - n_comp))) * f_crit)
    q_limit = _compute_q_limit(all_eigs, n_comp, alpha, cal_q)

    ood_t2_flags = [bool(val > t2_limit) for val in qry_t2]
    ood_q_flags = [bool(val > q_limit) for val in qry_q]
    ood_flags = [t_flag or q_flag for t_flag, q_flag in zip(ood_t2_flags, ood_q_flags, strict=True)]
    n_ood = sum(ood_flags)

    status = CheckStatus.PASS if n_ood == 0 else CheckStatus.FAIL
    provenance = ProvenanceBadge.CALIBRATED_ML if n_ood == 0 else ProvenanceBadge.OUT_OF_DOMAIN

    check = VerificationCheck(
        check_name="applicability_domain_hotelling_t2",
        status=status,
        mechanism=(
            f"PCA ({n_comp} PCs, fitted on {fit_note}) computing Hotelling T2 "
            f"(F-distribution prediction limit) and Q-residual (Jackson-Mudholkar limit) "
            f"at alpha={alpha}."
        ),
        trigger_condition="FAIL if any query sample exceeds T2_limit or Q_limit (OOD).",
        scientific_rationale=(
            "Extrapolating toxicity predictions beyond the calibration feature subspace "
            "(high T2) or correlation structure (high Q) invalidates model reliability."
        ),
        measured_vs_threshold=(
            f"n_ood={n_ood}/{len(ood_flags)}, max_T2={float(np.max(qry_t2)):.4f} "
            f"(limit {t2_limit:.4f}), max_Q={float(np.max(qry_q)):.4f} "
            f"(limit {q_limit:.4f})"
        ),
    )

    return ApplicabilityDomainResult(
        n_components=n_comp,
        alpha=alpha,
        t2_limit=t2_limit,
        q_limit=q_limit,
        calibration_t2=[float(v) for v in cal_t2],
        calibration_q=[float(v) for v in cal_q],
        query_t2=[float(v) for v in qry_t2],
        query_q=[float(v) for v in qry_q],
        ood_t2_flags=ood_t2_flags,
        ood_q_flags=ood_q_flags,
        ood_flags=ood_flags,
        n_ood=n_ood,
        check=check,
        provenance=provenance,
    )


__all__ = [
    "ApplicabilityDomainResult",
    "GBDTSHAPResult",
    "PLSModelResult",
    "audit_replicate_leakage",
    "evaluate_applicability_domain",
    "fit_gbdt_with_shap",
    "fit_leakage_safe_pls",
]
