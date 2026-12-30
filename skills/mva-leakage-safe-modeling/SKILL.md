---
name: mva-leakage-safe-modeling
description: Audit replicate-group train/test leakage, fit GroupKFold in-fold-scaled PLS (VIP and permutation test) and GBDT with out-of-fold SHAP, and gate predictions with PCA Hotelling T2 and Q-residual applicability domain via run_leakage_safe_mva.
license: Apache-2.0
---

# Leakage-Safe Multivariate Modeling and Applicability Domain

## When to Use

Use this skill whenever auditing grouped nanotoxicity data splits, fitting cross-validated multivariate models, attributing feature importance, or gating query predictions by Applicability Domain (AD), including:

- Auditing a train/test split for technical or biological replicate-group overlap, sample-index overlap, or missing `replicate_group_id` values.
- Fitting `GroupKFold` PLS regression with strictly in-fold `StandardScaler`, VIP scores, and group-preserving Monte Carlo permutation testing.
- Fitting `GroupKFold` gradient-boosted regression trees (`GradientBoostingRegressor`) with out-of-fold `shap.TreeExplainer` feature attributions.
- Checking whether query nanoparticles lie inside or outside the calibration PCA Hotelling `T2` and `Q`-residual Applicability Domain before accepting ML predictions.

## Bound FastMCP Tool

- **Tool:** `run_leakage_safe_mva`
- **Backing module:** `nanotox_workbench.mva.modeling`
- **Core functions and result types:**
  - `audit_replicate_leakage(sample_ids, replicate_group_ids, train_indices, test_indices) -> VerificationCheck`
  - `fit_leakage_safe_pls(X, y, groups, *, n_components=2, n_splits=5, n_permutations=100, seed=42, feature_names=None, sample_ids=None, scale=True, pre_scaled=False) -> PLSModelResult`
  - `fit_gbdt_with_shap(X, y, groups, *, n_splits=5, n_estimators=50, max_depth=3, learning_rate=0.1, seed=42, feature_names=None, sample_ids=None) -> GBDTSHAPResult`
  - `evaluate_applicability_domain(X_train, X_query=None, *, n_components=None, alpha=0.05) -> ApplicabilityDomainResult`

### Implemented Methods and Equations

- **Leakage-safe splitting and scaling:** `GroupKFold(n_splits=n_splits)` keeps all samples sharing a `replicate_group_id` in the same fold. `fit_leakage_safe_pls` fits `StandardScaler` inside each training fold via a `Pipeline` and raises `ValueError` if `pre_scaled=True`.
- **PLS metrics and permutation test:**
  - Pooled out-of-fold `q2 = r2_score(y, oof_predictions)` and `cv_rmse = root_mean_squared_error(y, oof_predictions)`.
  - VIP score for feature `j`: `sqrt(p * ((W_unit^2) @ SSY) / sum(SSY))`, where `SSY = sum_i(t_ia^2) * q_a^2`.
  - Group-preserving permutation test (`_permute_grouped_y`): whole-block permutation for equal group sizes or permuted group means with preserved within-group residuals for unequal group sizes; `permutation_p_value = (1 + n_exceed) / (1 + n_permutations)`.
- **GBDT and out-of-fold SHAP:** `GroupKFold` `GradientBoostingRegressor` computes pooled out-of-fold `cv_r2`, `cv_rmse`, validation-fold `shap.TreeExplainer` `shap_values`, and `shap_mean_abs`.
- **Applicability Domain (`evaluate_applicability_domain`):**
  - Fits `StandardScaler` and `PCA` on `X_train` only (default `n_components` covers >= `90%` cumulative calibration variance, capped at `min(n_train - 2, n_features)`).
  - Hotelling `T2 = sum_a(t_a^2 / lambda_a)` tested against the F-distribution prediction limit `t2_limit = (A * (n^2 - 1) / (n * (n - A))) * F_{1 - alpha; A, n - A}`.
  - `Q`-residual `sum_j((z_j - z_hat_j)^2)` tested against the Jackson-Mudholkar limit `q_limit` (with Box scaled chi-squared fallback when `h0 <= 1e-6`).
  - Sets `provenance = ProvenanceBadge.CALIBRATED_ML` when `n_ood == 0` and `ProvenanceBadge.OUT_OF_DOMAIN` when `n_ood > 0`.

## VerificationCheck Failure Modes

`run_leakage_safe_mva` surfaces the following exact `VerificationCheck` `check_name` values emitted by `nanotox_workbench.mva.modeling`:

1. **`mva_group_split_audit`** (`status`: `pass` | `warn` | `fail`)
   - **Mechanism:** Set intersection of sample indices and normalized `replicate_group_ids` between train and test splits, plus missing-ID scan (called directly by `audit_replicate_leakage` and per fold inside `fit_leakage_safe_pls` and `fit_gbdt_with_shap`).
   - **Trigger condition:** `FAIL` if any replicate group or sample index appears in both train and test; `WARN` if any split sample lacks a `replicate_group_id` or either split is empty.
   - **Failure mode surfaced:** Replicates from the same nanomaterial batch spanning train and test leak batch-specific signal and inflate apparent `R2`/`Q2`. (In `fit_leakage_safe_pls` and `fit_gbdt_with_shap`, missing group IDs or a `FAIL` fold audit raise `ValueError`.)
2. **`mva_pls_permutation_test`** (`status`: `pass` | `warn`)
   - **Mechanism:** Group-preserving Monte Carlo permutation test recomputing `GroupKFold` `Q2` with in-fold scaling for each permuted response vector.
   - **Trigger condition:** `WARN` if `permutation_p_value >= 0.05`, `q2 <= 0.0`, or `n_permutations == 0` (test skipped).
   - **Failure mode surfaced:** Apparent `Q2` on small, wide nanotoxicity datasets that does not exceed chance correlation under the grouped null.
3. **`mva_gbdt_cv_performance`** (`status`: `pass` | `warn`)
   - **Mechanism:** Pooled out-of-fold `cv_r2` and `cv_rmse` across `GroupKFold` splits for `GradientBoostingRegressor`.
   - **Trigger condition:** `WARN` if pooled out-of-fold `cv_r2 <= 0.0`.
   - **Failure mode surfaced:** Tree-based model overfitting or lack of generalization across held-out replicate groups.
4. **`applicability_domain_hotelling_t2`** (`status`: `pass` | `fail`)
   - **Mechanism:** Calibration-only PCA computing Hotelling `T2` and `Q`-residual limits at significance `alpha` (default `0.05`).
   - **Trigger condition:** `FAIL` if any query sample exceeds `t2_limit` or `q_limit` (`n_ood > 0`).
   - **Failure mode surfaced:** Extrapolation beyond the calibration feature subspace (high `T2`) or correlation structure (high `Q`); flags `ProvenanceBadge.OUT_OF_DOMAIN` so no unqualified safety verdict is issued.

### Additional Input Validation Guards (`ValueError`)

- Rejects `pre_scaled=True` in `fit_leakage_safe_pls`, non-finite entries in `X`/`y`/`X_train`/`X_query`, missing `groups`, `n_splits < 2` or `n_splits > n_unique_groups`, out-of-range `n_components`, `alpha` outside `(0, 1)`, or `X_train` with fewer than 3 rows.

## Worked-Procedure Checklist

1. Pass raw, unscaled feature matrices (`pre_scaled=False`) together with complete, non-empty `replicate_group_ids` for every sample.
2. Call `run_leakage_safe_mva` to verify `mva_group_split_audit` returns `pass` (`overlapping_groups=0`, `overlapping_samples=0`, `missing_replicate_ids=0`); stop and repair grouping if `fail` or `warn`.
3. For PLS modeling, require `n_permutations > 0` (default `100`) and inspect `q2`, `cv_rmse`, `vip_scores`, and `mva_pls_permutation_test`; treat `warn` (`p_value >= 0.05` or `q2 <= 0`) as unvalidated skill.
4. For GBDT modeling, inspect pooled out-of-fold `cv_r2`, `cv_rmse`, `shap_mean_abs`, and `mva_gbdt_cv_performance`; never interpret feature attributions from a non-generalizing model (`cv_r2 <= 0`).
5. Run Applicability Domain evaluation (`evaluate_applicability_domain`) on all query nanoparticles and inspect `applicability_domain_hotelling_t2`, `ood_t2_flags`, and `ood_q_flags`.
6. Report `calibrated_ml` provenance only for in-domain queries (`n_ood == 0`); if `applicability_domain_hotelling_t2` is `fail`, label affected queries `out_of_domain` and refuse an unqualified safety verdict.
