---
name: mva-leakage-safe-modeling
description: Audit replicate-group train/test leakage, fit GroupKFold in-fold-scaled PLS (VIP and permutation test) and GBDT with out-of-fold SHAP, and gate predictions with PCA Hotelling T2 and Q-residual applicability domain via run_leakage_safe_mva.
license: Apache-2.0
---

# Leakage-Safe Multivariate Modeling and Applicability Domain

## When to Use

Apply this skill when auditing batch-grouped data splits, fitting cross-validated chemometric or tree-based regression models, computing feature attributions, or testing query nanoparticles against a calibration applicability domain (AD):

- Checking candidate train/test partitions for technical or biological replicate overlap, sample-index overlap, or missing `replicate_group_id` labels.
- Fitting `GroupKFold` partial least squares (PLS) regression with in-fold `StandardScaler` preprocessing, VIP scores, and group-preserving permutation tests.
- Fitting `GroupKFold` gradient-boosted regression trees (`GradientBoostingRegressor`) with out-of-fold `shap.TreeExplainer` attributions in Python.
- Testing whether query nanoparticles fall inside the calibration PCA Hotelling `T2` and Jackson-Mudholkar `Q`-residual applicability domain before issuing model-based predictions.

## Bound MCP Tool

- **Tool:** `run_leakage_safe_mva` (fits `fit_leakage_safe_pls` across `GroupKFold` splits and runs `audit_replicate_leakage` on every fold)
- **Backing module:** `nanotox_workbench.mva.modeling`
- **Python module functions and result types (including Python-only GBDT/SHAP and AD helpers):**
  - `audit_replicate_leakage(sample_ids, replicate_group_ids, train_indices, test_indices) -> VerificationCheck`
  - `fit_leakage_safe_pls(X, y, groups, *, n_components=2, n_splits=5, n_permutations=100, seed=42, feature_names=None, sample_ids=None, scale=True, pre_scaled=False) -> PLSModelResult` *(invoked by MCP tool)*
  - `fit_gbdt_with_shap(X, y, groups, *, n_splits=5, n_estimators=50, max_depth=3, learning_rate=0.1, seed=42, feature_names=None, sample_ids=None) -> GBDTSHAPResult` *(Python API only)*
  - `evaluate_applicability_domain(X_train, X_query=None, *, groups=None, n_components=None, alpha=0.05) -> ApplicabilityDomainResult` *(Python API only)*

### Implemented Methods and Equations

- **Grouped splitting and in-fold scaling:** `GroupKFold(n_splits=n_splits)` keeps all observations sharing a `replicate_group_id` within the same fold. `fit_leakage_safe_pls` fits `StandardScaler` inside each training fold via a scikit-learn `Pipeline` and raises `ValueError` when `pre_scaled=True`.
- **PLS diagnostics and permutation test:**
  - Pooled out-of-fold `q2 = r2_score(y, oof_predictions)` and `cv_rmse = root_mean_squared_error(y, oof_predictions)`.
  - Feature VIP score `j`: `sqrt(p * ((W_unit^2) @ SSY) / sum(SSY))`, with `SSY = sum_i(t_ia^2) * q_a^2`.
  - Group-preserving permutation test (`_permute_grouped_y`): permutes intact group blocks when group sizes match, or permutes group means while retaining within-group residuals when sizes differ; `permutation_p_value = (1 + n_exceed) / (1 + n_permutations)`.
- **Out-of-fold GBDT and SHAP:** `GroupKFold` `GradientBoostingRegressor` evaluates pooled out-of-fold `cv_r2`, `cv_rmse`, validation-fold `shap.TreeExplainer` `shap_values`, and `shap_mean_abs`.
- **Applicability Domain (`evaluate_applicability_domain`):**
  - Fits `StandardScaler` and `PCA` exclusively on `X_train` (default `n_components` captures `>= 90%` cumulative calibration variance, capped at `min(n_train - 2, n_features)`).
  - When `groups` is supplied, collapses `X_train` to replicate-group centroids before fitting so `n` reflects independent synthesis batches or molecules rather than technical replicates (requires `>= 3` unique non-empty groups).
  - Hotelling `T2 = sum_a(t_a^2 / lambda_a)` compared against the F-distribution limit `t2_limit = (A * (n^2 - 1) / (n * (n - A))) * F_{1 - alpha; A, n - A}`.
  - Squared prediction error (`Q`-residual) `sum_j((z_j - z_hat_j)^2)` compared against the Jackson-Mudholkar threshold `q_limit` (falling back to a Box scaled chi-squared limit if `h0 <= 1e-6`).
  - Assigns `provenance = ProvenanceBadge.CALIBRATED_ML` when `n_ood == 0` and `ProvenanceBadge.OUT_OF_DOMAIN` when `n_ood > 0`.

## VerificationCheck Failure Modes

`nanotox_workbench.mva.modeling` emits four `VerificationCheck` identifiers:

1. **`mva_group_split_audit`** (`status`: `pass` | `warn` | `fail`)
   - **Mechanism:** Computes set intersections of sample indices and normalized `replicate_group_ids` across train and validation splits and scans for blank group IDs (run directly via `audit_replicate_leakage` and per fold inside `fit_leakage_safe_pls` and `fit_gbdt_with_shap`).
   - **Trigger condition:** `FAIL` if any replicate group or sample index appears in both splits; `WARN` if any observation lacks a `replicate_group_id` or either split is empty.
   - **Diagnostic meaning:** Splitting replicates of one synthesis batch across training and test sets leaks batch-level noise and artificially inflates `R2` and `Q2` (`fit_leakage_safe_pls` and `fit_gbdt_with_shap` raise `ValueError` on missing group IDs or a failed fold audit).
2. **`mva_pls_permutation_test`** (`status`: `pass` | `warn`)
   - **Mechanism:** Recomputes `GroupKFold` `Q2` with in-fold scaling across group-permuted response vectors.
   - **Trigger condition:** `WARN` when `permutation_p_value >= 0.05`, `q2 <= 0.0`, or `n_permutations == 0`.
   - **Diagnostic meaning:** Flags PLS fits whose cross-validated `Q2` is indistinguishable from chance correlation on small or wide descriptor matrices.
3. **`mva_gbdt_cv_performance`** (`status`: `pass` | `warn`)
   - **Mechanism:** Evaluates pooled out-of-fold `cv_r2` and `cv_rmse` across `GroupKFold` folds for `GradientBoostingRegressor`.
   - **Trigger condition:** `WARN` when `cv_r2 <= 0.0`.
   - **Diagnostic meaning:** Indicates that the tree ensemble fails to generalize across held-out synthesis batches, rendering its SHAP rankings uninformative.
4. **`applicability_domain_hotelling_t2`** (`status`: `pass` | `fail`)
   - **Mechanism:** Projects query rows into the calibration-only PCA space and tests Hotelling `T2` and `Q`-residuals at level `alpha` (default `0.05`).
   - **Trigger condition:** `FAIL` whenever one or more query samples exceed `t2_limit` or `q_limit` (`n_ood > 0`).
   - **Diagnostic meaning:** Query particles depart from the calibration feature span (elevated `T2`) or inter-feature covariance (elevated `Q`); sets `ProvenanceBadge.OUT_OF_DOMAIN` so downstream reporting refuses an unqualified verdict.

### Input Validation Guards (`ValueError`)

- Rejects `pre_scaled=True` in `fit_leakage_safe_pls`, non-finite values in `X`/`y`/`X_train`/`X_query`, missing `groups`, `n_splits < 2` or `n_splits > n_unique_groups`, out-of-bounds `n_components`, `alpha` outside `(0, 1)`, and `X_train` matrices with fewer than 3 rows.

## Worked-Procedure Checklist

1. Supply raw, unscaled feature matrices (`pre_scaled=False`) paired with complete, non-empty `replicate_group_ids` for all rows.
2. Call `run_leakage_safe_mva` and confirm every `mva_group_split_audit` entry returns `pass` (`overlapping_groups=0`, `overlapping_samples=0`, `missing_replicate_ids=0`); fix batch grouping before modeling if `fail` or `warn` occurs.
3. Keep `n_permutations > 0` (default `100`) for PLS and check `q2`, `cv_rmse`, `vip_scores`, and `mva_pls_permutation_test`; treat `warn` (`p_value >= 0.05` or `q2 <= 0`) as lacking predictive skill.
4. When fitting nonlinear baselines via `fit_gbdt_with_shap` in Python, check `cv_r2`, `cv_rmse`, and `mva_gbdt_cv_performance`, and refrain from interpreting `shap_mean_abs` if `cv_r2 <= 0`.
5. Run `evaluate_applicability_domain` in Python for all query nanoparticles (when passing `groups` to fit limits on batch centroids, query batch centroids as well so calibration and query `Q`-residual variances match) and inspect `applicability_domain_hotelling_t2`, `ood_t2_flags`, and `ood_q_flags`.
6. Assign `calibrated_ml` provenance only to in-domain queries (`n_ood == 0`); whenever `applicability_domain_hotelling_t2` fails, badge affected queries `out_of_domain` and refuse an unqualified safety verdict.
