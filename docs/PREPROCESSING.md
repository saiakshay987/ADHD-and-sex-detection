# Preprocessing techniques

Every technique from the plan, where it lives, and whether it may be cached.

- **FITTED**: learns something across children (medians, categories, means, components, thresholds…). It is an sklearn-compatible transformer that must sit inside a `Pipeline` so it is refit on the training rows of every fold. Never precompute it on all data.
- **STATELESS**: computed child by child (or from fixed rules or documented codes), so it may be precomputed and cached in `data/processed/` (`python -m src.build_features`).

Owners: **A** = data, validation and analysis; **B** = ADHD, imbalance and ensemble; **C** = sex and connectome (see `docs/TEAM.md`).

| ID | Class / function | Module | Fitted? | Purpose | Owner |
|---|---|---|---|---|---|
| A1 | `load_raw`, `merge_tables` | `src/data.py` | STATELESS | Merge categorical + quantitative (+ labels) + connectome IDs on `participant_id` (one-to-one, row counts asserted); edges kept in a separate DataFrame with the same index | A |
| A2 | `clean_impossible`, `IMPOSSIBLE_RULES`, `VALID_CODES` | `src/data.py` | STATELESS | Impossible / out-of-range values → NaN (age at scan outside 5–22, codes not in the Data Dictionary, SDQ/EHQ ranges) | A |
| A3 | `find_drop_columns`, `DROP_COLUMNS`, `drop_columns` | `src/data.py` | STATELESS | Constant and ID-like columns (list decided on train-dev; currently empty) | A |
| A4 | `ks_drift`, `chi2_drift`, `adversarial_validation` | `src/data.py` | analysis | Train-vs-test drift on inputs: KS, chi-square (+ unseen levels), LightGBM adversarial AUC | A |
| A5 | `ColumnDropper`, `SITE_COLUMNS` | `src/data.py` | FITTED-safe | One switch to keep or drop enrol year / study site / scan location inside a pipeline | A |
| B1 | `make_imputer('median')`, `make_categorical_imputer` | `src/preprocessing.py` | FITTED | Median (numeric) / most-frequent (categorical) imputation | A |
| B2 | `make_imputer('indicator')` | `src/preprocessing.py` | FITTED | Median imputation + missing-indicator columns (`add_indicator=True`) | A |
| B3 | `make_imputer('native')`, `make_meta_pipeline(kind='tree')` | `src/preprocessing.py` | STATELESS | Leave NaN for LightGBM / XGBoost / CatBoost | A |
| B4 | `make_imputer('knn')` | `src/preprocessing.py` | FITTED | StandardScaler → KNNImputer(k=5) | A |
| B5 | `make_imputer('iterative')` | `src/preprocessing.py` | FITTED | IterativeImputer on metadata, `random_state=SEED` | A |
| B6 | `GroupMedianImputer` | `src/preprocessing.py` | FITTED | Fill by scan-location / site or age-bin medians learned on the training fold | A |
| C1 | `make_encoder('onehot')` | `src/preprocessing.py` | FITTED | `OneHotEncoder(handle_unknown='ignore')` | A |
| C2 | `NativeCategorical`, `make_encoder('native')` | `src/preprocessing.py` | STATELESS | `category` dtype for LightGBM/CatBoost, categories fixed from the Data Dictionary | A |
| C3 | `OrderedCategoryEncoder`, `ORDINAL_ORDERS` | `src/preprocessing.py` | FITTED | Barratt education / occupation → ranks in the documented order | A |
| C4 | `make_encoder('target')` | `src/preprocessing.py` | FITTED | sklearn `TargetEncoder` (cross-fitted in `fit_transform`) | A |
| C5 | `make_encoder('onehot_rare')`, `RareLevelGrouper` | `src/preprocessing.py` | FITTED | Group levels with < 10 training children | A |
| — | `make_meta_pipeline(kind, impute, encode, scale, ...)` | `src/preprocessing.py` | FITTED | Any combination of B, C, G1/G2 in one ColumnTransformer (pandas output) | A |
| D1 | `sdq_cleanup`, `SDQCleaner`, `sdq_sum_check`, `SDQ_DERIVED` | `src/features_meta.py` | STATELESS | Drop SDQ externalizing/internalizing (exact sums of subscales); optional `drop_total` | B |
| D2 | `add_ratio_features`, `RatioFeatures`, `RATIO_FEATURES` | `src/features_meta.py` | STATELESS | 10 documented ratios / interactions (hyperactivity × age, externalizing / APQ, …) | B |
| D3 | `age_bin`, `AgeBinner` / `AgeNormalizer` | `src/features_meta.py` | STATELESS / FITTED | Age bins (<10, 10–13, >13, missing) / SDQ z-scores within age bin from training-fold stats | B |
| D4 | `handedness`, `HandednessCategorizer` | `src/features_meta.py` | STATELESS | Left / mixed / right from the EHQ laterality index (cut-offs ±40) | B |
| E1 | `parse_edge_names`, `edges_to_matrix`, `matrix_to_edges` | `src/connectome.py` | STATELESS | 19,900 edges ↔ 200×200 matrix using the parsed (row, col) names, diagonal 1 | C |
| E2 | `FisherZ`, `fisher_z` | `src/connectome.py` | STATELESS | `arctanh(clip(r, −0.999, 0.999))` | C |
| E3 | `node_stats`, `NodeStats` | `src/connectome.py` | STATELESS | Per region: strength, mean, SD, absolute, positive-only, negative-only strength | C |
| E4 | `TangentSpaceTransformer` | `src/connectome.py` | FITTED | Shrink (1−a)C + aI (a = 0.1) → pyriemann `TangentSpace(metric='riemann')`, reference mean from the training fold | C |
| E5 | `NetworkSummary` | `src/connectome.py` | FITTED | Within/between-network mean connectivity; `'cluster'` = KMeans(k=7) on training-fold region profiles; `'atlas'` off by default (external data needs approval) | C |
| E6 | `graph_metrics` | `src/connectome.py` | STATELESS | Clustering, global efficiency, Louvain modularity, participation at densities 0.1/0.2/0.3 (bctpy, networkx fallback; joblib; cached) | C |
| E7 | `eigen_spectrum` | `src/connectome.py` | STATELESS | Top 50 eigenvalues per matrix | C |
| E8 | `partial_corr_edges` | `src/connectome.py` | STATELESS | Approximate partial correlation from the shrunk correlation matrix | C |
| E9 | `subject_zscore`, `SubjectZScorer` | `src/connectome.py` | STATELESS | Row-wise z-scoring of each child's edges | C |
| — | `ensure_pd`, `zero_edge_count` | `src/connectome.py` | STATELESS | Repair the few non-PD matrices (zero-edge blocks; 4 test children) by eigenvalue clipping, used inside E4/E8; count exact-zero edges | C |
| E10 | `mean_edge_center`, `MeanEdgeCenterer` / `MeanEdgeRegressor` | `src/connectome.py` | STATELESS / FITTED | Remove each child's mean edge / per-edge regression on every child's mean edge (slopes from the training fold) | C |
| F1 | `make_variance_threshold` | `src/selection.py` | FITTED | VarianceThreshold | C |
| F2 | `make_pca` (`PCA_SIZES` = 50/100/200/400) | `src/selection.py` | FITTED | PCA, `random_state=SEED` | C |
| F3 | `make_kbest(k, 'f_classif' \| 'mutual_info')` | `src/selection.py` | FITTED | Univariate SelectKBest | C |
| F4 | `make_l1_selector('l1' \| 'elasticnet')` | `src/selection.py` | FITTED | SelectFromModel(LogisticRegression, saga) | C |
| F5 | `PLSTransformer` | `src/selection.py` | FITTED | PLS x-scores (n_components) | C |
| F6 | `make_ica`, `NMFTransformer` | `src/selection.py` | FITTED | FastICA; NMF on edges shifted to be non-negative | C |
| F7 | `BorutaSelector` | `src/selection.py` | FITTED | BorutaPy + RandomForest, after F3 to ~1,000 edges | C |
| F8 | `StabilitySelector` | `src/selection.py` | FITTED | Keep features selected in ≥ 70% of bootstrap/fold refits; exposes `frequencies_` | C |
| G1 | `make_scaler('standard')` | `src/preprocessing.py` | FITTED | StandardScaler | A |
| G2 | `make_scaler('robust' \| 'quantile')` | `src/preprocessing.py` | FITTED | RobustScaler, QuantileTransformer(output_distribution='normal') | A |
| G3 | `SubjectZScorer`, `subject_zscore` (re-export of E9) | `src/harmonize.py` | STATELESS | Per-child edge z-scoring | C |
| G4 | `FoldSafeComBat` (+ `SiteLocationScale` fallback) | `src/harmonize.py` | FITTED | ComBat (neuroHarmonize) learned on the training fold, covariates site + age, never the label; error on unseen sites | C |
| G5 | `ConfoundRegressor` | `src/harmonize.py` | FITTED | Per-feature OLS on age (+ site dummies), returns residuals | C |
| H1 | `make_holdout`, `make_folds`, `joint_group` | `src/cv.py` | — | Held-out and folds stratified on 2·ADHD + Sex_F | A |
| H2 | `sample_weights` (re-exported in `imbalance.py`) | `src/metrics.py` | STATELESS | Weight 2 for female-ADHD children | B |
| H3 | `balanced_class_weights`, `scale_pos_weight`, `combined_weights` | `src/imbalance.py` | per fold | Class weights from training-fold labels | B |
| H4 | `tune_threshold`, `nested_threshold`, `tune_joint_thresholds` | `src/imbalance.py` | per fold | Threshold grid 0.20–0.80 maximising weighted F1 / project score, on out-of-fold training predictions | B |
| H5 | `calibrate` | `src/calibration.py` | FITTED | CalibratedClassifierCV (isotonic / sigmoid) | A |
| H6 | `make_undersampling_pipeline`, `make_easy_ensemble`, `make_balanced_rf` | `src/imbalance.py` | FITTED | imblearn RandomUnderSampler, EasyEnsemble, BalancedRandomForest | B |
| H7 | `make_smote_pipeline('smote' \| 'adasyn')` | `src/imbalance.py` | FITTED | SMOTE / ADASYN inside imblearn's Pipeline only, on reduced features | B |

## Cached feature sets (`data/processed/`, gitignored)

`python -m src.build_features` rebuilds, for train (NEW) and test, `<name>_<split>.parquet` indexed by `participant_id` (edge-sized tables as float32): `meta_clean` (A1–A3), `labels` (train only), `edges_raw` (E1), `edges_fisherz` (E2), `node_stats` (E3), `graph_metrics` (E6), `eigen_spectrum` (E7), `partial_corr_edges` (E8), `edges_subject_z` (E9), `edges_meanreg` (E10, per-child version). Read them with `src.build_features.load_processed(name, split)`.

## Notes and deviations

- **E10.** "Regress edges on the child's mean edge" inside a single child reduces to subtracting that constant, so that is the cached STATELESS version (`mean_edge_center`). The usual across-children regression (one slope per edge) is `MeanEdgeRegressor` (FITTED).
- **E6.** `bct.modularity_und` crashes with numpy ≥ 2 (ragged-array bug), so modularity uses `bct.community_louvain(seed=SEED)`, which is deterministic. Global efficiency uses scipy shortest paths; it gives the same value as `bct.efficiency_wei` (checked in `tests/test_connectome.py`) and is about 30× faster. If bctpy is missing, networkx (clustering + Louvain) is used.
- **G4.** neuroHarmonize installs and `harmonizationLearn` is used as-is. `harmonizationApply` builds a wrong design matrix when the new batch does not contain every training site, so `FoldSafeComBat.transform` applies the learned parameters (B̂, pooled variance, γ*, δ*) directly; on the training data it reproduces `harmonizationLearn`'s output to 1e-8. Missing site → training-mode site, missing age → training median. Site column default: `MRI_Track_Scan_Location`. The per-site location/scale fallback (`backend='simple'`) is used automatically if neuroHarmonize cannot be imported.
- **Test site.** Test children come almost entirely from study site 4 and include study site 5, which never occurs in training. ComBat on `Basic_Demos_Study_Site` would therefore fail on test by design; harmonize on scan location (test uses locations 3 and 4, both seen in training).
- **Invalid test matrices.** 4 test children have large blocks of edges stored as exactly 0, and their matrices have negative eigenvalues (down to −36), so shrinkage alone cannot make them positive-definite. `ensure_pd` clips their eigenvalues and rescales them to unit diagonal; every other matrix passes through unchanged.
- **SMOTE / ADASYN** only on reduced features (metadata, PCA or selected edges), never on the raw 19,900 edges.
