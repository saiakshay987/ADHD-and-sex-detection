# EDA report: WiDS Datathon 2025 (ADHD and sex)

Source: `notebooks/00_eda.ipynb` (executed, with outputs). Key numbers are in `outputs/eda_summary.json`; figures are in `outputs/figures/eda/`.

**Analysis rules.** The 20% held-out set (`outputs/holdout_ids.csv`) and the 5 folds (`results/folds.csv`) were created before any label-related analysis. Everything that uses labels (feature-label association, missingness vs label, group differences, connectome difference maps, PCA coloured by label) uses the **970 train-dev children only**. Drift analyses compare train-dev inputs with test inputs, without labels.

## 1. Which training release: NEW vs OLD

| Check | Result |
|---|---|
| Rows | NEW 1,213, OLD 1,213, TEST 304 |
| IDs / column names | identical ID sets; identical metadata and edge column names (NEW = OLD = TEST) |
| Labels | `ADHD_Outcome` and `Sex_F` identical for every child |
| Metadata values | never differ when both releases have a value. OLD stores **744 missing values as 0** (NEW has 1,115 NaN, OLD 371). TEST uses NaN like NEW. |
| Connectome scale | edge SD NEW 0.251, TEST 0.257, **OLD 0.046**; mean \|edge\| NEW 0.200, TEST 0.205, OLD 0.035; SD of the per-child mean edge NEW 0.026, TEST 0.041, OLD 0.0002 |
| NEW vs OLD edges, same child | per-child correlation median 0.40 (range −0.01 to 0.52); 99.7% of children still match their own OLD row best |
| Closer to TEST | KS on per-child edge SD: NEW vs TEST 0.06, OLD vs TEST 1.00 |

**Decision: TRAIN_NEW** (the default in `load_raw`). OLD is the same children with a different connectome pipeline and with "missing" coded as 0 (for example, a missing parent education reads as "less than 7th grade"). NEW matches TEST in both respects. Figure: `01_new_vs_old_edges.png`.

## 2. Shapes, dtypes, alignment, duplicates

- Train: 1,213 children × 9 categorical + 18 quantitative columns + 2 labels; 19,900 edges. Test: 304 children, same columns, no labels.
- Every file has the same ID set (no ID missing from any file); IDs are 12-character strings; no duplicated IDs; no child in both train and test; no duplicated metadata or edge rows.
- Categorical codes are stored as floats when a column has NaN. No constant or ID-like column on train-dev and no constant edge (`DROP_COLUMNS = []`).

## 3. Class balance

| Group | Full train | Train-dev | Held-out |
|---|---|---|---|
| male-control | 216 (17.8%) | 173 | 43 |
| female-control | 166 (13.7%) | 133 | 33 |
| male-ADHD | 581 (47.9%) | 464 | 117 |
| female-ADHD (weight 2) | 250 (20.6%) | 200 | 50 |
| ADHD = 1 | 831 (68.5%) | 664 | 167 |
| Sex_F = 1 | 416 (34.3%) | 333 | 83 |
| n | 1,213 | 970 | 243 |

Folds: 5 × 194 children, each within one child of the train-dev group proportions. ADHD is the majority class (positives 2.2:1), while females are the minority (1:1.9). Figure: `02_class_balance.png`.

## 4. Missing values (train-dev vs test)

| Column | Train-dev % | Test % |
|---|---|---|
| Age at scan | **28.97** | **0.00** |
| Barratt P2 occupation / education | 18.87 / 16.60 | 13.82 / 11.84 |
| Race / ethnicity | 4.74 / 4.02 | 1.97 / 0.99 |
| Barratt P1 occupation / education | 2.78 / 1.44 | 0.33 / 0.33 |
| Colour vision | 1.65 | 2.96 |
| EHQ | 0.93 | 0.33 |
| All SDQ columns (missing together) | 0.93 | **9.87** |
| All APQ columns (missing together) | 0.93 | **4.93** |
| Scan location | 0.21 | 0.00 |

- 495 of 970 train-dev children are complete. The most common patterns are age only (204), parent 2 occupation + education (81), age + parent 2 (34) and race + ethnicity (14). SDQ and APQ items are missing as blocks, and so are the parent 2 items (heatmap: `03_missingness.png`).
- **Missingness vs label (chi-square, train-dev).** Missing race and missing ethnicity are associated with **fewer ADHD diagnoses** (ethnicity: 41% ADHD if missing vs 70% if present, p < 0.001; race: 46% vs 70%, p = 0.001). No other column's missingness relates to ADHD or sex (all p > 0.2).
- **Age at scan.** It is missing for 28.9% of train-dev at a similar rate in every site (24–31%), every enrol year (25–32%) and every label group (27–31%), and missingness is unrelated to ADHD (p = 0.43) or sex (p = 0.996). It is missing in 0% of test, so a missing-age indicator can never fire on test. Two training children have age = 0 (placeholder; set to NaN by A2). Valid ages range 5.4–21.5 years (train-dev) and 7.0–21.6 (test), with medians 10.8 vs 10.2 (KS 0.08). Figure: `04_age_at_scan.png`.

## 5. Impossible or out-of-range values

Rules are listed in `src/data.py::IMPOSSIBLE_RULES` and `VALID_CODES`.
- Age at scan = 0: 2 training children → NaN.
- EHQ: **52 test children have ±100.05**, outside [−100, 100]. Test EHQ values are on a scale about 1.0005× train (the most common values are 100.05 / 93.38 / 66.70 / 86.71 in test vs 100 / 86.67 / 93.34 / 73.34 in train), so this is a rounding/scaling artefact; A2 clips |EHQ| ≤ 100.5 back to ±100.
- All category codes are within the Data Dictionary lists; all SDQ scores are within their documented ranges.
- Kept as plausible but worth knowing: colour-vision score 0 for 6 children and < 10 for 41 (colour-vision deficiency is real). APQ minima are below the textbook item-count minima (e.g. poor monitoring 5), and the dictionary gives no ranges, so they are kept.

## 6. Distributions

- **Skew (train-dev):** colour vision −4.9 (most children score 14/14; 175 extreme low outliers by the 3×IQR rule), APQ corporal punishment +1.9 (28 extreme outliers), EHQ −1.6 (mostly right-handed; 16 outliers). The other scales are moderate (|skew| < 1). Figure: `05_numeric_distributions.png`.
- **Rare levels (< 10 train-dev children):** race codes 10 (9), 4 (8), 11 (6) and 7 (2); P1 education 3 (5); P1 occupation 10 (5); P2 education 3 (4); enrol year 2020 (4). Study site 2 has only 10 train-dev children and scan location 4 has 31.
- **Levels in test that never appear in train:** enrol years 2021–2023 (301 of 304 test children) and study site 5 (3 test children).

## 7. Feature-label association (train-dev)

Point-biserial r for numeric features, Cramér's V for categorical ones, including the stateless engineered features (D2–D4). Figure: `06_feature_label_association.png`.

The raw-metadata Pearson correlation heatmap (nominal fields one-hot encoded) is `outputs/figures/eda/06b_metadata_target_correlations.png`. Among raw metadata features, ADHD correlates most with SDQ hyperactivity (r = 0.56) and externalizing (r = 0.51); the largest absolute correlation with sex is hyperactivity (r = −0.16). These are associations, not causal feature contributions.

- **ADHD:** SDQ hyperactivity r = 0.56, hyperactivity × age 0.51, SDQ externalizing 0.51, externalizing / (APQ involvement + positive parenting) 0.49, SDQ total difficulties 0.47, externalizing / (APQ ID + PM) 0.46, hyperactivity / age 0.46, SDQ impact 0.40, then the other SDQ scales (0.19–0.29). The site-related columns also rank: scan location V = 0.17 and enrol year r = 0.16.
- **Sex_F:** every association is weak. The strongest are externalizing − internalizing r = −0.17, hyperactivity −0.16, hyperactivity share −0.16 (girls are rated less hyperactive), prosocial +0.12 and colour vision +0.12 (colour-vision deficiency is X-linked and rarer in girls). The metadata alone will not predict sex well; the connectome must carry it.

## 8. Redundancy

- No pair of metadata columns has |r| ≥ 0.95 and no column is an exact duplicate.
- **SDQ composites are exact sums** in all 961 complete train-dev rows: externalizing = conduct + hyperactivity; internalizing = emotional + peer; total difficulties = emotional + conduct + hyperactivity + peer. High but not perfect pairs: hyperactivity–externalizing 0.90, total–externalizing 0.88.

## 9. Train vs test drift (inputs only)

- **Categorical (chi-square, Cramér's V):** enrol year 0.995, study site 0.82, scan location 0.72; parent occupation/education 0.18–0.22 (test parents are more educated); race 0.15.
- **Numeric (KS):** enrol year 0.99; then APQ corporal punishment 0.20, APQ other discipline 0.16, colour vision 0.16, APQ positive parenting 0.11. The SDQ scales and age show no significant shift (KS ≤ 0.09). Figure: `07_drift_univariate.png`.
- **Adversarial validation (LightGBM, train-dev = 0 vs test = 1, 5-fold AUC):**

| Inputs | AUC | Top features |
|---|---|---|
| All metadata | **1.000** | enrol year, study site, scan location, age, APQ OPD |
| Metadata without site / scan / year | **0.83** | age at scan, EHQ, P2 occupation, APQ OPD, colour vision, APQ scales |
| Connectome node statistics (1,200) | 0.73 | positive / total strength of a few regions |
| Connectome raw edges (19,900) | 0.77 | scattered single edges |

The test set comes from a different site and period (study site 4 + 5, 2021–2023), so as expected the site/year columns separate train from test perfectly. Without them, metadata AUC is still 0.83: age is missing only in train, and the EHQ scale, APQ and parent-education distributions differ. The connectome is also shifted (AUC 0.73–0.77). Figure: `08_adversarial_validation.png`.

## 10. Connectome

- **Layout.** Column names parse to all 19,900 (row < col) pairs of a 200×200 matrix; the file order happens to be row-major upper triangle, but the code always parses names. Rebuilt matrices are exactly symmetric with a unit diagonal.
- **Values.** No NaN; train range −0.88 to 0.96, test −0.91 to 0.98. Edges are centred near 0 (mean 0.023, SD 0.25); 4.3% exceed 0.5. No |r| > 0.999, so the Fisher z clip barely matters.
- **Exact-zero edges.** 4 training children have 199 or 397 edges exactly 0 (one or two whole regions without signal). 4 test children have 397, 1,564, 4,675 and 11,385 zero edges.
- **Positive-definiteness.** Every training matrix is positive-definite (smallest eigenvalue 0.015–0.076, median 0.043), so shrinkage 0.1 gives eigenvalues ≥ 0.11. **4 test matrices are not** (smallest eigenvalues −7.4, −8.0, −8.6, −36.4), and they are exactly the test children with many zero edges. Shrinkage alone cannot fix those, so `ensure_pd` (eigenvalue clipping, then rescaling to unit diagonal) repairs these matrices, and only these, inside E4 and E8. Figure: `09_edge_values_eigenvalues.png`.
- **Mean matrix.** It has a clear block structure: strongly positive within-module blocks and weak or negative between-module connectivity. There is also a second diagonal offset by about 100 regions, which suggests regions 0–99 and 100–199 are homologous left/right hemisphere parcels. Figure: `10_mean_matrix_and_site.png`.
- **Mean edge per child by site.** Train-dev medians are 0.013 (site 1), 0.025 (site 2, n = 10), 0.014 (site 3) and 0.016 (site 4); the differences are not significant (Kruskal p = 0.49). Test medians are 0.023 (site 4) and 0.046 (site 5, n = 3), which is higher than training site 4: the global-connectivity level shifts with the release/period.
- **Group differences (train-dev, Welch t per edge, BH-FDR).**
  - Female − male: 270 edges with p < 0.001 (≈ 20 expected by chance) and **169 edges with FDR q < 0.05**; the largest mean difference is 0.097 in Fisher z. Node strength differs in 3 regions (FDR), with |Cohen's d| up to 0.24.
  - ADHD − control: 47 edges with p < 0.001 (≈ 20 expected) and **0 edges with FDR q < 0.05**; the largest difference is 0.072. No region's strength differs (|d| ≤ 0.15).
  - Figures: `11_connectome_difference_maps.png`, `12_node_strength_differences.png`.
- **PCA (Fisher z, fitted on train-dev).** PC1 explains 4.9% and PC2 2.9%. PC1 mostly tracks the child's mean edge (r = 0.71). PCs are unrelated to ADHD (p = 0.94 / 0.30) and only weakly related to sex (p = 0.02 / 0.05); sites overlap. Test children projected on the same axes are shifted toward higher PC1 (higher mean connectivity), and one test child with many zero edges is a clear outlier. Figure: `13_edge_pca.png`.

## 11. Implications for preprocessing

| Finding | Steps that address it |
|---|---|
| OLD codes missing as 0 and has a different connectome scale; NEW matches TEST | A1 `load_raw(version='new')` default |
| Age = 0 placeholder; test EHQ ±100.05 | A2 `clean_impossible` (age outside 5–22 → NaN; EHQ clipped to ±100) |
| No constant / ID-like columns | A3 `DROP_COLUMNS = []` (re-check on new data with `find_drop_columns`) |
| Site / scan / year separate train from test perfectly (AUC 1.00); enrol years 2021–23 and site 5 unseen | A4 drift utilities; A5 `ColumnDropper(SITE_COLUMNS)` (dropping them should be the default to test); C1/C5 `handle_unknown='ignore'`; C2 fixed category lists; G4 harmonizes on scan location (all test locations seen) and raises on unseen sites |
| Age missing 29% in train, 0% in test, unrelated to labels | B1/B4/B5/B6 imputation (B6 by site or age bin); avoid relying on an age missing-indicator (B2), which never fires on test |
| Race/ethnicity missingness relates to ADHD | B2 missing indicators or "NaN as own level" in C1 (one-hot keeps NaN as a level in the indicator / native setting) |
| SDQ/APQ missing as blocks, more often in test (9.9% / 4.9%) | B3 native NaN for boosted trees; B4/B5 multivariate imputers |
| Skewed colour vision, APQ CP, EHQ; outliers | G2 RobustScaler / QuantileTransformer; tree models |
| Rare race / education / occupation / year levels | C5 `min_frequency=10` / `RareLevelGrouper`; C3 ordered ranks for Barratt codes |
| SDQ composites are exact sums | D1 drops externalizing / internalizing (`drop_total=True` for linear models) |
| ADHD signal is in SDQ hyperactivity / externalizing, modulated by age and parenting | D2 ratios (hyperactivity × age, externalizing / APQ), D3 `AgeNormalizer` |
| Sex signal is weak in the metadata (|r| ≤ 0.17) | E-features from the connectome carry the sex signal (169 FDR edges) |
| Matrices PD in train, 4 invalid test matrices with zero-edge blocks | E4/E8 shrinkage + `ensure_pd`; `zero_edge_count` as a quality flag |
| PC1 ≈ global mean connectivity, higher in test | E9 per-child z-scoring, E10 mean-edge removal, G5 confound regression |
| Site/release shift of the connectome (AUC 0.73–0.77) | G4 FoldSafeComBat, G5 ConfoundRegressor, E2 Fisher z, F2 PCA |
| Thousands of noisy edges, few significant ones | F1–F8 selection inside each fold (F3 then F7/F8 for stability) |
| ADHD 68.5% vs female 34.3%; female-ADHD weighted 2× | H1 joint stratification, H2 sample weights, H3 class weights, H4 threshold tuning, H6/H7 resampling |
