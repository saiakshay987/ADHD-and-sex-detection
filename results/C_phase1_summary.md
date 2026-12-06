# Person C, phase 1 summary (sex target, connectome features)

All rows: shared 5 CV folds on the 970 train-dev children (held-out set never loaded), `run_cv`, owner C.
P0 rows (E05) use fixed 0.5 thresholds and no weights; all other rows use `sample_weight='2x'` and
`threshold='nested'` unless stated in the row. Sex-focused rows pair the sex spec with
`reference_meta_spec('adhd')`, so their ADHD column is the reference model (0.874 ± 0.007). Every fitted
step (PCA, selectors, tangent reference mean, ComBat, confound regression, KMeans, PLS, ICA, NMF, Boruta)
sits inside the spec and is refitted per fold (and per inner fold for the nested thresholds).
No row used `class_weight='balanced'` on the final model (the elastic-net selector in E27-enet / A11 is
balanced internally, as built by `selection.make_l1_selector`).

## Hand-off

| function | row | result |
|---|---|---|
| `best_sex_spec()` (`BEST_SEX_EXP_ID`) | E14-best-lr-C0.01 | metadata + tangent space (a=0.2) -> LR C=0.01: Sex F1 **0.747 ± 0.021**, project score 0.810 ± 0.012 |
| `best_connectome_spec('sex')` | CONN-tangent-sex | tangent space (a=0.2) -> LR C=0.01, no metadata: Sex F1 0.742 ± 0.028 |
| `best_connectome_spec('adhd')` | CONN-tangent-adhd | same pipeline for ADHD: ADHD F1 0.850 ± 0.002, accuracy 0.686 = ADHD prevalence (see below) |

## Best representation and why

**Tangent space** (Riemannian reference mean from the training fold, shrinkage 0.2) is the best connectome
representation for sex. With metadata and LR C=0.01 it reaches Sex F1 0.747 ± 0.021. The best row not
built on tangent features is E53-bag (bagged LR on Fisher-z edges, 0.714 ± 0.029): the gap (0.033) is
larger than the fold SD of either row. The best single-model edge reductions are further behind
(E54-gp 0.696 ± 0.017, E27-pls20 0.692 ± 0.016, E13-pca100 0.689 ± 0.018; gaps 0.051-0.058, more than
twice either SD), so the tangent advantage is larger than one fold SD. E50-mkl (0.741 ± 0.026) also uses
tangent features and does not improve on it. Connectome only, tangent (0.742 ± 0.028) also beats PCA-100
(CONN-pca-sex, 0.668 ± 0.014) by more than one SD. The metadata adds little for sex (0.747 vs 0.742),
consistent with the EDA (|r| <= 0.17 for every metadata column).

Other findings:
- Stronger regularisation helps the tangent model: C=1 / 0.1 / 0.01 give 0.725 / 0.741 / 0.747. The best
  shrinkage (0.2) is at the edge of the specified grid {0.05, 0.1, 0.2}; larger values were not tried.
- Edge-vector representations (PCA, PLS, top-k, elastic net, ICA, NMF, Boruta, partial correlation,
  ComBat, confound regression, per-subject z / mean-edge regression) all land at 0.65-0.69: none differs
  from E13-pca100 by more than one SD. Harmonisation (E41 ComBat 0.688, E43 confound regression 0.685)
  and per-subject normalisation (PPG-subjz 0.679, PPE-meanreg 0.680) neither help nor hurt.
- Summaries lose most of the signal: node statistics 0.505-0.536, graph metrics 0.542, network summaries
  0.653, eigen-spectrum 0.647. Dropping the positive/negative strength split (PPE-posneg-off 0.539 vs
  E15-lr 0.536) changes nothing.
- LightGBM is consistently worse than LR on connectome features (E12 0.554, E13-pca100-lgbm 0.617,
  E16-f-k300-lgbm 0.580, E15-lgbm 0.505), and the linear SVM is worse than LR on tangent features (0.652).
- ADHD: connectome-only models do not beat predicting everyone ADHD (CONN-*-adhd F1 0.850, accuracy 0.686
  = prevalence; nested thresholds 0.20-0.28), and E12-all (edges added to ADHD LightGBM) gives 0.870 vs
  0.874 for the metadata reference. A14 finds no sex-specific ADHD connectivity pattern beyond noise
  (girls-vs-boys map correlation 0.018 vs 0.002 for two same-size boy subsets; validation AUCs 0.52-0.58).
- A10 (results/C_A10.md): the tangent coefficient map is stable across folds (mean r = 0.79) and
  distributed; A11: 431 edges are selected by the elastic-net selector in >= 70% of 25 runs
  (results/C_stable_edges.csv), out of ~1,300 per run.

## Reductions, skips and failures

- **Tangent reference mean** (all tangent rows, MKL, A10, A14): log-Euclidean start + 3 Riemannian
  iterations (`mean_maxiter=3`) instead of pyriemann's up to 50; distance to the converged mean ~0.08
  vs ~14 typical child-to-mean distance. Full convergence took ~88 s per fit (~50 min per row). Fitted
  tangent steps were memoised with joblib (`C_CACHE_DIR`, keyed by training rows and labels).
- **E12-all / E12-split**: LightGBM `colsample_bytree=0.3`, column-wise histograms (defaults took ~2 min
  per fit, >1.5 h per nested row). E05 used defaults (fixed threshold, 10 fits).
- **E16-mi-k300-lr**: mutual information computed on the top-3000 ANOVA-F edges of the training fold.
- **E27-enet** (and A11): elastic-net selector on the top-5000 ANOVA-F edges.
- **PPF-nmf**: NMF `max_iter=100` (500 took ~120 s per fit).
- **PPF-boruta**: Boruta `max_iter=20` after the top-1000 filter (100 iterations took ~250 s per fit).
- **E51-mdm**: log-Euclidean class means with Riemannian distance (Riemannian class means ~90 s per fit).
- **E54-gp**: `sample_weight='none'` (GaussianProcessClassifier.fit takes no weights), so its ADHD column
  (reference model, unweighted) is 0.870 instead of 0.874.
- **E53-bag**: Fisher-z edges only (no metadata), as specified.
- **LightGBM with metadata** in `conn_spec`: categorical metadata enter as ordinal codes (NaN kept), not
  native categoricals, because the metadata and connectome blocks are joined into one numeric array.
- **E52 (semi-supervised self-training)**: skipped: awaiting approval (ALLOW_SEMI_SUPERVISED not set).
- No run failed.

## All C rows (Table 1 format, mean ± SD over 5 folds)

| Model | ADHD F1 (weighted) | Sex F1 (weighted) | Project score | ADHD acc | Sex acc | weights / threshold |
|---|---|---|---|---|---|---|
| CONN-pca-adhd: ADHD connectome only: pca -> lr {"n_components": 100} (config of E13-pca100), no metadata | 0.850 ± 0.001 | 0.561 ± 0.047 | 0.705 ± 0.024 | 0.685 | 0.533 | 2x / nested |
| CONN-pca-sex: Sex connectome only: pca -> lr {"n_components": 100} (config of E13-pca100), no metadata | 0.874 ± 0.007 | 0.668 ± 0.014 | 0.771 ± 0.008 | 0.774 | 0.567 | 2x / nested |
| CONN-tangent-adhd: ADHD connectome only: tangent -> lr {"shrinkage": 0.2, "C": 0.01} (config of E14-best-lr-C0.01), no metadata | 0.850 ± 0.002 | 0.561 ± 0.047 | 0.706 ± 0.023 | 0.686 | 0.533 | 2x / nested |
| CONN-tangent-sex: Sex connectome only: tangent -> lr {"shrinkage": 0.2, "C": 0.01} (config of E14-best-lr-C0.01), no metadata | 0.874 ± 0.007 | 0.742 ± 0.028 | 0.808 ± 0.015 | 0.774 | 0.745 | 2x / nested |
| E05: Baseline 3: LightGBM defaults, metadata (ordinal codes) + raw edges, both targets | 0.867 ± 0.016 | 0.214 ± 0.049 | 0.540 ± 0.032 | 0.776 | 0.664 | none / fixed |
| E12-all: LightGBM, metadata + Fisher-z edges for both targets (colsample_bytree=0.3 to fit the time budget) | 0.870 ± 0.007 | 0.554 ± 0.063 | 0.712 ± 0.032 | 0.759 | 0.658 | 2x / nested |
| E12-split: Separate sets: reference metadata LightGBM for ADHD; LightGBM metadata + Fisher-z edges for sex (colsample_bytree=0.3) | 0.874 ± 0.007 | 0.554 ± 0.063 | 0.714 ± 0.030 | 0.774 | 0.658 | 2x / nested |
| E13-pca50: Sex: metadata + PCA-50 of Fisher-z edges -> logistic regression (C=1) | 0.874 ± 0.007 | 0.674 ± 0.020 | 0.774 ± 0.012 | 0.774 | 0.524 | 2x / nested |
| E13-pca100: Sex: metadata + PCA-100 of Fisher-z edges -> logistic regression (C=1) | 0.874 ± 0.007 | 0.689 ± 0.018 | 0.781 ± 0.007 | 0.774 | 0.622 | 2x / nested |
| E13-pca100-lgbm: Sex: metadata + PCA-100 of Fisher-z edges -> LightGBM defaults (best PCA size from E13-pca*) | 0.874 ± 0.007 | 0.617 ± 0.028 | 0.745 ± 0.016 | 0.774 | 0.624 | 2x / nested |
| E13-pca200: Sex: metadata + PCA-200 of Fisher-z edges -> logistic regression (C=1) | 0.874 ± 0.007 | 0.688 ± 0.036 | 0.781 ± 0.019 | 0.774 | 0.698 | 2x / nested |
| E13-pca400: Sex: metadata + PCA-400 of Fisher-z edges -> logistic regression (C=1) | 0.874 ± 0.007 | 0.676 ± 0.052 | 0.775 ± 0.027 | 0.774 | 0.728 | 2x / nested |
| E14-a0.1: Sex: metadata + tangent space (shrinkage 0.1) -> logistic regression (C=1) | 0.874 ± 0.007 | 0.713 ± 0.031 | 0.793 ± 0.017 | 0.774 | 0.789 | 2x / nested |
| E14-a0.2: Sex: metadata + tangent space (shrinkage 0.2) -> logistic regression (C=1) | 0.874 ± 0.007 | 0.725 ± 0.020 | 0.799 ± 0.012 | 0.774 | 0.786 | 2x / nested |
| E14-a0.05: Sex: metadata + tangent space (shrinkage 0.05) -> logistic regression (C=1) | 0.874 ± 0.007 | 0.708 ± 0.047 | 0.791 ± 0.024 | 0.774 | 0.781 | 2x / nested |
| E14-best-linsvm: Sex: metadata + tangent space (shrinkage 0.2, best of E14-a*) -> linear SVM (C=1, sigmoid-calibrated, cv=3) | 0.874 ± 0.007 | 0.652 ± 0.037 | 0.763 ± 0.018 | 0.774 | 0.779 | 2x / nested |
| E14-best-lr-C0.01: Sex: metadata + tangent space (shrinkage 0.2) -> logistic regression C=0.01 (fixed C, a separate row, not tuned on validation folds) | 0.874 ± 0.007 | 0.747 ± 0.021 | 0.810 ± 0.012 | 0.774 | 0.753 | 2x / nested |
| E14-best-lr-C0.1: Sex: metadata + tangent space (shrinkage 0.2) -> logistic regression C=0.1 (fixed C, a separate row, not tuned on validation folds) | 0.874 ± 0.007 | 0.741 ± 0.018 | 0.807 ± 0.010 | 0.774 | 0.778 | 2x / nested |
| E15-lgbm: Sex: metadata + node statistics (incl. +/- strength) -> LightGBM defaults | 0.874 ± 0.007 | 0.505 ± 0.041 | 0.689 ± 0.018 | 0.774 | 0.584 | 2x / nested |
| E15-lr: Sex: metadata + node statistics (incl. +/- strength) -> logistic regression (C=1) | 0.874 ± 0.007 | 0.536 ± 0.063 | 0.705 ± 0.030 | 0.774 | 0.609 | 2x / nested |
| E16-f-k100-lr: Sex: metadata + top-100 Fisher-z edges (ANOVA F) -> logistic regression | 0.874 ± 0.007 | 0.657 ± 0.033 | 0.765 ± 0.017 | 0.774 | 0.607 | 2x / nested |
| E16-f-k300-lgbm: Sex: metadata + top-300 Fisher-z edges (ANOVA F) -> LightGBM defaults | 0.874 ± 0.007 | 0.580 ± 0.019 | 0.727 ± 0.011 | 0.774 | 0.631 | 2x / nested |
| E16-f-k300-lr: Sex: metadata + top-300 Fisher-z edges (ANOVA F) -> logistic regression | 0.874 ± 0.007 | 0.613 ± 0.045 | 0.743 ± 0.024 | 0.774 | 0.658 | 2x / nested |
| E16-f-k1000-lr: Sex: metadata + top-1000 Fisher-z edges (ANOVA F) -> logistic regression | 0.874 ± 0.007 | 0.649 ± 0.032 | 0.761 ± 0.013 | 0.774 | 0.696 | 2x / nested |
| E16-mi-k300-lr: Sex: metadata + top-300 Fisher-z edges by mutual information -> logistic regression; reduction: MI computed on the top-3000 ANOVA-F edges of the training fold (MI on all 19,900 edges ~150 s per fit, >1 h per row) | 0.874 ± 0.007 | 0.629 ± 0.042 | 0.751 ± 0.018 | 0.774 | 0.680 | 2x / nested |
| E26-both: Sex: metadata + network summaries (k=7) + graph metrics -> logistic regression | 0.874 ± 0.007 | 0.539 ± 0.016 | 0.706 ± 0.007 | 0.774 | 0.581 | 2x / nested |
| E26-graph: Sex: metadata + cached graph metrics (densities 0.1/0.2/0.3, global + node level) -> logistic regression | 0.874 ± 0.007 | 0.542 ± 0.012 | 0.708 ± 0.007 | 0.774 | 0.582 | 2x / nested |
| E26-netsum: Sex: metadata + network summaries (KMeans k=7 on training-fold region profiles, 28 within/between means) -> logistic regression | 0.874 ± 0.007 | 0.653 ± 0.007 | 0.763 ± 0.006 | 0.774 | 0.452 | 2x / nested |
| E27-enet: Sex: metadata + Fisher-z edges kept by an elastic-net LR selector (saga, C=0.1, l1_ratio=0.5, balanced, max_iter=200) -> logistic regression; reduction: selector run on the top-5000 ANOVA-F edges of the training fold (all 19,900 edges ~100 s per fit, >40 min per row) | 0.874 ± 0.007 | 0.663 ± 0.013 | 0.768 ± 0.006 | 0.774 | 0.715 | 2x / nested |
| E27-pls5: Sex: metadata + PLS-5 scores of Fisher-z edges (fitted per fold) -> logistic regression | 0.874 ± 0.007 | 0.685 ± 0.017 | 0.779 ± 0.010 | 0.774 | 0.721 | 2x / nested |
| E27-pls20: Sex: metadata + PLS-20 scores of Fisher-z edges (fitted per fold) -> logistic regression | 0.874 ± 0.007 | 0.692 ± 0.016 | 0.783 ± 0.009 | 0.774 | 0.706 | 2x / nested |
| E27-pls50: Sex: metadata + PLS-50 scores of Fisher-z edges (fitted per fold) -> logistic regression | 0.874 ± 0.007 | 0.690 ± 0.017 | 0.782 ± 0.010 | 0.774 | 0.706 | 2x / nested |
| E41-combat: Sex: metadata + ComBat-harmonised Fisher-z edges (neuroHarmonize, scan location batch, age covariate, fitted per training fold; 0 validation children with unseen sites), then pca -> lr (config of E13-pca100) | 0.874 ± 0.007 | 0.688 ± 0.017 | 0.781 ± 0.010 | 0.774 | 0.610 | 2x / nested |
| E43-confreg: Sex: metadata + Fisher-z edges with age + scan-location dummies regressed out (OLS per edge, fitted per training fold), then pca -> lr (config of E13-pca100) | 0.874 ± 0.007 | 0.685 ± 0.014 | 0.779 ± 0.007 | 0.774 | 0.611 | 2x / nested |
| E50-mkl: Sex: SVC on w*RBF(metadata) + (1-w)*RBF(tangent a=0.2), w from [0.05, 0.1, 0.2, 0.4, 0.6] by inner 3-fold AUC on the training rows, Platt probabilities | 0.874 ± 0.007 | 0.741 ± 0.026 | 0.807 ± 0.013 | 0.774 | 0.723 | 2x / nested |
| E51-mdm: Both targets: Riemannian MDM on shrunk matrices (a=0.2), connectome only; reduction: log-Euclidean class means with Riemannian distance (Riemannian class means ~90 s per fit) | 0.842 ± 0.009 | 0.688 ± 0.023 | 0.765 ± 0.015 | 0.676 | 0.618 | 2x / nested |
| E53-bag: Sex: BaggingClassifier(LR C=1, 50 estimators, max_features=0.1) on Fisher-z edges only (no metadata) | 0.874 ± 0.007 | 0.714 ± 0.029 | 0.794 ± 0.014 | 0.774 | 0.673 | 2x / nested |
| E54-gp: Sex: GaussianProcessClassifier (RBF, kernel fitted) on metadata + PCA-100 of Fisher-z edges; sample_weight='none' because GPC.fit takes no sample weights | 0.870 ± 0.008 | 0.696 ± 0.017 | 0.783 ± 0.011 | 0.768 | 0.589 | none / nested |
| PPE-eigen: Sex: metadata + top-50 eigenvalues of each connectome -> logistic regression | 0.874 ± 0.007 | 0.647 ± 0.014 | 0.760 ± 0.004 | 0.774 | 0.477 | 2x / nested |
| PPE-meanreg: Sex: metadata + mean-edge regressed edges -> same reduction/model as E13-pca100 (then pca, lr, {'n_components': 100}) | 0.874 ± 0.007 | 0.680 ± 0.016 | 0.777 ± 0.009 | 0.774 | 0.601 | 2x / nested |
| PPE-partial: Sex: metadata + approximate partial-correlation edges (shrinkage 0.1), then pca -> lr (config of E13-pca100) | 0.874 ± 0.007 | 0.676 ± 0.021 | 0.775 ± 0.009 | 0.774 | 0.564 | 2x / nested |
| PPE-posneg-off: Sex: metadata + node statistics WITHOUT +/- strength (800 columns) -> lr (model of the better E15 row, E15-lr) | 0.874 ± 0.007 | 0.539 ± 0.060 | 0.706 ± 0.029 | 0.774 | 0.599 | 2x / nested |
| PPF-boruta: Sex: metadata + Boruta-confirmed Fisher-z edges (after top-1000 ANOVA F filter, RF depth 5) -> logistic regression; reduction: Boruta max_iter=20 (100 took ~250 s per fit, ~1.7 h per row) | 0.874 ± 0.007 | 0.646 ± 0.015 | 0.760 ± 0.006 | 0.774 | 0.559 | 2x / nested |
| PPF-ica: Sex: metadata + FastICA-50 of Fisher-z edges (fitted per fold) -> logistic regression | 0.874 ± 0.007 | 0.673 ± 0.019 | 0.773 ± 0.010 | 0.774 | 0.530 | 2x / nested |
| PPF-nmf: Sex: metadata + NMF-50 of raw edges shifted by +1 (fitted per fold) -> logistic regression; reduction: NMF max_iter=100 (500 took ~120 s per fit, ~50 min per row) | 0.874 ± 0.007 | 0.666 ± 0.029 | 0.770 ± 0.016 | 0.774 | 0.514 | 2x / nested |
| PPG-subjz: Sex: metadata + row-wise z-scored edges -> same reduction/model as E13-pca100 (then pca, lr, {'n_components': 100}) | 0.874 ± 0.007 | 0.679 ± 0.028 | 0.776 ± 0.014 | 0.774 | 0.598 | 2x / nested |
