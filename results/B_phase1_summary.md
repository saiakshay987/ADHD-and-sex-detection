# Person B, Phase 1 summary (metadata only)

All rows are 5-fold CV on the 970 train-dev children (shared folds), mean +- sample SD over folds, F1 weighted 2x for
female-ADHD children. Rows from E10-weights on use `sample_weight='2x'` and `threshold='nested'` unless the description
says otherwise. Generated from `results/rows/*.json` (owner B); the held-out set was never loaded.

## 1. Read this first

* **The metadata gives only a small gain over predicting "positive" for everyone.** The trivial all-positive predictor
  scores ADHD F1 0.850, Sex F1 0.626, project score 0.738. The best metadata models reach ADHD 0.883, Sex 0.637 and
  project score 0.760 (E23-et). The gain is almost entirely ADHD, driven by the SDQ scales (see SHAP below).
* **Sex_F is barely predictable from metadata.** Pooled out-of-fold AUC for Sex_F is 0.52-0.64 for every model, and
  weighted F1 pushes the threshold down until 79-100% of children are predicted female in the zoo and tuned rows. Treat the Sex F1 of these rows as
  a floor that the connectome models (Person C) have to beat, not as a result.
* **Every family and every tweak after the nested threshold is within noise.** From E11-nested (ADHD 0.874) to the
  best row (0.883) the whole spread is 0.009, about one fold SD (0.006-0.020).
* AUC and predicted-positive rates per row: `results/B_phase1_auc.csv`.

## 2. Table 1 rows (owner B)

| Model                                                                                                                                                               | ADHD F1 (weighted)   | Sex F1 (weighted)   | Project score (mean of the two)   |   ADHD accuracy |   Sex accuracy |
|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------|:--------------------|:----------------------------------|----------------:|---------------:|
| E04: Baseline 2: LightGBM, metadata (both targets)                                                                                                                  | 0.857 ± 0.022        | 0.371 ± 0.064       | 0.614 ± 0.032                     |           0.774 |          0.635 |
| E10-both: ADHD LightGBM class_weight=balanced + 2x sample weights (fixed 0.5)                                                                                       | 0.851 ± 0.016        | 0.405 ± 0.052       | 0.628 ± 0.021                     |           0.768 |          0.62  |
| E10-classw: ADHD LightGBM class_weight=balanced, no sample weights (fixed 0.5)                                                                                      | 0.850 ± 0.014        | 0.371 ± 0.064       | 0.611 ± 0.027                     |           0.77  |          0.635 |
| E10-weights: E04 specs + 2x female-ADHD sample weights (fixed 0.5)                                                                                                  | 0.859 ± 0.015        | 0.405 ± 0.052       | 0.632 ± 0.022                     |           0.771 |          0.62  |
| E11-nested: E10-weights setup + nested threshold tuning (inner 4-fold, weighted F1)                                                                                 | 0.874 ± 0.007        | 0.561 ± 0.047       | 0.717 ± 0.025                     |           0.774 |          0.533 |
| E22-catboost: Model zoo: catboost on metadata, both targets (2x weights, nested threshold)                                                                          | 0.880 ± 0.012        | 0.623 ± 0.028       | 0.752 ± 0.019                     |           0.772 |          0.44  |
| E22-et: Model zoo: et on metadata, both targets (2x weights, nested threshold)                                                                                      | 0.881 ± 0.006        | 0.630 ± 0.013       | 0.756 ± 0.008                     |           0.772 |          0.367 |
| E22-knn: Model zoo: knn on metadata, both targets (2x weights, nested threshold)                                                                                    | 0.865 ± 0.005        | 0.628 ± 0.011       | 0.747 ± 0.007                     |           0.747 |          0.374 |
| E22-lda: Model zoo: lda on metadata, both targets (2x weights, nested threshold)                                                                                    | 0.878 ± 0.011        | 0.632 ± 0.023       | 0.755 ± 0.010                     |           0.776 |          0.411 |
| E22-lgbm: Model zoo: lgbm on metadata, both targets (2x weights, nested threshold)                                                                                  | 0.874 ± 0.007        | 0.561 ± 0.047       | 0.717 ± 0.025                     |           0.774 |          0.533 |
| E22-linsvm: Model zoo: linsvm on metadata, both targets (2x weights, nested threshold)                                                                              | 0.882 ± 0.006        | 0.627 ± 0.014       | 0.754 ± 0.009                     |           0.787 |          0.385 |
| E22-lr_en: Model zoo: lr_en on metadata, both targets (2x weights, nested threshold)                                                                                | 0.881 ± 0.010        | 0.637 ± 0.012       | 0.759 ± 0.006                     |           0.784 |          0.403 |
| E22-lr_l1: Model zoo: lr_l1 on metadata, both targets (2x weights, nested threshold)                                                                                | 0.878 ± 0.015        | 0.630 ± 0.029       | 0.754 ± 0.015                     |           0.781 |          0.409 |
| E22-lr_l2: Model zoo: lr_l2 on metadata, both targets (2x weights, nested threshold)                                                                                | 0.882 ± 0.010        | 0.634 ± 0.021       | 0.758 ± 0.012                     |           0.785 |          0.405 |
| E22-rbfsvm: Model zoo: rbfsvm on metadata, both targets (2x weights, nested threshold)                                                                              | 0.867 ± 0.016        | 0.624 ± 0.003       | 0.746 ± 0.009                     |           0.76  |          0.342 |
| E22-rf: Model zoo: rf on metadata, both targets (2x weights, nested threshold)                                                                                      | 0.871 ± 0.012        | 0.630 ± 0.009       | 0.750 ± 0.006                     |           0.77  |          0.379 |
| E22-xgb: Model zoo: xgb on metadata, both targets (2x weights, nested threshold)                                                                                    | 0.875 ± 0.009        | 0.619 ± 0.016       | 0.747 ± 0.008                     |           0.765 |          0.456 |
| E23-catboost: Optuna-tuned catboost on metadata, both targets (nested: 30 trials, inner 3-fold)                                                                     | 0.881 ± 0.009        | 0.629 ± 0.006       | 0.755 ± 0.002                     |           0.779 |          0.366 |
| E23-et: Optuna-tuned et on metadata, both targets (nested: 30 trials, inner 3-fold)                                                                                 | 0.883 ± 0.009        | 0.638 ± 0.004       | 0.760 ± 0.004                     |           0.779 |          0.375 |
| E23-lr_en: Optuna-tuned lr_en on metadata, both targets (nested: 30 trials, inner 3-fold)                                                                           | 0.876 ± 0.008        | 0.634 ± 0.008       | 0.755 ± 0.003                     |           0.777 |          0.404 |
| E23-lr_l2: Optuna-tuned lr_l2 on metadata, both targets (nested: 30 trials, inner 3-fold)                                                                           | 0.877 ± 0.006        | 0.636 ± 0.007       | 0.756 ± 0.004                     |           0.778 |          0.392 |
| E24-meta: Soft voting, metadata only: ADHD ['lr_l2', 'et', 'catboost', 'xgb', 'lgbm']; Sex ['lr_en', 'et', 'rf', 'knn', 'rbfsvm'] (2x, nested)                      | 0.879 ± 0.008        | 0.636 ± 0.005       | 0.757 ± 0.004                     |           0.773 |          0.374 |
| E25-meta: Stacking (cv=5, LR meta-learner), metadata only: ADHD ['lr_l2', 'et', 'catboost', 'xgb', 'lgbm']; Sex ['lr_en', 'et', 'rf', 'knn', 'rbfsvm'] (2x, nested) | 0.877 ± 0.010        | 0.629 ± 0.006       | 0.753 ± 0.008                     |           0.774 |          0.368 |
| E28-brf: BalancedRandomForest, 300 trees (inside fold, no weights, nested threshold)                                                                                | 0.878 ± 0.011        | 0.577 ± 0.054       | 0.727 ± 0.026                     |           0.766 |          0.563 |
| E28-easyens: EasyEnsembleClassifier, 20 estimators (inside fold, no weights, nested threshold)                                                                      | 0.878 ± 0.011        | 0.577 ± 0.054       | 0.728 ± 0.025                     |           0.778 |          0.563 |
| E28-ref: LightGBM metadata, no weights, nested threshold (reference for E28)                                                                                        | 0.870 ± 0.008        | 0.577 ± 0.054       | 0.723 ± 0.023                     |           0.768 |          0.563 |
| E28-under: RandomUnderSampler + LightGBM (inside fold, no weights, nested threshold)                                                                                | 0.861 ± 0.020        | 0.577 ± 0.054       | 0.719 ± 0.023                     |           0.778 |          0.563 |
| E30-4class: Joint 4-class LightGBM on 2*ADHD+Sex_F (female-ADHD 2x), P(ADHD)=P2+P3, P(female)=P1+P3, nested thresholds                                              | 0.873 ± 0.006        | 0.539 ± 0.030       | 0.706 ± 0.016                     |           0.772 |          0.566 |
| PPD-agenorm: E11-nested + age bins and SDQ z-scores within age bin (AgeNormalizer, training fold)                                                                   | 0.877 ± 0.009        | 0.561 ± 0.047       | 0.719 ± 0.022                     |           0.777 |          0.533 |
| PPD-hand: E11-nested + handedness category (left/mixed/right from the EHQ index)                                                                                    | 0.874 ± 0.010        | 0.561 ± 0.047       | 0.718 ± 0.025                     |           0.772 |          0.533 |
| PPD-ratios: E11-nested + 10 documented ratio/interaction features                                                                                                   | 0.876 ± 0.008        | 0.561 ± 0.047       | 0.719 ± 0.021                     |           0.774 |          0.533 |
| PPD-sdq: E11-nested + SDQ cleanup (derived externalizing/internalizing dropped)                                                                                     | 0.876 ± 0.016        | 0.561 ± 0.047       | 0.719 ± 0.027                     |           0.774 |          0.533 |
| PPH-adasyn: ADASYN (k=5, inside fold) + logistic regression on metadata, nested threshold                                                                           | 0.882 ± 0.012        | 0.577 ± 0.054       | 0.729 ± 0.024                     |           0.791 |          0.563 |
| PPH-ref: Logistic regression (L2) on metadata, no weights, nested threshold (reference for PPH)                                                                     | 0.879 ± 0.011        | 0.577 ± 0.054       | 0.728 ± 0.024                     |           0.78  |          0.563 |
| PPH-smote: SMOTE (k=5, inside fold) + logistic regression on metadata, nested threshold                                                                             | 0.880 ± 0.016        | 0.577 ± 0.054       | 0.729 ± 0.023                     |           0.789 |          0.563 |

## 3. What was kept and why

Rule used throughout: a change is kept only if it beats its baseline's mean ADHD F1 by more than the baseline's fold SD
(recorded in `results/B_choices.json`). Otherwise the simpler setting stays.

| Step | Result | Decision |
|---|---|---|
| E10 weights (reference LightGBM, fixed 0.5) | ADHD F1: E04 0.857, weights 0.859, class weights 0.850, both 0.851; Sex F1 0.371 -> 0.405 with sample weights | Not decisive for ADHD. Kept **2x sample weights** (project convention, helps Sex F1). Class weights dropped. |
| E11 nested threshold | ADHD 0.859 -> 0.874 (+0.015, baseline SD 0.015); Sex 0.405 -> 0.561. Per-fold thresholds ADHD 0.23-0.34, Sex 0.20-0.23 (`results/B_E11_thresholds.csv`) | **Kept** (the one decisive step; Sex gain is 3 SDs). |
| PP-D SDQ cleanup / ratios / age-normalisation / handedness | ADHD 0.876 / 0.876 / 0.877 / 0.874 vs 0.874 | None decisive (+0.003 or less). **Base features kept.** |
| E22 model zoo (12 families, both targets) | ADHD 0.865 (kNN) to 0.882 (L2 logistic, linear SVM); Sex 0.561 (default LightGBM) to 0.637 (elastic net) | No family decisively better. Linear models and ExtraTrees lead; default LightGBM is weakest. OOF correlation matrices: `results/B_zoo_corr.csv`, `B_zoo_corr_sex.csv` (linear models correlate about 1.00). |
| E23 Optuna (nested, 30 trials, inner 3-fold) | lr_l2 0.882 -> 0.877, lr_en 0.881 -> 0.876, et 0.881 -> 0.883, catboost 0.880 -> 0.881 | Tuning does not help beyond noise. Final params from one search on all train-dev rows: `results/B_best_params.json`. |
| E24-meta / E25-meta (voting / stacking, 5 diverse families) | 0.879 / 0.877 ADHD; 0.636 / 0.629 Sex | No gain over the best single family. |
| E28 imbalance alternatives | ref 0.870; under-sampling 0.861; EasyEnsemble 0.878; BalancedRF 0.878 | None decisive. |
| PP-H SMOTE / ADASYN (logistic regression) | ref 0.879; SMOTE 0.880; ADASYN 0.882 | None decisive. |
| E30 joint 4-class LightGBM | ADHD 0.873, Sex 0.539 | Not better than separate models; Sex clearly worse. |

**Delivered** (`src/models_adhd.py`):
* `best_adhd_spec()` = tuned ExtraTrees (max_depth 5, min_samples_leaf 20, max_features 0.32, 300 trees), base metadata
  features; justified by **E23-et** (ADHD 0.883 +- 0.009, highest mean ADHD F1 and project score of the single-family
  rows; the simpler L2 logistic regression E22-lr_l2 is 0.882 +- 0.010, so this is a tie). Use `sample_weight='2x'`,
  `threshold='nested'`.
* `best_meta_sex_spec()` = default elastic-net logistic regression; justified by **E22-lr_en** (Sex 0.637 +- 0.012). Tuned
  ExtraTrees has the same Sex F1 (0.638 +- 0.004) but a much worse ranking (AUC 0.57 versus 0.64) and predicts female for
  97% of children, so the linear model is the better input for fusion. Use `sample_weight='2x'`, `threshold='nested'`.
* Running both specs together through `run_cv` (not saved as a row) gave ADHD 0.885, Sex 0.637, score 0.761; this is
  slightly optimistic because the ExtraTrees parameters were tuned on the same rows.

## 4. Analyses

* **A4 subgroup tables** (`results/B_subgroups_phase1.csv`, four groups): inside a single group ADHD precision is trivially
  1.0 in the ADHD groups and 0.0 in the control groups, so the informative columns are recall and the predicted-positive
  rate. Recall in female-ADHD / male-ADHD children: E04 0.845 / 0.897, E11-nested 0.925 / 0.944, PPD-sdq 0.945 / 0.940. The
  price is specificity (male controls: 50% correctly rejected in E04, 36% in E11-nested). A girls-versus-boys view where
  precision is meaningful is in `results/B_subgroups_by_sex_phase1.csv` (for example E11-nested girls: precision 0.73, recall
  0.93, F1 0.82; boys: 0.80 / 0.94 / 0.87).
* **A9 SHAP** (ExtraTrees, 5 folds, `results/B_shap.csv`, `outputs/figures/B/shap_adhd.png`): SDQ hyperactivity (mean |SHAP|
  0.075) dominates, then SDQ externalizing, impact and total difficulties. **Enrol year (0.024) and scan location
  (0.016) rank 5th and 6th**: the model partly uses recruitment site and period, which will not transfer to the competition
  test set (different site and period). Worth checking with `drop_site` in Phase 2.
* **E44** sex-specific models: no benefit (see `results/B_E44.md`).
* **E46 age bins** (`results/B_E46.csv`, E23-et OOF, weighted ADHD F1): <10: 0.877 (n=289); 10-13: 0.902 (n=200); >13: 0.867 (n=200);
  age missing: 0.885 (n=281). Recall is lowest above 13 (0.93 versus 0.98 below 13), but the differences are modest.
* **A12 error analysis** (`results/B_A12_errors.md`, figures in `outputs/figures/B/`): E23-et catches 193 of 200 female-ADHD
  children. The 7 missed ones have very low SDQ scores (hyperactivity 1.7 versus 6.3, total difficulties 5.2 versus 14.4,
  impact 1.8 versus 5.1; they look like controls on the symptom scales). Age, missingness and site do not separate them
  (5 of 7 are from study site 1, which holds 106 of 200). With n = 7 these comparisons are descriptive only.

## 5. Reductions, deviations and problems

* **Environment**: the repository venv is blocked by Windows Application Control and has pandas 3 (the repo requires
  `pandas<3`), so everything ran with the Anaconda Python (pandas 2.3.3, scikit-learn 1.7.2). `shap` was not installed
  there and was installed with pip (`shap` is in requirements.txt). Rows are therefore not guaranteed bit-identical to
  runs in the venv.
* **Checksums**: `data/processed/manifest.json` holds build timings only, so the local files could not be verified
  against shared checksums.
* **E23**: ExtraTrees fixed at 300 trees (zoo: 500) and CatBoost at 100-300 iterations, depth 3-6 (zoo: 300 iterations, depth 4) to
  keep nested tuning affordable; families tuned: lr_l2, et, catboost (the diverse top ADHD families) and lr_en (top Sex family). Each tuned-family row tunes the two targets separately and uses the same family for both.
* **E28 and PP-H** use `sample_weight='none'` because imblearn pipelines cannot take row weights; each has its own
  no-resampling reference row (E28-ref, PPH-ref). EasyEnsemble uses 20 estimators and BalancedRF 300 trees.
* **E10 class weights** are applied to the ADHD LightGBM only; the sex model stays the reference.
* **PPH** classifier is L2 logistic regression (SMOTE needs NaN-free input); one-hot dummies are interpolated like numeric
  columns by SMOTE/ADASYN.
* **E24/E25** use zoo-default members (not tuned), five per target chosen by F1 with a 0.98 OOF-correlation cutoff
  (ADHD: lr_l2, et, catboost, xgb, lgbm; Sex: lr_en, et, rf, knn, rbfsvm).
* Failures: none that left a row missing. The first ensemble run failed because sklearn 1.7's VotingClassifier.fit takes
  `**fit_params` (the harness could not see `sample_weight`); fixed with `SWPipeline`.
