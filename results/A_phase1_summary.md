# Person A, Phase 1 summary (metadata preprocessing, validation, statistics)

All rows: `run_cv`, owner A, 970 train-dev children, the 5 shared folds, mean ± SD over folds. The held-out set was never loaded. Rows from P1 on use 2x weights and nested thresholds; E02, E03 and E31-fixed use fixed 0.5 thresholds (E02 and E03 also no weights).

## 1. Reference point: predicting everyone positive

Predicting every child as ADHD and as female scores **0.738 ± 0.001** (ADHD F1 0.850, Sex F1 0.626) with the project weights. This is far above E02 (0.425, the most-frequent-class dummy predicts male for Sex_F) and explains much of every P1 number: the nested threshold for Sex_F sits at the lower edge of the grid (0.20, i.e. everyone predicted female) in 93 of 165 fold fits of the nested rows. Read each score as a gain over 0.738, not over 0.425 or E03.

## 2. Table 1 (all A rows)

| Row | Description | Weights / threshold | ADHD F1 | Sex F1 | Project score | ADHD acc | Sex acc |
|---|---|---|---|---|---|---|---|
| E02 | Dummy: most frequent class, metadata | none / fixed | 0.850 ± 0.001 | 0.000 ± 0.000 | 0.425 ± 0.001 | 0.685 | 0.657 |
| E02-allpos | Baseline: predict every child ADHD and female | none / fixed | 0.850 ± 0.001 | 0.626 ± 0.002 | 0.738 ± 0.001 | 0.685 | 0.343 |
| E03 | Baseline 1: logistic regression, metadata | none / fixed | 0.874 ± 0.021 | 0.357 ± 0.019 | 0.615 ± 0.018 | 0.800 | 0.664 |
| E17-lgbm-indicator | LightGBM, metadata, median imputation + missing indicators; 2x weights, nested thresholds, both targets | 2x / nested | 0.872 ± 0.009 | 0.585 ± 0.033 | 0.728 ± 0.015 | 0.768 | 0.542 |
| E17-lgbm-median | LightGBM, metadata, median imputation; 2x weights, nested thresholds, both targets | 2x / nested | 0.871 ± 0.012 | 0.569 ± 0.027 | 0.720 ± 0.012 | 0.770 | 0.539 |
| E17-lgbm-native | LightGBM, metadata, native NaN; 2x weights, nested thresholds, both targets | 2x / nested | 0.874 ± 0.007 | 0.561 ± 0.047 | 0.717 ± 0.025 | 0.774 | 0.533 |
| E17-lr-indicator | Logistic regression, metadata, median imputation + missing indicators; 2x weights, nested thresholds, both targets | 2x / nested | 0.881 ± 0.015 | 0.634 ± 0.010 | 0.757 ± 0.005 | 0.778 | 0.402 |
| E17-lr-median | Logistic regression, metadata, median imputation; 2x weights, nested thresholds, both targets | 2x / nested | 0.882 ± 0.010 | 0.634 ± 0.021 | 0.758 ± 0.012 | 0.785 | 0.405 |
| E18-drop | LightGBM, metadata, site/year/scan columns dropped; 2x weights, nested thresholds, both targets | 2x / nested | 0.875 ± 0.006 | 0.564 ± 0.022 | 0.720 ± 0.012 | 0.771 | 0.545 |
| E18-keep | LightGBM, metadata, site/year/scan columns kept; 2x weights, nested thresholds, both targets | 2x / nested | 0.874 ± 0.007 | 0.561 ± 0.047 | 0.717 ± 0.025 | 0.774 | 0.533 |
| E18-lr-drop | Logistic regression, metadata, site/year/scan columns dropped; 2x weights, nested thresholds, both targets | 2x / nested | 0.880 ± 0.012 | 0.643 ± 0.006 | 0.762 ± 0.004 | 0.782 | 0.402 |
| E18-lr-keep | Logistic regression, metadata, site/year/scan columns kept; 2x weights, nested thresholds, both targets | 2x / nested | 0.882 ± 0.010 | 0.634 ± 0.021 | 0.758 ± 0.012 | 0.785 | 0.405 |
| E29-lgbm-isotonic | LightGBM, metadata as E17-lgbm-indicator, calibration isotonic (cv=3); 2x weights, nested thresholds, both targets | 2x / nested | 0.881 ± 0.005 | 0.632 ± 0.006 | 0.756 ± 0.003 | 0.774 | 0.363 |
| E29-lgbm-native-isotonic | LightGBM, metadata native NaN and categoricals, calibration isotonic (cv=3); 2x weights, nested thresholds, both targets | 2x / nested | 0.876 ± 0.012 | 0.630 ± 0.005 | 0.753 ± 0.006 | 0.771 | 0.356 |
| E29-lgbm-native-sigmoid | LightGBM, metadata native NaN and categoricals, calibration sigmoid (cv=3); 2x weights, nested thresholds, both targets | 2x / nested | 0.876 ± 0.013 | 0.629 ± 0.007 | 0.753 ± 0.007 | 0.769 | 0.359 |
| E29-lgbm-none | LightGBM, metadata as E17-lgbm-indicator, calibration none (cv=3); 2x weights, nested thresholds, both targets | 2x / nested | 0.872 ± 0.009 | 0.585 ± 0.033 | 0.728 ± 0.015 | 0.768 | 0.542 |
| E29-lgbm-sigmoid | LightGBM, metadata as E17-lgbm-indicator, calibration sigmoid (cv=3); 2x weights, nested thresholds, both targets | 2x / nested | 0.871 ± 0.005 | 0.629 ± 0.005 | 0.750 ± 0.003 | 0.764 | 0.374 |
| E29-lr-isotonic | Logistic regression, metadata as E18-lr-drop, calibration isotonic (cv=3); 2x weights, nested thresholds, both targets | 2x / nested | 0.879 ± 0.009 | 0.640 ± 0.007 | 0.760 ± 0.004 | 0.780 | 0.388 |
| E29-lr-none | Logistic regression, metadata as E18-lr-drop, calibration none (cv=3); 2x weights, nested thresholds, both targets | 2x / nested | 0.880 ± 0.012 | 0.643 ± 0.006 | 0.762 ± 0.004 | 0.782 | 0.402 |
| E29-lr-sigmoid | Logistic regression, metadata as E18-lr-drop, calibration sigmoid (cv=3); 2x weights, nested thresholds, both targets | 2x / nested | 0.884 ± 0.012 | 0.636 ± 0.005 | 0.760 ± 0.006 | 0.788 | 0.372 |
| E31-fixed | fixed thresholds, metadata as E18-lr-drop (meta-lr-median-onehot-standard-nosite); 2x weights, both targets | 2x / fixed | 0.877 ± 0.014 | 0.508 ± 0.039 | 0.693 ± 0.022 | 0.791 | 0.620 |
| E31-joint | joint thresholds, metadata as E18-lr-drop (meta-lr-median-onehot-standard-nosite); 2x weights, both targets | 2x / joint | 0.880 ± 0.012 | 0.643 ± 0.006 | 0.762 ± 0.004 | 0.782 | 0.402 |
| E31-nested | nested thresholds, metadata as E18-lr-drop (meta-lr-median-onehot-standard-nosite); 2x weights, both targets | 2x / nested | 0.880 ± 0.012 | 0.643 ± 0.006 | 0.762 ± 0.004 | 0.782 | 0.402 |
| PPB-lgbm-group | LightGBM, metadata, median by scan location; 2x weights, nested thresholds, both targets | 2x / nested | 0.879 ± 0.011 | 0.551 ± 0.031 | 0.715 ± 0.013 | 0.776 | 0.529 |
| PPB-lgbm-iterative | LightGBM, metadata, IterativeImputer; 2x weights, nested thresholds, both targets | 2x / nested | 0.873 ± 0.010 | 0.589 ± 0.044 | 0.731 ± 0.026 | 0.770 | 0.552 |
| PPB-lgbm-knn | LightGBM, metadata, KNN imputation (k=5); 2x weights, nested thresholds, both targets | 2x / nested | 0.878 ± 0.007 | 0.563 ± 0.018 | 0.721 ± 0.011 | 0.776 | 0.526 |
| PPB-lr-group | Logistic regression, metadata, median by scan location; 2x weights, nested thresholds, both targets | 2x / nested | 0.881 ± 0.009 | 0.633 ± 0.022 | 0.757 ± 0.010 | 0.784 | 0.409 |
| PPB-lr-iterative | Logistic regression, metadata, IterativeImputer; 2x weights, nested thresholds, both targets | 2x / nested | 0.883 ± 0.015 | 0.641 ± 0.011 | 0.762 ± 0.008 | 0.790 | 0.413 |
| PPB-lr-knn | Logistic regression, metadata, KNN imputation (k=5); 2x weights, nested thresholds, both targets | 2x / nested | 0.879 ± 0.011 | 0.632 ± 0.023 | 0.756 ± 0.012 | 0.780 | 0.422 |
| PPC-lgbm-native | LightGBM, metadata, nominal columns as native categoricals; 2x weights, nested thresholds, both targets | 2x / nested | 0.874 ± 0.007 | 0.561 ± 0.047 | 0.717 ± 0.025 | 0.774 | 0.533 |
| PPC-lgbm-onehot | LightGBM, metadata, nominal columns as one-hot; 2x weights, nested thresholds, both targets | 2x / nested | 0.875 ± 0.010 | 0.566 ± 0.024 | 0.720 ± 0.009 | 0.779 | 0.539 |
| PPC-lgbm-ordinal | LightGBM, metadata, nominal columns as ordinal integer codes; 2x weights, nested thresholds, both targets | 2x / nested | 0.877 ± 0.010 | 0.567 ± 0.036 | 0.722 ± 0.018 | 0.777 | 0.536 |
| PPC-lgbm-target | LightGBM, metadata, nominal columns target-encoded (cross-fitted); 2x weights, nested thresholds, both targets | 2x / nested | 0.874 ± 0.015 | 0.560 ± 0.040 | 0.717 ± 0.026 | 0.774 | 0.527 |
| PPC-lr-onehot | Logistic regression, metadata, nominal columns as one-hot; 2x weights, nested thresholds, both targets | 2x / nested | 0.882 ± 0.010 | 0.634 ± 0.021 | 0.758 ± 0.012 | 0.785 | 0.405 |
| PPC-lr-ordinal | Logistic regression, metadata, nominal columns as ordinal integer codes; 2x weights, nested thresholds, both targets | 2x / nested | 0.879 ± 0.013 | 0.643 ± 0.005 | 0.761 ± 0.007 | 0.788 | 0.416 |
| PPC-lr-rare | Logistic regression, metadata, rare-level grouping then one-hot; 2x weights, nested thresholds, both targets | 2x / nested | 0.879 ± 0.015 | 0.632 ± 0.026 | 0.755 ± 0.015 | 0.785 | 0.403 |
| PPG-lr-quantile | Logistic regression, metadata, QuantileTransformer (normal); 2x weights, nested thresholds, both targets | 2x / nested | 0.878 ± 0.011 | 0.618 ± 0.023 | 0.748 ± 0.015 | 0.772 | 0.387 |
| PPG-lr-robust | Logistic regression, metadata, RobustScaler; 2x weights, nested thresholds, both targets | 2x / nested | 0.880 ± 0.011 | 0.639 ± 0.010 | 0.760 ± 0.006 | 0.781 | 0.405 |

Rows recorded with uncommitted src/experiments changes: none. Identical rows by construction (same spec and settings, kept because the plan lists them separately): E17-lgbm-native = E18-keep = PPC-lgbm-native; E17-lr-median = E18-lr-keep = PPC-lr-onehot; E18-lr-drop = E29-lr-none = E31-nested; E29-lgbm-none = E17-lgbm-indicator.

Figure: `outputs/figures/A/fig1_scores_draft.png`. Caption: Project score of 38 experiments, mean over the 5 shared cross-validation folds of the training-development children (bars) with +/- 1 SD over folds (error bars). The score is the mean of the weighted F1 for ADHD and for Sex_F (female-ADHD children weigh 2). Highest mean: PPB-lr-iterative (0.762).

## 3. Recommendation (RECOMMENDED_META in src/preprocessing.py)

Rule: a variant replaces the family default only if it beats the default's mean project score under the same settings by more than one fold SD of the default row. Same-settings defaults: lgbm = E17-lgbm-native (native NaN, native categoricals), lr = E17-lr-median (median, one-hot, standard scaler).

| Family | Choice | Evidence (variant minus default; default SD) |
|---|---|---|
| lgbm | impute native | indicator +0.0109, median +0.0024, KNN +0.0030, iterative +0.0138, group -0.0023; none above 0.0248 |
| lgbm | encode native | one-hot +0.0030, ordinal +0.0043, target -0.0010; none above 0.0248 |
| lgbm | site columns dropped | E18-drop +0.0021 (not worse than E18-keep); design decision, see below |
| lgbm | calibration isotonic | E29-lgbm-native-isotonic +0.0355 and sigmoid +0.0352 (above 0.0248); on the indicator spec isotonic +0.0278, sigmoid +0.0218 over E29-lgbm-none. Corrected t-test vs default p = 0.14; Brier ADHD 0.173 -> 0.152, Sex 0.253 -> 0.234 |
| lr | impute median, encode one-hot, scale standard | iterative +0.0040, indicator -0.0008, KNN -0.0026, group -0.0012; ordinal +0.0031, rare -0.0027; robust +0.0014, quantile -0.0101; none above 0.0121 |
| lr | site columns dropped | E18-lr-drop +0.0034 (not worse than E18-lr-keep; below 0.0121); design decision, see below |
| lr | calibration none | isotonic -0.0020, sigmoid -0.0016 against E29-lr-none; Brier ADHD 0.149 -> 0.151, Sex 0.227 -> 0.225 |

No variant is significant after Holm correction (`results/A_paired_tests_phase1.csv`, smallest corrected p = 1.00); the lgbm calibration choice is the only one above the one-SD rule and its uncorrected p is 0.06 to 0.14. Everything else is within noise, which is why the defaults stay.

**Design decision (site columns).** `drop_site=True` for both families in RECOMMENDED_META: enrol year, study site and scan location are dropped because the competition test children come from other years and sites. Train-only evidence: E18-drop and E18-lr-drop are not worse than E18-keep and E18-lr-keep in CV (+0.002 lgbm, +0.003 lr), and E42 leave-one-site-out shows no benefit from keeping the columns. The adversarial-validation check (AUC 1.00 with these columns, 0.83 without) used only the INPUTS of the unlabeled competition test set, never its labels; this must be disclosed in the report. It is a design decision, not a learned parameter.

**Caution (sex target).** On metadata the Sex_F gain over the all-female prediction is small (best lr Sex F1 0.643 vs 0.626), and calibrated lgbm reaches its score by moving the threshold to the same all-female regime (Sex accuracy 0.356; all-female accuracy is 0.343). The sex signal has to come from the connectome.

## 4. Statistical analyses

**A7 permutation test (n_perm = 100, the (ADHD, Sex_F) label pair shuffled across children, same folds; smallest possible p = 1/101 = 0.0099).**

| Model | Settings | Metric | Observed | Null mean ± SD | p |
|---|---|---|---|---|---|
| E03 spec (LR median/one-hot/standard) | none / fixed | f1_adhd | 0.874 | 0.834 ± 0.005 | 0.010 |
| E03 spec (LR median/one-hot/standard) | none / fixed | f1_sex | 0.357 | 0.114 ± 0.046 | 0.010 |
| E03 spec (LR median/one-hot/standard) | none / fixed | score | 0.615 | 0.474 ± 0.023 | 0.010 |
| E03 spec (LR median/one-hot/standard) | 2x / nested | f1_adhd | 0.882 | 0.849 ± 0.001 | 0.010 |
| E03 spec (LR median/one-hot/standard) | 2x / nested | f1_sex | 0.634 | 0.620 ± 0.004 | 0.010 |
| E03 spec (LR median/one-hot/standard) | 2x / nested | score | 0.758 | 0.734 ± 0.002 | 0.010 |
| best meta spec (E18-lr-drop: meta-lr-median-onehot-standard-nosite-adhd) | 2x / nested | f1_adhd | 0.880 | 0.849 ± 0.001 | 0.010 |
| best meta spec (E18-lr-drop: meta-lr-median-onehot-standard-nosite-adhd) | 2x / nested | f1_sex | 0.643 | 0.621 ± 0.004 | 0.010 |
| best meta spec (E18-lr-drop: meta-lr-median-onehot-standard-nosite-adhd) | 2x / nested | score | 0.762 | 0.735 ± 0.002 | 0.010 |

All project-score p-values are at the minimum, but under 2x/nested the null mean is already 0.734 (the null model also learns the all-positive thresholds), so the real gain is about 0.025. Sex F1 is separated from its null too (0.634 vs 0.620 ± 0.004 for the E03 spec, null maximum 0.630), so the metadata carries a real but small Sex_F signal of about +0.014 F1.

**A8 corrected paired t-tests** (Nadeau-Bengio, per-fold project scores, 4 degrees of freedom): `results/A_paired_tests_phase1.csv`, two comparison types (`vs_E03`, `vs_family_default_same_settings`). Every P1+ row beats E03 (corrected p <= 0.016, Holm <= 0.046), but that comparison also changes weights and thresholds. Against the same-settings family defaults no row has p < 0.05.

**E31 threshold method check.** E31-fixed / -nested / -joint on E18-lr-drop: 0.693 ± 0.022 / 0.762 ± 0.004 / 0.762 ± 0.004. With this metric each F1 depends only on its own threshold, so nested and joint share the optimum. Confirmed on the tuning data of every fold: identical thresholds in 5 of 5 folds, identical tuning objective in 5 of 5, and the two rows have identical per-fold thresholds and scores. Any difference could only come from tie-breaking (nested prefers the threshold closest to 0.5, joint the first grid maximum); none occurred. The Sex_F threshold is at the 0.20 grid edge in 3 of 5 folds (see section 1).

**E40 repeated CV** (5 x 5-fold, joint-label stratification, P1 settings; `A_repeated_cv_phase1.csv`):

| Model | Mean score (25 folds) | SD over 25 folds | SD of 5 repeat means |
|---|---|---|---|
| E03 spec | 0.7579 | 0.0111 | 0.0011 |
| E18-lr-drop spec | 0.7579 | 0.0080 | 0.0026 |
| best meta spec now (PPB-lr-iterative) | 0.7596 | 0.0081 | 0.0015 |

The three specs differ by 0.002, so the ranking among the LR variants in the single split is noise.

**E42 leave-one-site-out** (best meta spec PPB-lr-iterative; `A_loso_phase1.csv`):

| Site columns | Site | n | Project score |
|---|---|---|---|
| kept | 1 | 518 | 0.762 |
| kept | 2 | 10 | 0.794 |
| kept | 3 | 342 | 0.744 |
| kept | 4 | 100 | 0.753 |
| dropped | 1 | 518 | 0.769 |
| dropped | 2 | 10 | 0.756 |
| dropped | 3 | 342 | 0.748 |
| dropped | 4 | 100 | 0.739 |
| kept: mean over sites / size-weighted | | | 0.763 / 0.755 |
| dropped: mean over sites / size-weighted | | | 0.753 / 0.758 |

Site 2 has 10 children (not interpretable). Unseen sites score about the same as the random folds (0.74 to 0.77), again close to the 0.738 reference, with no clear benefit from keeping or dropping the site columns.

**E47 learning curve** (PPB-lr-iterative; `A_learning_curve_phase1.csv`, figure `learning_curve_draft.png`):

| Training children | Project score |
|---|---|
| 155 | 0.7490 ± 0.0084 |
| 310 | 0.7518 ± 0.0098 |
| 465 | 0.7539 ± 0.0099 |
| 620 | 0.7557 ± 0.0089 |
| 776 | 0.7621 ± 0.0079 |

The curve rises only 0.013 from 155 to 776 children, so more rows alone would not change the metadata result much.

**PP-A drift** (`A_drift.csv`, reused from the EDA saved results): adversarial AUC metadata (all) 1.00; metadata without site/scan/year 0.83; connectome node stats (1,200) 0.73; connectome raw edges (19,900) 0.77.

## 5. Reductions, failures, deviations

- No run was reduced: the longest job (A7, 100 permutations x 3 models) took 13 minutes in total.
- `PPC-lr-ordinal` first crashed: an inner fold had a race level unseen in training, which the ordinal encoder turned into NaN and LogisticRegression rejects. Fixed in `meta_spec` (median imputation after the ordinal encoder, logistic regression only); a test now covers unseen levels for every encoder. The other rows are unaffected (the fix touches only that combination). The row's recorded commit differs from the others for that reason.
- Rows added beyond the plan (cheap, needed for the recommendation): `E18-lr-keep` and `E18-lr-drop` (site decision for logistic regression) and `E29-lgbm-native-isotonic` / `-sigmoid` (calibration of the exact recommended lgbm preprocessing; the planned E29 rows calibrated the indicator variant).
- E42 and A7 use the best row at the time (E18-lr-drop for A7, PPB-lr-iterative for E40/E42/E47); the two differ by 0.0006, far inside noise. E40 also includes the E18-lr-drop spec.
- E47 runs each fold through `cross_validate_specs` with a two-fold frame (fold 0 = the real validation fold, fold 1 = the training subsample, discarded), so no new CV loop was written.
- No shared harness file was changed. The `TargetEncoder` FutureWarning (sklearn 1.9, `random_state`) is filtered in `experiments/A/common.py`; `make_encoder` still passes `random_state`.
- `A8` was run twice (after P2 and at the end); the CSV holds the final run with every A row.
- `bootstrap_ci` (A5) is implemented and unit-tested on synthetic data only; it was not run on any real predictions.
