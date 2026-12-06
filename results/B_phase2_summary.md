# Person B, Phase 2b summary: analyses on FINAL, submission, E45 and E25

Train-dev children only (970), 5 shared folds, mean ± sample SD over folds, `sample_weight='2x'`, `threshold='nested'`. The
held-out set was never loaded; `results/HOLDOUT_LOCK.txt` does not exist. The final model is unchanged (FINAL: ADHD
0.885 ± 0.011, Sex 0.747 ± 0.021, score 0.816 ± 0.014); no existing row or `FINAL_CONFIG.json` was edited.

## 1. Table 1 rows of this branch (owner B), with FINAL for reference

| Model | ADHD F1 (weighted) | Sex F1 (weighted) | Project score (mean of the two) | ADHD accuracy | Sex accuracy |
|:---|:---|:---|:---|---:|---:|
| FINAL: FINAL model (ADHD adhd-et-base; Sex lr-tangent-mean_maxiter3-shrinkage0.2-C0.01-meta-sex; 2x=True, threshold=nested) | 0.885 ± 0.011 | 0.747 ± 0.021 | 0.816 ± 0.014 | 0.780 | 0.753 |
| E45-persex: FINAL configuration with separate ADHD thresholds for children predicted female and predicted male (predicted sex = P(female) >= sex threshold; both ADHD thresholds tuned jointly on inner OOF, 2x weights) | 0.885 ± 0.011 | 0.747 ± 0.021 | 0.816 ± 0.013 | 0.779 | 0.753 |
| E25-full: Stacking over the E24-full members: ADHD = lr_l2, tuned et, catboost; Sex = best_sex_spec + metadata lr_en; StratifiedKFold(4) out-of-fold stack, sigmoid-calibrated members (cv=3), LogisticRegression meta-learner, 2x, nested. Reduction: each member's (unsupervised) preprocessing incl. the tangent reference mean fitted once per outer fold | 0.881 ± 0.005 | 0.752 ± 0.016 | 0.816 ± 0.010 | 0.781 | 0.745 |

Predicted-female rate and floor-threshold folds for every Sex row (all-female accuracy is 0.343):

| exp_id     | sex_f1        |   sex_acc |   pred_female | folds_at_floor   |   mean_t_sex |
|:-----------|:--------------|----------:|--------------:|:-----------------|-------------:|
| FINAL      | 0.747 ± 0.021 |     0.753 |         0.438 | 3 of 5           |        0.212 |
| E45-persex | 0.747 ± 0.021 |     0.753 |         0.438 | 3 of 5           |        0.212 |
| E25-full   | 0.752 ± 0.016 |     0.745 |         0.466 | 0 of 5           |        0.402 |

**Beat FINAL by more than one fold SD:** nothing. No row of this branch beats FINAL on ADHD F1, Sex F1 or the project score by more than one fold SD of FINAL.

## 2. Step 1: analyses on the FINAL out-of-fold predictions

* **A4 subgroups** (`results/B_final_subgroups.csv`, `B_final_subgroups_by_sex.csv`): ADHD recall is
  0.975 in female-ADHD and 0.961 in male-ADHD children; the price is
  specificity: 57.9% of female controls and 65.3% of male
  controls are predicted ADHD. Girls versus boys: precision 0.717 / 0.798,
  recall 0.975 / 0.961, F1 0.826 / 0.872.
* **E46 age bins** (`results/B_final_E46.csv`, weighted ADHD F1): <10 0.874 (n=289), 10-13 0.907 (n=200), >13 0.869 (n=200), missing 0.889 (n=281).
  Recall is lowest above 13 (0.932); the best bin (10-13) and the
  worst (>13) differ by 0.038. The bins hold 200-289 children each and no test of the difference
  was run, so this is descriptive only.
* **A12 missed vs caught female-ADHD children** (`results/B_final_A12.md`, `outputs/figures/B/final_A12_*.png`): FINAL catches 195 of
  200; the 5 missed ones have much lower SDQ scores (hyperactivity 1.4 versus 6.3, total difficulties 4.6 versus 14.3, impact 1.8 versus
  5.1). They look like controls on the symptom scales. With 5 children these
  comparisons are descriptive only.
* **Sex check** (`results/B_final_sex_check.csv`): predicted-female rate 0.438 (true rate 0.343),
  Sex accuracy 0.753 against 0.343 for "everyone female" (+0.410), sex threshold at the 0.20
  floor in 3 of 5 folds (per fold 0.20, 0.25, 0.20, 0.20, 0.21). A floor threshold here does not mean
  "everyone female": only 43.8% of children are predicted female.

## 3. Step 2: submission

`outputs/submission.csv`: 304 test children, columns participant_id, ADHD_Outcome, Sex_F, 0/1 integers,
from `ensemble.make_submission` (the frozen model fitted on the 970 train-dev children; the held-out children are not touched).
Predicted rates: ADHD / female are in `results/B_submission_check.md` next to the training rates (the test predictions are about
0.885 ADHD and 0.395 female, against 0.685 and 0.343 in the training truth and 0.857 / 0.438 in the FINAL out-of-fold predictions).
**The SAMPLE_SUBMISSION.xlsx file is not on this machine, so the row count, id set, column names and order could not be compared with it.** The other checks (columns, unique ids, 0/1 integers, no labelled child) pass. Run `ensemble.check_submission(pd.read_csv("outputs/submission.csv"))` where the sample file exists before uploading.

## 4. Step 3: E45 per-sex ADHD thresholds

Row **E45-persex**: ADHD 0.885 ± 0.011, Sex 0.747 ± 0.021
(identical to FINAL, same sex predictions), score 0.816 ± 0.013. Predicted sex = P(female) at or above the tuned
sex threshold (the true sex is not used); the two ADHD thresholds are tuned jointly on the inner out-of-fold probabilities to maximise the overall
weighted ADHD F1. Per fold (female / male / FINAL's single threshold): 0.45 / 0.46 / 0.45; 0.43 / 0.50 / 0.48; 0.51 / 0.47 / 0.51; 0.47 / 0.47 / 0.47; 0.47 / 0.50 / 0.50.
Paired per fold, ADHD F1 difference to FINAL: +0.0000, -0.0030, +0.0000, +0.0000, +0.0041; mean +0.0002 against a FINAL fold SD of
0.0108; improved in 1 of 5 folds. **It did not help**: the difference is far inside one fold SD and the two
thresholds stay within 0.05 of the single one (`results/B_E45_vs_FINAL.csv`).

## 5. Step 4: E25-full (stacking over the E24-full members)

Row **E25-full**: ADHD 0.881 ± 0.005, Sex 0.752 ± 0.016, score 0.816 ± 0.010 (6 min).
Against FINAL the differences are ADHD -0.004, Sex +0.005, score
+0.001 (FINAL fold SDs 0.011 / 0.021 / 0.014). Reduction: every member's
unsupervised preprocessing (including the tangent-space reference mean) is fitted once per outer fold without labels, so the stack,
calibration and inner folds only refit final models (see `experiments/B/E25_full.py`). Stacking therefore ran on the cached tangent fits;
it is not exactly the cold-fit stack C used for E20-late (which shares the mean once per stack fit). It took 6 minutes, far under the 60-minute limit, so no member was cut: all five members of E24-full are in the stack. For comparison, C's E20-late (0.819 ± 0.015, not a row of this branch) is also within one FINAL fold SD of FINAL's 0.816.

## 6. Files for A

| File | What it is for |
|---|---|
| `results/B_final_subgroups.csv`, `B_final_subgroups_by_sex.csv` | ADHD precision / recall / F1 and predicted-positive rate per group of the FINAL OOF (report tables, A4) |
| `results/B_final_E46.csv` | weighted ADHD F1 per age bin of FINAL |
| `results/B_final_A12.md`, `outputs/figures/B/final_A12_missed_vs_caught.png`, `final_A12_site_counts.png` | missed vs caught female-ADHD children (error analysis for the report) |
| `results/B_final_sex_check.csv` | predicted-female rate, sex thresholds per fold, floor folds, Sex accuracy against the all-female baseline |
| `outputs/submission.csv`, `results/B_submission_check.md` | predictions for the Kaggle test children from the frozen model and the format checks (sample-file comparison pending, see section 3) |
| `results/rows/E45-persex.json`, `results/oof/E45-persex.csv`, `results/B_E45_vs_FINAL.csv` | E45 row and its paired per-fold comparison with FINAL |
| `results/rows/E25-full.json`, `results/oof/E25-full.csv` | E25 row |
| `src/ensemble.py`: `make_submission`, `check_submission`, `PerSexFinalModel`, `persex_cv`, `StackFinalModel`, `stack_cv` | the code behind the above |

Environment notes unchanged from `results/B_phase2_freeze.md`: tangent cache under `~/.cache/b_phase2_tangent`, not committed; `pytest` has
three environmental failures (raw labels file, two `F7_Boruta` tests) unrelated to this branch.
