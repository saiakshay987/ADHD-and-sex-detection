# Person A, Phase 2: held-out result of the frozen final model

The held-out children (243) were loaded once, on 2026-12-07, after the pre-flight checks of Phase 2b part 1 and part 2. The model, its switches and `results/FINAL_CONFIG.json` were not changed; nothing was tuned on the held-out children and the score was computed once, from the saved file `outputs/heldout_predictions.csv`. Lock: `results/HOLDOUT_LOCK.txt` (timestamp, commit, sha256 of the config, `src/ensemble.py` and `outputs/holdout_ids.csv`, thresholds, final score).

## Table 2

| Row | Project score | 95% CI | ADHD F1 | Sex F1 | n |
|---|---|---|---|---|---|
| **FINAL, held-out** | **0.808** | [0.763, 0.848] | 0.896 | 0.720 | 243 |
| FINAL, cross-validated (5 folds, mean ± SD) | 0.816 ± 0.014 | | 0.885 ± 0.011 | 0.747 ± 0.021 | 970 |
| All-positive baseline, held-out | 0.738 | | 0.851 | 0.624 | 243 |
| All-positive baseline, cross-validated (E02-allpos) | 0.738 ± 0.001 | | 0.850 | 0.626 | 970 |

CI: percentile bootstrap of the children (1000 resamples of the 243, seed 42, `analysis.bootstrap_ci`) of the project score (2x weights for female-ADHD children). Held-out composition: 167 ADHD (68.7%), 83 female (34.2%), 50 female-ADHD. Files: `results/A_table2.md`, `results/A_table2.csv`.

Confusion matrices (rows = true, columns = predicted; figures `outputs/figures/A/heldout_confusion_adhd.png` and `_sex.png`):

| ADHD | pred no ADHD | pred ADHD | Sex_F | pred male | pred female |
|---|---|---|---|---|---|
| true no ADHD | 32 | 44 | true male | 133 | 27 |
| true ADHD | 4 | 163 | true female | 25 | 58 |

## Held-out against cross-validation

The held-out project score 0.808 is 0.008 below the cross-validated 0.816: inside one fold SD (0.014) and well inside the bootstrap interval [0.763, 0.848] (width 0.085), so the two are consistent. ADHD F1 is +0.012 (fold SD 0.011) and Sex F1 is -0.027 (fold SD 0.021); the Sex side is a little under its cross-validated value (about 1.3 fold SDs) and ADHD a little over it. With 83 girls of which 50 have ADHD, the Sex F1 and the weighted F1 of a 243-child sample move by several hundredths from sampling alone, which is the likely reason; I cannot separate it from a real shift with one held-out sample and I changed nothing. The model beats the all-positive baseline on the held-out children by +0.071 (cross-validated +0.078), and the lower end of the CI (0.763) is above the baseline score (0.738). The baseline's own sampling noise was not bootstrapped. The class mix of the held-out set is the same as in train-dev (68.7% ADHD against 68.5%, 34.2% female against 34.3%), so the all-positive baseline barely moves (0.738 against 0.738).

### Subgroups (hard predictions at the frozen thresholds)

Groups with fewer than 15 children are flagged; an F1 is shown only where the true label has both classes inside the group (figure `outputs/figures/A/heldout_subgroups.png`, file `results/A_heldout_subgroups.csv`).

| kind | group | n | flag | ADHD recall | pred. ADHD rate | Sex recall | pred. female rate | ADHD F1 | Sex F1 | score |
|---|---|---|---|---|---|---|---|---|---|---|
| sex x ADHD | female-ADHD | 50 |  | 0.980 | 0.980 | 0.640 | 0.640 | - | - | - |
| sex x ADHD | male-ADHD | 117 |  | 0.974 | 0.974 | - | 0.179 | - | - | - |
| sex x ADHD | female-control | 33 |  | - | 0.545 | 0.788 | 0.788 | - | - | - |
| sex x ADHD | male-control | 43 |  | - | 0.605 | - | 0.140 | - | - | - |
| sex x ADHD | all girls | 83 |  | 0.980 | 0.807 | 0.699 | 0.699 | 0.907 | - | - |
| sex x ADHD | all boys | 160 |  | 0.974 | 0.875 | - | 0.169 | 0.887 | - | - |
| study site | site 1 | 134 |  | 0.988 | 0.799 | 0.633 | 0.343 | 0.888 | 0.647 | 0.767 |
| study site | site 2 | 1 | yes (n<15) | 1.000 | 1.000 | - | 1.000 | - | - | - |
| study site | site 3 | 88 |  | 0.957 | 0.920 | 0.880 | 0.352 | 0.897 | 0.844 | 0.871 |
| study site | site 4 | 20 |  | 1.000 | 0.900 | 0.556 | 0.350 | 0.933 | 0.692 | 0.813 |

Girls with ADHD (50 children, the group the 2x weight is about) are found at a rate of 0.98, boys with ADHD at 0.97; the cost is the false-positive rate on children without ADHD (44 of 76 predicted ADHD). Site 2 has one held-out child and is not interpretable; sites 1, 3 and 4 differ by up to 0.10 in project score on 134, 88 and 20 children.

## Thresholds used and the machine note

The hard predictions use the **frozen thresholds of `results/FINAL_CONFIG.json`: ADHD 0.50, Sex 0.22**, applied to the model fitted by `fit_final()` on the 970 train-dev children. `fit_final()` tunes **ADHD 0.49, Sex 0.22** on this machine; these tuned values were checked (guard: Sex equal, ADHD within 0.02) before the held-out children were loaded and not used. The ADHD difference is the ExtraTrees platform difference (B froze the model on Windows with scikit-learn 1.7.2, this machine is Linux with scikit-learn 1.9.1) acting on a flat tuning surface (inner out-of-fold weighted ADHD F1 0.88759 at 0.49 against 0.88735 at 0.50, a gap of 0.00024). **The final model keeps the site, enrol-year and scan-location columns, as B froze it, and they played no part in this difference** (same features and model in both environments).

All official numbers come from this Fedora laptop (Linux, Python 3.13.18, scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1, pandas 2.3.3, 4 cores, N_JOBS = 4). B's Windows environment differs slightly: on the cross-validation rows it moves the ADHD F1 by at most 0.008 per fold (mean ADHD F1 0.887 here against 0.885), the Sex side is identical.

## Decisions of the team (recorded)

1. **The final model keeps the site, year and scan-location columns**, as B froze it. Dropping them was considered and rejected on 2026-12-07. **This must be disclosed in the report.** Evidence from Phase 2b: dropping them changes the 5-fold score by -0.006 (0.819 to 0.812, fast mode) and leave-one-site-out by -0.001 (0.790 to 0.789), both inside noise; Phase 1 had recommended dropping them for the metadata-only models because the competition test children come from other years and sites.
2. **The halved permutation count (25) and repeats (2) from part 1 stay as they are**; no extra runs.

## Part 1 results (train-dev children, fast mode unless stated)

- **Permutation test** (25 permutations): observed project score 0.8186, null 0.654 ± 0.010 (max 0.672); p = 0.038, the smallest possible with 25 permutations.
- Same test for the two F1 scores: ADHD 0.887 against a null of 0.849, Sex 0.750 against 0.459; p = 0.038 for both.
- **Repeated CV** (2 repeats, new fold seed 1042): mean project score 0.8124, SD of the repeat means 0.0036 (weak with two repeats), SD over the 10 folds 0.0178.
- ADHD F1 0.8837, Sex F1 0.7410; the first repeat of the default seed would have been the shared folds, so a different seed was used.
- **Leave-one-site-out:** mean over the 4 sites 0.790 (size-weighted 0.789, without the 10-child site 2 0.775).
- Per site: site 1 0.786 (n=518), site 2 0.835 (n=10), site 3 0.811 (n=342), site 4 0.727 (n=100); site 4 is the weakest, through Sex F1.

Other pre-held-out results (Phase 2b report `results/A_phase2b_pre_holdout.md`): FINAL reproduction on this machine 0.8169 against B's 0.8158; nested and joint thresholds identical; ablation: no 2x weights -0.0001, fixed thresholds -0.077 (level with the all-positive baseline), no connectome -0.054. Key-claim tests with E25-full: E25-full vs E24-full +0.0054, p = 0.183, Holm 1.00; E14 vs E13 p = 0.023, Holm 0.187 (does not survive Holm), over 15 pairs.

## Notes and flags

- B can now run **E55** on the held-out predictions in `outputs/heldout_predictions.csv` (columns: participant_id, y_adhd, y_sex, p_adhd, p_sex, pred_adhd, pred_sex, study_site; predictions at the frozen thresholds).
- The shared harness does not read `results/HOLDOUT_LOCK.txt` (`features.load_holdout` only checks `confirm_final_scoring=True`); the one-time rule was enforced by the guards in `experiments/A/P2C_01_score_heldout.py` (refuses to run if the lock or the predictions exist, on a dirty tree or off the branch). A harness-level check is for B or the team to add.
- The held-out score was computed once; no rerun, no second look. The lock file and the predictions file are committed on their own.
- The bootstrap CI is for the project score only; the confidence in the difference to the baseline and in the subgroup rows (several with fewer than 100 children) is not quantified.
