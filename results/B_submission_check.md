# Submission check (B phase 2b)

`outputs/submission.csv`: 304 test children, columns ['participant_id', 'ADHD_Outcome', 'Sex_F']. The frozen final model (`ensemble.fit_final`, fitted on the 970 train-dev children) predicts the Kaggle TEST children; the held-out children were not loaded. Thresholds: ADHD 0.50, Sex 0.22 (tuned on the inner out-of-fold probabilities of the train-dev children).

| Check | Result |
|---|---|
| columns_are_participant_id_ADHD_Outcome_Sex_F | pass |
| ids_unique | pass |
| values_are_0_1_integers | pass |
| no_labelled_child_in_submission | pass |
| sample_columns_equal | not checked |
| sample_row_count_equal | not checked |
| sample_ids_equal | not checked |
| same_order_as_sample | not checked |

**`data\raw\SAMPLE_SUBMISSION.xlsx` is not on this machine** (`data/raw` is empty), so the row count, id set, column names and order could NOT be compared with the sample submission. Rows are in the order of the cached test feature files. Run `ensemble.check_submission(pd.read_csv('outputs/submission.csv'))` where the sample file exists before uploading.

Predicted rates next to the training rates:

| set                                 |   ADHD |   female |
|:------------------------------------|-------:|---------:|
| train-dev truth (970)               |  0.685 |    0.343 |
| FINAL out-of-fold predictions (970) |  0.857 |    0.438 |
| TEST predictions (304)              |  0.885 |    0.395 |

The predicted ADHD rate is far above the prevalence already out-of-fold (the weighted F1 rewards predicting ADHD, and the control children are the hardest to separate); the female rate is also above the prevalence. The Phase 1 summary notes that the competition test children come from a different site and period, so the test rates need not match the training rates.

## Check against SAMPLE_SUBMISSION.xlsx

`data/raw/SAMPLE_SUBMISSION.xlsx` (sheet `Sheet1`, 304 rows) was available for this check, so the "not checked" entries above no
longer apply. `outputs/submission.csv` was compared with it by `ensemble.check_submission` and by an independent read of both
files. Nothing in `src/` or `outputs/` was changed.

| Check | Result |
|---|---|
| row count | pass (304 and 304) |
| exact set of participant_id values | pass (the two sets are equal) |
| row order follows the sample file | pass (ids equal element by element, in order) |
| column names and their order | pass (participant_id, ADHD_Outcome, Sex_F in both) |
| dtypes | pass (ADHD_Outcome and Sex_F are int64, values only 0 and 1) |
| no missing values | pass |
| no duplicate ids | pass |
| no surrounding whitespace in ids | pass |
| no labelled child (train-dev or held-out) in the submission | pass |

The CSV has no index column. Its line endings are CRLF (Windows default).

Counts to quote:

| Set | Children | Predicted / true ADHD | Predicted / true female |
|---|---|---|---|
| TEST predictions (frozen model) | 304 | 269 (0.885) | 120 (0.395) |
| Train-dev labels | 970 | 664 (0.685) | 333 (0.343) |

## Regeneration from the scored model (branch exp/B-kaggle)

After the held-out scoring (`results/HOLDOUT_LOCK.txt`) the submission was regenerated with `ensemble.make_submission()`
(`fit_final()` default switches on the 970 train-dev children, warm tangent cache). The model code is the code A scored:
`src/ensemble.py` and `results/FINAL_CONFIG.json` have the same content as in the lock (their sha256 in the lock are the hashes of the
committed LF text; the Windows working copy has CRLF line endings, which changes the hash of the file on disk). No fitted-model file was
saved by A, so the model was refitted. A scored on Linux (scikit-learn 1.9.1) with fit_final thresholds ADHD 0.49 and Sex 0.22 and used the
frozen 0.50 and 0.22; on this machine (Windows, scikit-learn 1.7.2) fit_final tunes 0.50 and 0.22, equal to the frozen values.

* Rows whose ADHD or Sex label differs from the earlier `outputs/submission.csv`: 0 of 304. The new file is byte-identical to it (sha256
  `f9f86775a0b6edd13df27bc385d52cf0782c8158dddc7f7c3d3d4d67de4ddb28`), so `outputs/submission.csv` was not changed.
* The earlier file stored labels only, so its probabilities cannot be compared. Two fits made in this check give test probabilities that differ by at
  most 3.3e-16 (ADHD) and 1.1e-16 (Sex).
* `check_submission` against `data/raw/SAMPLE_SUBMISSION.xlsx`: all eight checks pass (columns, unique ids, 0/1 integers, no labelled child,
  sample columns, row count, id set, order).
* Wall-clock time of one regeneration with a warm cache: 78 s including imports (a second fit and predict took 77 s).
