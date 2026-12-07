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
