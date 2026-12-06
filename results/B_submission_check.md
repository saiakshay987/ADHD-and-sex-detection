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
