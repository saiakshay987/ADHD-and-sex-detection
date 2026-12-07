# Table 2: held-out score of the frozen final model

Single scoring of the 243 held-out children with the model fitted on the 970 train-dev children (`results/FINAL_CONFIG.json`; thresholds ADHD 0.50, Sex 0.22). Project score = mean of the positive-class F1 for ADHD and Sex_F, female-ADHD children weigh 2; accuracies are unweighted. CI = 95% percentile bootstrap of the children (1000 resamples, seed 42). The numbers are read from the saved `outputs/heldout_predictions.csv`; nothing was scored again.

| Row | Project score | 95% CI | ADHD F1 | Sex F1 | ADHD accuracy | Sex accuracy | n |
|---|---|---|---|---|---|---|---|
| FINAL, held-out | **0.808** | [0.763, 0.848] | 0.896 | 0.720 | 0.802 | 0.786 | 243 |
| FINAL, cross-validated (970 train-dev children, 5 folds, mean ± SD) | 0.816 ± 0.014 |  | 0.885 ± 0.011 | 0.747 ± 0.021 | 0.780 ± 0.027 | 0.753 ± 0.036 | 970 |
| All-positive baseline, held-out (every child ADHD and female) | 0.738 |  | 0.851 | 0.624 | 0.687 | 0.342 | 243 |
| All-positive baseline, cross-validated (E02-allpos) | 0.738 ± 0.001 |  | 0.850 ± 0.001 | 0.626 ± 0.002 | 0.685 ± 0.002 | 0.343 ± 0.003 | 970 |

Confusion matrix, ADHD_Outcome, FINAL on the held-out children (counts; rows true class, columns prediction):

| true \ predicted | no ADHD | ADHD |
|---|---|---|
| no ADHD | 32 | 44 |
| ADHD | 4 | 163 |

Confusion matrix, Sex_F, FINAL on the held-out children (counts; rows true class, columns prediction):

| true \ predicted | male | female |
|---|---|---|
| male | 133 | 27 |
| female | 25 | 58 |

Held-out composition: 167 ADHD, 83 female, 50 female-ADHD children.
Bootstrap CI of the female-ADHD recall: 0.980 [0.933, 1.000].
